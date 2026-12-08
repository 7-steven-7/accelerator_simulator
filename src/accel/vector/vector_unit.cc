#include "accel/vector/vector_unit.hh"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/AccelVec.hh"
#include "mem/request.hh"
#include "sim/system.hh"

namespace gem5
{
namespace accel
{

bool
VectorUnit::VecPort::recvTimingResp(PacketPtr pkt)
{
    return owner.handleTimingResp(pkt);
}

void
VectorUnit::VecPort::recvReqRetry()
{
    owner.handleReqRetry();
}

VectorUnit::VectorStats::VectorStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(actTasks, statistics::units::Count::get(),
               "Number of Act Unit tasks completed"),
      ADD_STAT(normTasks, statistics::units::Count::get(),
               "Number of Norm Unit tasks completed"),
      ADD_STAT(reductTasks, statistics::units::Count::get(),
               "Number of Reduct Unit tasks completed"),
      ADD_STAT(computeCycles, statistics::units::Cycle::get(),
               "Cycles spent in vector compute pipeline"),
      ADD_STAT(busyCycles, statistics::units::Cycle::get(),
               "Total busy cycles including SRAM read, compute, and write"),
      ADD_STAT(sramReadBytes, statistics::units::Byte::get(),
               "Total bytes read from SharedSRAM by VectorUnit"),
      ADD_STAT(sramWriteBytes, statistics::units::Byte::get(),
               "Total bytes written to SharedSRAM by VectorUnit"),
      ADD_STAT(sramRetries, statistics::units::Count::get(),
               "Number of SRAM port Retry backpressure events")
{
}

VectorUnit::VectorUnit(const VectorUnitParams &params)
    : ClockedObject(params),
      sramPort(params.name + ".sram_port", *this),
      requestorId(params.system->getRequestorId(this)),
      vecLanes(params.vec_lanes),
      actLatency(params.act_latency),
      normLatency(params.norm_latency),
      reductLatency(params.reduct_latency),
      burstSize(params.burst_size),
      maxInflight(params.max_inflight),
      elemBytes(params.elem_bytes),
      functionalCompute(params.functional_compute),
      busy(false),
      phase(Phase::IDLE),
      taskStartTick(0),
      phaseBaseAddr(0),
      phaseTotalBytes(0),
      bytesIssued(0),
      burstsIssued(0),
      burstsCompleted(0),
      inflightBursts(0),
      portBlocked(false),
      retryPkt(nullptr),
      memIssueEvent([this] { tryIssueMem(); }, name() + ".memIssue"),
      computeDoneEvent([this] { onComputeDone(); }, name() + ".computeDone"),
      stats(this)
{
    fatal_if(!params.system, "%s: system must be non-null", name());
    fatal_if(vecLanes == 0, "%s: vec_lanes must be positive", name());
    fatal_if(burstSize == 0 || maxInflight == 0,
             "%s: burst_size and max_inflight must be > 0", name());

    DPRINTF(AccelVec,
            "Initialized VectorUnit (lanes=%u, requestorId=%u, burst=%uB, "
            "inflight=%u)\n",
            vecLanes, requestorId, burstSize, maxInflight);
}

Port &
VectorUnit::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "sram_port") {
        return sramPort;
    }
    return ClockedObject::getPort(if_name, idx);
}

Cycles
VectorUnit::estimateComputeCycles(const TaskDesc &task) const
{
    const uint64_t vec_iters =
        std::max<uint64_t>(1, (task.length + vecLanes - 1) / vecLanes);

    switch (task.type) {
      case TaskType::VEC_ACT:
        return Cycles(uint64_t(actLatency) + vec_iters);
      case TaskType::VEC_NORM:
        return Cycles(uint64_t(normLatency) + 2 * vec_iters);
      case TaskType::VEC_REDUCT:
        return Cycles(uint64_t(reductLatency) + vec_iters);
      default:
        panic("%s: unsupported task type %s", name(),
              taskTypeToStr(task.type));
    }
}

bool
VectorUnit::startTask(const TaskDesc &task, DoneCallback cb)
{
    if (busy) {
        return false;
    }

    fatal_if(task.length == 0, "%s: task #%lu has zero length", name(),
             task.id);

    busy = true;
    currentTask = task;
    doneCallback = std::move(cb);
    taskStartTick = curTick();

    const uint32_t total_bytes = task.length * elemBytes;
    DPRINTF(AccelVec,
            "VectorUnit start task #%lu (tile=%u, %s, len=%u, src=0x%lx, "
            "dst=0x%lx, bytes=%u)\n",
            task.id, task.tile_id, taskTypeToStr(task.type), task.length,
            task.src_addr, task.dst_addr, total_bytes);

    inBuf.assign(total_bytes, 0);
    outBuf.assign(total_bytes, 0);
    beginMemoryPhase(Phase::READ_IN, task.src_addr, total_bytes);
    return true;
}

void
VectorUnit::beginMemoryPhase(Phase next_phase, Addr base_addr,
                             uint32_t num_bytes)
{
    phase = next_phase;
    phaseBaseAddr = base_addr;
    phaseTotalBytes = num_bytes;
    bytesIssued = 0;
    burstsIssued = 0;
    burstsCompleted = 0;
    inflightBursts = 0;
    portBlocked = false;
    retryPkt = nullptr;

    scheduleMemIssue();
}

void
VectorUnit::scheduleMemIssue()
{
    if (busy && !portBlocked && !memIssueEvent.scheduled()) {
        schedule(memIssueEvent, clockEdge(Cycles(1)));
    }
}

void
VectorUnit::tryIssueMem()
{
    if (!busy || portBlocked) {
        return;
    }
    if (phase != Phase::READ_IN && phase != Phase::WRITE_OUT) {
        return;
    }
    if (bytesIssued >= phaseTotalBytes || inflightBursts >= maxInflight) {
        return;
    }

    const uint32_t remaining = phaseTotalBytes - bytesIssued;
    const uint32_t chunk = std::min<uint32_t>(burstSize, remaining);
    const Addr addr = phaseBaseAddr + bytesIssued;

    auto req = std::make_shared<Request>(addr, chunk, 0, requestorId);
    PacketPtr pkt = nullptr;
    if (phase == Phase::WRITE_OUT) {
        pkt = Packet::createWrite(req);
        pkt->allocate();
        pkt->setData(outBuf.data() + bytesIssued);
    } else {
        pkt = Packet::createRead(req);
        pkt->allocate();
    }

    bytesIssued += chunk;
    burstsIssued++;
    inflightBursts++;

    if (sramPort.sendTimingReq(pkt)) {
        if (bytesIssued < phaseTotalBytes && inflightBursts < maxInflight) {
            scheduleMemIssue();
        }
    } else {
        retryPkt = pkt;
        portBlocked = true;
        stats.sramRetries++;
    }
}

void
VectorUnit::performFunctionalOp()
{
    if (!functionalCompute || elemBytes != sizeof(int16_t)) {
        return;
    }

    const uint32_t len = currentTask.length;
    const int16_t *in = reinterpret_cast<const int16_t *>(inBuf.data());
    int16_t *out = reinterpret_cast<int16_t *>(outBuf.data());

    switch (currentTask.type) {
      case TaskType::VEC_ACT:
        for (uint32_t i = 0; i < len; ++i) {
            out[i] = (in[i] > 0) ? in[i] : 0;
        }
        break;

      case TaskType::VEC_NORM: {
        int64_t sum = 0;
        for (uint32_t i = 0; i < len; ++i) {
            sum += in[i];
        }
        const int32_t mean =
            (len > 0) ? static_cast<int32_t>(sum / len) : 0;
        for (uint32_t i = 0; i < len; ++i) {
            int32_t v = static_cast<int32_t>(in[i]) - mean;
            v = std::clamp<int32_t>(v, std::numeric_limits<int16_t>::min(),
                                    std::numeric_limits<int16_t>::max());
            out[i] = static_cast<int16_t>(v);
        }
        break;
      }

      case TaskType::VEC_REDUCT: {
        int64_t sum = 0;
        for (uint32_t i = 0; i < len; ++i) {
            sum += in[i];
            out[i] = 0;
        }
        if (len > 0) {
            sum = std::clamp<int64_t>(sum, std::numeric_limits<int16_t>::min(),
                                      std::numeric_limits<int16_t>::max());
            out[0] = static_cast<int16_t>(sum);
        }
        break;
      }

      default:
        break;
    }
}

void
VectorUnit::startComputePhase()
{
    phase = Phase::COMPUTE;
    performFunctionalOp();

    const Cycles lat = estimateComputeCycles(currentTask);
    stats.computeCycles += lat;

    DPRINTF(AccelVec,
            "VectorUnit task #%lu (tile=%u, %s) entering COMPUTE phase "
            "(%lu cycles, done @ tick %lu)\n",
            currentTask.id, currentTask.tile_id,
            taskTypeToStr(currentTask.type), uint64_t(lat), clockEdge(lat));

    schedule(computeDoneEvent, clockEdge(lat));
}

void
VectorUnit::onComputeDone()
{
    const uint32_t total_bytes = currentTask.length * elemBytes;
    DPRINTF(AccelVec,
            "VectorUnit task #%lu (tile=%u) COMPUTE done -> WRITE_OUT 0x%lx "
            "(%uB)\n",
            currentTask.id, currentTask.tile_id, currentTask.dst_addr,
            total_bytes);
    beginMemoryPhase(Phase::WRITE_OUT, currentTask.dst_addr, total_bytes);
}

bool
VectorUnit::handleTimingResp(PacketPtr pkt)
{
    const Addr addr = pkt->getAddr();
    const unsigned size = pkt->getSize();
    const uint64_t offset = addr - phaseBaseAddr;

    if (phase == Phase::READ_IN) {
        std::memcpy(inBuf.data() + offset, pkt->getConstPtr<uint8_t>(), size);
        stats.sramReadBytes += size;
    } else if (phase == Phase::WRITE_OUT) {
        stats.sramWriteBytes += size;
    } else {
        panic("%s: unexpected response in phase %d", name(), int(phase));
    }

    delete pkt;
    burstsCompleted++;
    inflightBursts--;

    if (bytesIssued == phaseTotalBytes && burstsCompleted == burstsIssued) {
        if (phase == Phase::READ_IN) {
            startComputePhase();
        } else if (phase == Phase::WRITE_OUT) {
            finishTask();
        }
    } else if (bytesIssued < phaseTotalBytes && !portBlocked) {
        scheduleMemIssue();
    }
    return true;
}

void
VectorUnit::handleReqRetry()
{
    fatal_if(!portBlocked || retryPkt == nullptr,
             "%s: unexpected SRAM retry without pending packet", name());

    PacketPtr pkt = retryPkt;
    if (sramPort.sendTimingReq(pkt)) {
        retryPkt = nullptr;
        portBlocked = false;
        if (bytesIssued < phaseTotalBytes && inflightBursts < maxInflight) {
            scheduleMemIssue();
        }
    } else {
        stats.sramRetries++;
    }
}

void
VectorUnit::finishTask()
{
    const Tick elapsed = curTick() - taskStartTick;
    const Cycles elapsed_cycles =
        Cycles((elapsed + clockPeriod() - 1) / clockPeriod());

    stats.busyCycles += elapsed_cycles;
    switch (currentTask.type) {
      case TaskType::VEC_ACT:
        stats.actTasks++;
        break;
      case TaskType::VEC_NORM:
        stats.normTasks++;
        break;
      case TaskType::VEC_REDUCT:
        stats.reductTasks++;
        break;
      default:
        break;
    }

    const uint64_t finished_id = currentTask.id;
    const uint32_t finished_tile = currentTask.tile_id;
    const TaskType finished_type = currentTask.type;
    auto cb = std::move(doneCallback);
    doneCallback = nullptr;
    busy = false;
    phase = Phase::IDLE;

    DPRINTF(AccelVec,
            "VectorUnit completed task #%lu (tile=%u, %s) at cycle %lu "
            "(total %lu cycles)\n",
            finished_id, finished_tile, taskTypeToStr(finished_type),
            uint64_t(curCycle()), uint64_t(elapsed_cycles));

    if (cb) {
        cb(finished_id);
    }
}

} // namespace accel
} // namespace gem5
