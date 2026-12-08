#include "accel/mxu/mxu.hh"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/AccelMXU.hh"
#include "mem/request.hh"
#include "sim/system.hh"

namespace gem5
{
namespace accel
{

bool
MXU::MXUPort::recvTimingResp(PacketPtr pkt)
{
    return owner.handleTimingResp(pkt);
}

void
MXU::MXUPort::recvReqRetry()
{
    owner.handleReqRetry();
}

MXU::MXUStats::MXUStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(tasksCompleted, statistics::units::Count::get(),
               "Number of matrix tasks completed by this MXU"),
      ADD_STAT(computeCycles, statistics::units::Cycle::get(),
               "Cycles spent in systolic array compute phase"),
      ADD_STAT(busyCycles, statistics::units::Cycle::get(),
               "Total busy cycles including SRAM read, compute, and write"),
      ADD_STAT(sramReadBytes, statistics::units::Byte::get(),
               "Total bytes read from SharedSRAM by this MXU"),
      ADD_STAT(sramWriteBytes, statistics::units::Byte::get(),
               "Total bytes written to SharedSRAM by this MXU"),
      ADD_STAT(sramRetries, statistics::units::Count::get(),
               "Number of SRAM port Retry backpressure events")
{
}

MXU::MXU(const MXUParams &params)
    : ClockedObject(params),
      sramPort(params.name + ".sram_port", *this),
      requestorId(params.system->getRequestorId(this)),
      mxuId(params.mxu_id),
      arrayRows(params.array_rows),
      arrayCols(params.array_cols),
      defaultLatency(params.default_latency),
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
    fatal_if(arrayRows == 0 || arrayCols == 0,
             "%s: array dimensions must be positive", name());
    fatal_if(burstSize == 0 || maxInflight == 0,
             "%s: burst_size and max_inflight must be > 0", name());

    DPRINTF(AccelMXU,
            "Initialized MXU[%u] (%ux%u, requestorId=%u, burst=%uB, "
            "inflight=%u)\n",
            mxuId, arrayRows, arrayCols, requestorId, burstSize, maxInflight);
}

Port &
MXU::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "sram_port") {
        return sramPort;
    }
    return ClockedObject::getPort(if_name, idx);
}

Cycles
MXU::estimateComputeCycles(const TaskDesc &task) const
{
    if (task.m == 0 || task.n == 0 || task.k == 0) {
        return defaultLatency;
    }

    const uint64_t m_tiles = (task.m + arrayRows - 1) / arrayRows;
    const uint64_t n_tiles = (task.n + arrayCols - 1) / arrayCols;
    const uint64_t k_steps = task.k;
    const uint64_t fill_drain = arrayRows + arrayCols - 1;
    const uint64_t total_cycles = m_tiles * n_tiles * (k_steps + fill_drain);
    return Cycles(std::max<uint64_t>(1, total_cycles));
}

bool
MXU::startTask(const TaskDesc &task, DoneCallback cb)
{
    if (busy) {
        return false;
    }

    fatal_if(task.type != TaskType::MATMUL, "%s: unsupported task type %s",
             name(), taskTypeToStr(task.type));
    fatal_if(task.m == 0 || task.n == 0 || task.k == 0,
             "%s: task #%lu has zero matrix dimension", name(), task.id);

    busy = true;
    currentTask = task;
    doneCallback = std::move(cb);
    taskStartTick = curTick();

    const uint32_t bytes_a = task.m * task.k * elemBytes;
    const uint32_t bytes_b = task.k * task.n * elemBytes;
    const uint32_t bytes_c = task.m * task.n * elemBytes;

    DPRINTF(AccelMXU,
            "MXU[%u] start task #%lu (tile=%u, MATMUL %ux%ux%u, acc=%d, "
            "transB=%d, rshift=%u, A=0x%lx[%uB], B=0x%lx[%uB], C=0x%lx[%uB])\n",
            mxuId, task.id, task.tile_id, task.m, task.n, task.k,
            int(task.accumulate), int(task.transpose_b),
            unsigned(task.rshift), task.src_addr, bytes_a, task.wgt_addr,
            bytes_b, task.dst_addr, bytes_c);

    bufA.assign(bytes_a, 0);
    bufB.assign(bytes_b, 0);
    bufC.assign(bytes_c, 0);

    beginMemoryPhase(Phase::READ_A, task.src_addr, bytes_a);
    return true;
}

void
MXU::beginMemoryPhase(Phase next_phase, Addr base_addr, uint32_t num_bytes)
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
MXU::scheduleMemIssue()
{
    if (busy && !portBlocked && !memIssueEvent.scheduled()) {
        schedule(memIssueEvent, clockEdge(Cycles(1)));
    }
}

void
MXU::tryIssueMem()
{
    if (!busy || portBlocked) {
        return;
    }
    if (phase != Phase::READ_A && phase != Phase::READ_B &&
        phase != Phase::READ_C && phase != Phase::WRITE_C) {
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
    if (phase == Phase::WRITE_C) {
        pkt = Packet::createWrite(req);
        pkt->allocate();
        pkt->setData(bufC.data() + bytesIssued);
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
MXU::performFunctionalGemm()
{
    if (!functionalCompute || elemBytes != sizeof(int16_t)) {
        return;
    }

    const uint32_t M = currentTask.m;
    const uint32_t N = currentTask.n;
    const uint32_t K = currentTask.k;
    const bool acc_mode = currentTask.accumulate;
    const bool trans_b = currentTask.transpose_b;
    const uint8_t rshift = currentTask.rshift;

    const int16_t *A = reinterpret_cast<const int16_t *>(bufA.data());
    const int16_t *B = reinterpret_cast<const int16_t *>(bufB.data());
    int16_t *C = reinterpret_cast<int16_t *>(bufC.data());

    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            int32_t sum = 0;
            for (uint32_t k = 0; k < K; ++k) {
                const int32_t a_val = static_cast<int32_t>(A[i * K + k]);
                const int32_t b_val = static_cast<int32_t>(
                    trans_b ? B[j * K + k] : B[k * N + j]);
                sum += a_val * b_val;
            }
            const int32_t scaled = (rshift > 0) ? (sum >> rshift) : sum;
            int32_t out_val =
                acc_mode ? (static_cast<int32_t>(C[i * N + j]) + scaled)
                         : scaled;
            out_val = std::clamp<int32_t>(
                out_val, std::numeric_limits<int16_t>::min(),
                std::numeric_limits<int16_t>::max());
            C[i * N + j] = static_cast<int16_t>(out_val);
        }
    }
}

void
MXU::startComputePhase()
{
    phase = Phase::COMPUTE;
    performFunctionalGemm();

    const Cycles lat = estimateComputeCycles(currentTask);
    stats.computeCycles += lat;

    DPRINTF(AccelMXU,
            "MXU[%u] task #%lu (tile=%u) entering COMPUTE phase (%lu cycles, "
            "done @ tick %lu)\n",
            mxuId, currentTask.id, currentTask.tile_id, uint64_t(lat),
            clockEdge(lat));

    schedule(computeDoneEvent, clockEdge(lat));
}

void
MXU::onComputeDone()
{
    const uint32_t bytes_c = currentTask.m * currentTask.n * elemBytes;
    DPRINTF(AccelMXU,
            "MXU[%u] task #%lu (tile=%u) COMPUTE done -> WRITE_C 0x%lx "
            "(%uB)\n",
            mxuId, currentTask.id, currentTask.tile_id, currentTask.dst_addr,
            bytes_c);
    beginMemoryPhase(Phase::WRITE_C, currentTask.dst_addr, bytes_c);
}

bool
MXU::handleTimingResp(PacketPtr pkt)
{
    const Addr addr = pkt->getAddr();
    const unsigned size = pkt->getSize();
    const uint64_t offset = addr - phaseBaseAddr;

    if (phase == Phase::READ_A) {
        std::memcpy(bufA.data() + offset, pkt->getConstPtr<uint8_t>(), size);
        stats.sramReadBytes += size;
    } else if (phase == Phase::READ_B) {
        std::memcpy(bufB.data() + offset, pkt->getConstPtr<uint8_t>(), size);
        stats.sramReadBytes += size;
    } else if (phase == Phase::READ_C) {
        std::memcpy(bufC.data() + offset, pkt->getConstPtr<uint8_t>(), size);
        stats.sramReadBytes += size;
    } else if (phase == Phase::WRITE_C) {
        stats.sramWriteBytes += size;
    } else {
        panic("%s: unexpected response in phase %d", name(), int(phase));
    }

    delete pkt;
    burstsCompleted++;
    inflightBursts--;

    if (bytesIssued == phaseTotalBytes && burstsCompleted == burstsIssued) {
        if (phase == Phase::READ_A) {
            const uint32_t bytes_b = currentTask.k * currentTask.n * elemBytes;
            beginMemoryPhase(Phase::READ_B, currentTask.wgt_addr, bytes_b);
        } else if (phase == Phase::READ_B) {
            if (currentTask.accumulate) {
                const uint32_t bytes_c =
                    currentTask.m * currentTask.n * elemBytes;
                beginMemoryPhase(Phase::READ_C, currentTask.dst_addr, bytes_c);
            } else {
                startComputePhase();
            }
        } else if (phase == Phase::READ_C) {
            startComputePhase();
        } else if (phase == Phase::WRITE_C) {
            finishTask();
        }
    } else if (bytesIssued < phaseTotalBytes && !portBlocked) {
        scheduleMemIssue();
    }
    return true;
}

void
MXU::handleReqRetry()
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
MXU::finishTask()
{
    const Tick elapsed = curTick() - taskStartTick;
    const Cycles elapsed_cycles =
        Cycles((elapsed + clockPeriod() - 1) / clockPeriod());

    stats.tasksCompleted++;
    stats.busyCycles += elapsed_cycles;

    const uint64_t finished_id = currentTask.id;
    const uint32_t finished_tile = currentTask.tile_id;
    auto cb = std::move(doneCallback);
    doneCallback = nullptr;
    busy = false;
    phase = Phase::IDLE;

    DPRINTF(AccelMXU,
            "MXU[%u] completed task #%lu (tile=%u) at cycle %lu "
            "(total %lu cycles)\n",
            mxuId, finished_id, finished_tile, uint64_t(curCycle()),
            uint64_t(elapsed_cycles));

    if (cb) {
        cb(finished_id);
    }
}

} // namespace accel
} // namespace gem5
