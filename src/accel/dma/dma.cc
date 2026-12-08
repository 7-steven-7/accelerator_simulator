#include "accel/dma/dma.hh"

#include <algorithm>
#include <memory>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/AccelDMA.hh"
#include "mem/request.hh"
#include "sim/system.hh"

namespace gem5
{
namespace accel
{

bool
DMA::DMAPort::recvTimingResp(PacketPtr pkt)
{
    return owner.handleTimingResp(pkt, isMemSide);
}

void
DMA::DMAPort::recvReqRetry()
{
    owner.handleReqRetry(isMemSide);
}

DMA::DMAStats::DMAStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(tasksCompleted, statistics::units::Count::get(),
               "Total DMA tasks completed"),
      ADD_STAT(bytesTransferred, statistics::units::Byte::get(),
               "Total bytes transferred by DMA"),
      ADD_STAT(burstsSent, statistics::units::Count::get(),
               "Total burst read packets issued by DMA"),
      ADD_STAT(readRetries, statistics::units::Count::get(),
               "Number of read-side Retry backpressure events"),
      ADD_STAT(writeRetries, statistics::units::Count::get(),
               "Number of write-side Retry backpressure events"),
      ADD_STAT(busyCycles, statistics::units::Cycle::get(),
               "Total cycles DMA spent actively transferring data")
{
}

DMA::DMA(const DMAParams &params)
    : ClockedObject(params),
      memPort(params.name + ".mem_port", *this, true),
      sramPort(params.name + ".sram_port", *this, false),
      requestorId(params.system->getRequestorId(this)),
      burstSize(params.burst_size),
      maxInflight(params.max_inflight),
      busy(false),
      taskStartTick(0),
      bytesIssued(0),
      burstsIssued(0),
      burstsCompleted(0),
      inflightBursts(0),
      srcBlocked(false),
      retryReadPkt(nullptr),
      dstBlocked(false),
      issueEvent([this] { tryIssueRead(); }, name() + ".issueEvent"),
      stats(this)
{
    fatal_if(!params.system, "%s: system must be non-null", name());
    fatal_if(burstSize == 0, "%s: burst_size must be > 0", name());
    fatal_if(maxInflight == 0, "%s: max_inflight must be > 0", name());

    DPRINTF(AccelDMA,
            "Initialized DMA (requestorId=%u, burst_size=%uB, "
            "max_inflight=%u)\n",
            requestorId, burstSize, maxInflight);
}

Port &
DMA::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "mem_port") {
        return memPort;
    } else if (if_name == "sram_port") {
        return sramPort;
    }
    return ClockedObject::getPort(if_name, idx);
}

DMA::DMAPort &
DMA::srcPort()
{
    return (activeTask.type == TaskType::DMA_LOAD) ? memPort : sramPort;
}

DMA::DMAPort &
DMA::dstPort()
{
    return (activeTask.type == TaskType::DMA_LOAD) ? sramPort : memPort;
}

bool
DMA::startTask(const TaskDesc &task, DoneCallback cb)
{
    if (busy) {
        return false;
    }

    fatal_if(task.type != TaskType::DMA_LOAD &&
                 task.type != TaskType::DMA_STORE,
             "%s: unsupported task type %s", name(),
             taskTypeToStr(task.type));
    fatal_if(task.num_bytes == 0, "%s: task #%lu has num_bytes == 0", name(),
             task.id);

    busy = true;
    activeTask = task;
    doneCallback = std::move(cb);
    taskStartTick = curTick();

    bytesIssued = 0;
    burstsIssued = 0;
    burstsCompleted = 0;
    inflightBursts = 0;

    srcBlocked = false;
    retryReadPkt = nullptr;
    dstBlocked = false;
    pendingWrites.clear();

    DPRINTF(AccelDMA,
            "Start %s task #%lu (tile=%u): src=0x%lx -> dst=0x%lx, bytes=%u\n",
            taskTypeToStr(task.type), task.id, task.tile_id, task.src_addr,
            task.dst_addr, task.num_bytes);

    scheduleIssue();
    return true;
}

void
DMA::scheduleIssue()
{
    if (busy && !issueEvent.scheduled()) {
        schedule(issueEvent, clockEdge(Cycles(1)));
    }
}

void
DMA::tryIssueRead()
{
    if (!busy || srcBlocked) {
        return;
    }
    if (bytesIssued >= activeTask.num_bytes || inflightBursts >= maxInflight) {
        return;
    }

    const uint32_t remaining = activeTask.num_bytes - bytesIssued;
    const uint32_t chunk = std::min<uint32_t>(burstSize, remaining);
    const Addr read_addr = activeTask.src_addr + bytesIssued;

    auto req = std::make_shared<Request>(read_addr, chunk, 0, requestorId);
    PacketPtr pkt = Packet::createRead(req);
    pkt->allocate();

    bytesIssued += chunk;
    burstsIssued++;
    inflightBursts++;
    stats.burstsSent++;

    if (srcPort().sendTimingReq(pkt)) {
        DPRINTF(AccelDMA,
                "Task #%lu: sent ReadReq #%u addr=0x%lx size=%u "
                "(inflight=%u/%u)\n",
                activeTask.id, burstsIssued - 1, read_addr, chunk,
                inflightBursts, maxInflight);

        if (bytesIssued < activeTask.num_bytes &&
            inflightBursts < maxInflight) {
            scheduleIssue();
        }
    } else {
        retryReadPkt = pkt;
        srcBlocked = true;
        stats.readRetries++;

        DPRINTF(AccelDMA,
                "Task #%lu: ReadReq addr=0x%lx RETRY (srcBlocked=true)\n",
                activeTask.id, read_addr);
    }
}

void
DMA::trySendWrites()
{
    while (!dstBlocked && !pendingWrites.empty()) {
        PacketPtr wpkt = pendingWrites.front();
        const Addr w_addr = wpkt->getAddr();
        const unsigned w_size = wpkt->getSize();

        if (dstPort().sendTimingReq(wpkt)) {
            pendingWrites.pop_front();
            DPRINTF(AccelDMA,
                    "Task #%lu: sent WriteReq addr=0x%lx size=%u "
                    "(pendingWrites=%lu)\n",
                    activeTask.id, w_addr, w_size, pendingWrites.size());
        } else {
            dstBlocked = true;
            stats.writeRetries++;
            DPRINTF(AccelDMA,
                    "Task #%lu: WriteReq addr=0x%lx RETRY "
                    "(dstBlocked=true, pendingWrites=%lu)\n",
                    activeTask.id, w_addr, pendingWrites.size());
            break;
        }
    }
}

bool
DMA::handleTimingResp(PacketPtr pkt, bool from_mem)
{
    fatal_if(!busy, "%s: received unexpected response while idle: %s", name(),
             pkt->print());

    if (pkt->isRead()) {
        const uint64_t offset = pkt->getAddr() - activeTask.src_addr;
        const unsigned chunk = pkt->getSize();
        const Addr write_addr = activeTask.dst_addr + offset;

        auto req = std::make_shared<Request>(write_addr, chunk, 0, requestorId);
        PacketPtr wpkt = Packet::createWrite(req);
        wpkt->allocate();
        wpkt->setData(pkt->getConstPtr<uint8_t>());

        DPRINTF(AccelDMA,
                "Task #%lu: recv ReadResp addr=0x%lx -> enqueue WriteReq "
                "dst=0x%lx size=%u\n",
                activeTask.id, pkt->getAddr(), write_addr, chunk);

        delete pkt;

        pendingWrites.push_back(wpkt);
        trySendWrites();
        return true;
    }

    if (pkt->isWrite()) {
        const Addr w_addr = pkt->getAddr();
        delete pkt;

        burstsCompleted++;
        inflightBursts--;

        DPRINTF(AccelDMA,
                "Task #%lu: recv WriteResp addr=0x%lx (%u/%u, inflight=%u)\n",
                activeTask.id, w_addr, burstsCompleted, burstsIssued,
                inflightBursts);

        if (bytesIssued == activeTask.num_bytes &&
            burstsCompleted == burstsIssued) {
            fatal_if(!pendingWrites.empty() || retryReadPkt != nullptr ||
                         inflightBursts != 0,
                     "%s: inconsistent state at task completion", name());

            const Tick elapsed = curTick() - taskStartTick;
            const Cycles elapsed_cycles =
                Cycles((elapsed + clockPeriod() - 1) / clockPeriod());

            stats.tasksCompleted++;
            stats.bytesTransferred += activeTask.num_bytes;
            stats.busyCycles += elapsed_cycles;

            const uint64_t completed_id = activeTask.id;
            DPRINTF(AccelDMA,
                    "Completed %s task #%lu: bytes=%u, elapsed=%lu ticks "
                    "(%lu cycles)\n",
                    taskTypeToStr(activeTask.type), completed_id,
                    activeTask.num_bytes, elapsed,
                    static_cast<uint64_t>(elapsed_cycles));

            busy = false;
            auto cb = std::move(doneCallback);
            doneCallback = nullptr;
            if (cb) {
                cb(completed_id);
            }
        } else if (bytesIssued < activeTask.num_bytes && !srcBlocked) {
            scheduleIssue();
        }
        return true;
    }

    panic("%s: received unexpected packet command: %s", name(), pkt->print());
}

void
DMA::handleReqRetry(bool from_mem)
{
    const bool src_is_mem = (activeTask.type == TaskType::DMA_LOAD);
    const bool is_src_port = (from_mem == src_is_mem);

    if (is_src_port) {
        fatal_if(!srcBlocked || retryReadPkt == nullptr,
                 "%s: unexpected read-side retry without pending packet",
                 name());

        PacketPtr pkt = retryReadPkt;
        const Addr r_addr = pkt->getAddr();
        if (srcPort().sendTimingReq(pkt)) {
            retryReadPkt = nullptr;
            srcBlocked = false;

            DPRINTF(AccelDMA,
                    "Task #%lu: retried ReadReq addr=0x%lx succeeded\n",
                    activeTask.id, r_addr);

            if (bytesIssued < activeTask.num_bytes &&
                inflightBursts < maxInflight) {
                scheduleIssue();
            }
        } else {
            stats.readRetries++;
        }
    } else {
        dstBlocked = false;
        DPRINTF(AccelDMA,
                "Task #%lu: write-side retry wakeup (pendingWrites=%lu)\n",
                activeTask.id, pendingWrites.size());
        trySendWrites();
    }
}

void
DMA::functionalWriteMem(Addr addr, const std::vector<uint8_t> &data)
{
    for (size_t offset = 0; offset < data.size(); offset += burstSize) {
        const size_t chunk = std::min<size_t>(burstSize, data.size() - offset);
        auto req =
            std::make_shared<Request>(addr + offset, chunk, 0, requestorId);

        Packet pkt(req, MemCmd::WriteReq);
        pkt.allocate();
        pkt.setData(data.data() + offset);
        memPort.sendFunctional(&pkt);
    }

    DPRINTF(AccelDMA,
            "Functional write to off-chip memory: addr=0x%lx, bytes=%lu\n",
            addr, data.size());
}

void
DMA::functionalReadMem(Addr addr, std::vector<uint8_t> &data)
{
    for (size_t offset = 0; offset < data.size(); offset += burstSize) {
        const size_t chunk = std::min<size_t>(burstSize, data.size() - offset);
        auto req =
            std::make_shared<Request>(addr + offset, chunk, 0, requestorId);

        Packet pkt(req, MemCmd::ReadReq);
        pkt.allocate();
        memPort.sendFunctional(&pkt);

        const uint8_t *src = pkt.getConstPtr<uint8_t>();
        std::copy(src, src + chunk, data.data() + offset);
    }

    DPRINTF(AccelDMA,
            "Functional read from off-chip memory: addr=0x%lx, bytes=%lu\n",
            addr, data.size());
}

} // namespace accel
} // namespace gem5
