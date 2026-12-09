#include "accel/sram/sram.hh"

#include <algorithm>
#include <iterator>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/AccelSRAM.hh"

namespace gem5
{
namespace accel
{

AddrRangeList
SRAM::SRAMPort::getAddrRanges() const
{
    return owner.handleGetAddrRanges();
}

Tick
SRAM::SRAMPort::recvAtomic(PacketPtr pkt)
{
    return owner.handleAtomic(pkt);
}

void
SRAM::SRAMPort::recvFunctional(PacketPtr pkt)
{
    owner.handleFunctional(pkt);
}

bool
SRAM::SRAMPort::recvTimingReq(PacketPtr pkt)
{
    return owner.handleTimingReq(pkt);
}

void
SRAM::SRAMPort::recvRespRetry()
{
    owner.handleRespRetry();
}

SRAM::SRAMStats::SRAMStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(numReads, statistics::units::Count::get(),
               "Total SRAM read requests"),
      ADD_STAT(numWrites, statistics::units::Count::get(),
               "Total SRAM write requests"),
      ADD_STAT(readBytes, statistics::units::Byte::get(),
               "Total bytes read from this SRAM bank"),
      ADD_STAT(writeBytes, statistics::units::Byte::get(),
               "Total bytes written to this SRAM bank"),
      ADD_STAT(bankConflicts, statistics::units::Count::get(),
               "Total bank conflict events on this SRAM bank"),
      ADD_STAT(totalAccessTicks, statistics::units::Tick::get(),
               "Cumulative SRAM access latency in ticks"),
      ADD_STAT(avgAccessLatency, statistics::units::Tick::get(),
               "Average SRAM access latency in ticks")
{
    avgAccessLatency = totalAccessTicks / (numReads + numWrites);
}

SRAM::SRAM(const SRAMParams &params)
    : memory::AbstractMemory(params),
      port(params.name + ".port", *this),
      readLatency(params.read_latency),
      writeLatency(params.write_latency),
      cycleTime(params.cycle_time),
      dualPorted(params.port_type == "1R1W"),
      readFreeTick(0),
      writeFreeTick(0),
      retryResp(false),
      dequeueEvent([this] { dequeueResponse(); }, name() + ".dequeueEvent"),
      stats(this)
{
    fatal_if(params.port_type != "1RW" && params.port_type != "1R1W",
             "%s: unsupported port_type '%s' (expected '1RW' or '1R1W')",
             name(), params.port_type);

    DPRINTF(AccelSRAM,
            "Initialized single-bank SRAM: range=%s, r_lat=%lu, w_lat=%lu, "
            "cycle_time=%lu, port=%s\n",
            getAddrRange().to_string(), uint64_t(readLatency),
            uint64_t(writeLatency), uint64_t(cycleTime), params.port_type);
}

void
SRAM::init()
{
    memory::AbstractMemory::init();
    fatal_if(!port.isConnected(), "%s: ResponsePort is unconnected!", name());
    port.sendRangeChange();
}

Port &
SRAM::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "port") {
        return port;
    }
    return memory::AbstractMemory::getPort(if_name, idx);
}

AddrRangeList
SRAM::handleGetAddrRanges() const
{
    return { getAddrRange() };
}

Tick
SRAM::handleAtomic(PacketPtr pkt)
{
    access(pkt);
    const Cycles lat = pkt->isRead() ? readLatency : writeLatency;
    return lat * clockPeriod();
}

void
SRAM::handleFunctional(PacketPtr pkt)
{
    functionalAccess(pkt);
}

bool
SRAM::handleTimingReq(PacketPtr pkt)
{
    panic_if(!(pkt->isRead() || pkt->isWrite()),
             "%s: unsupported packet %s", name(), pkt->print());

    const Tick receive_delay = pkt->headerDelay + pkt->payloadDelay;
    pkt->headerDelay = 0;
    pkt->payloadDelay = 0;
    const Tick arrival_tick = curTick() + receive_delay;

    const bool is_read = pkt->isRead();
    const Addr addr = pkt->getAddr();
    const unsigned size = pkt->getSize();

    Tick &free_tick = (dualPorted && !is_read) ? writeFreeTick : readFreeTick;

    bool conflict = false;
    Tick start_tick = arrival_tick;
    if (arrival_tick < free_tick) {
        conflict = true;
        start_tick = free_tick;
        stats.bankConflicts++;
    }

    free_tick = start_tick + cycleTime * clockPeriod();
    const Tick op_latency =
        (is_read ? readLatency : writeLatency) * clockPeriod();
    const Tick ready_tick = start_tick + op_latency;
    const Tick access_latency = ready_tick - arrival_tick;

    if (is_read) {
        stats.numReads++;
        stats.readBytes += size;
    } else {
        stats.numWrites++;
        stats.writeBytes += size;
    }
    stats.totalAccessTicks += access_latency;

    DPRINTF(AccelSRAM,
            "%s addr=0x%lx size=%u%s (arrive=%lu, start=%lu, ready=%lu, "
            "lat=%lu ticks)\n",
            is_read ? "Read" : "Write", addr, size,
            conflict ? " [CONFLICT]" : "", arrival_tick, start_tick,
            ready_tick, access_latency);

    const bool needs_resp = pkt->needsResponse();
    access(pkt);

    if (needs_resp) {
        enqueueResponse(pkt, ready_tick);
    } else {
        delete pkt;
    }
    return true;
}

void
SRAM::enqueueResponse(PacketPtr pkt, Tick ready_tick)
{
    auto it = respQueue.end();
    while (it != respQueue.begin()) {
        auto prev = std::prev(it);
        if (prev->readyTick <= ready_tick || prev->pkt->matchAddr(pkt)) {
            break;
        }
        it = prev;
    }
    respQueue.emplace(it, ready_tick, pkt);
    scheduleDequeue();
}

void
SRAM::scheduleDequeue()
{
    if (retryResp || respQueue.empty()) {
        return;
    }
    const Tick next_tick = std::max(curTick(), respQueue.front().readyTick);
    if (!dequeueEvent.scheduled()) {
        schedule(dequeueEvent, next_tick);
    } else if (next_tick < dequeueEvent.when()) {
        reschedule(dequeueEvent, next_tick);
    }
}

void
SRAM::dequeueResponse()
{
    if (retryResp || respQueue.empty()) {
        return;
    }

    while (!respQueue.empty() && respQueue.front().readyTick <= curTick()) {
        PacketPtr pkt = respQueue.front().pkt;
        const Addr addr = pkt->getAddr();
        if (port.sendTimingResp(pkt)) {
            respQueue.pop_front();
        } else {
            retryResp = true;
            DPRINTF(AccelSRAM,
                    "Response addr=0x%lx RETRY from upstream (queue=%lu)\n",
                    addr, respQueue.size());
            return;
        }
    }
    scheduleDequeue();
}

void
SRAM::handleRespRetry()
{
    assert(retryResp);
    retryResp = false;
    DPRINTF(AccelSRAM, "Received resp retry wakeup (queue=%lu)\n",
            respQueue.size());
    dequeueResponse();
}

} // namespace accel
} // namespace gem5
