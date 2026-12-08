#include "accel/sram/shared_sram.hh"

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
SharedSRAM::SRAMPort::getAddrRanges() const
{
    return owner.handleGetAddrRanges();
}

Tick
SharedSRAM::SRAMPort::recvAtomic(PacketPtr pkt)
{
    return owner.handleAtomic(pkt);
}

void
SharedSRAM::SRAMPort::recvFunctional(PacketPtr pkt)
{
    owner.handleFunctional(pkt);
}

bool
SharedSRAM::SRAMPort::recvTimingReq(PacketPtr pkt)
{
    return owner.handleTimingReq(pkt);
}

void
SharedSRAM::SRAMPort::recvRespRetry()
{
    owner.handleRespRetry();
}

SharedSRAM::SRAMStats::SRAMStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(numReads, statistics::units::Count::get(),
               "Total SRAM read requests"),
      ADD_STAT(numWrites, statistics::units::Count::get(),
               "Total SRAM write requests"),
      ADD_STAT(readBytes, statistics::units::Byte::get(),
               "Total bytes read from SharedSRAM"),
      ADD_STAT(writeBytes, statistics::units::Byte::get(),
               "Total bytes written to SharedSRAM"),
      ADD_STAT(bankConflicts, statistics::units::Count::get(),
               "Total SRAM bank conflict events"),
      ADD_STAT(totalAccessTicks, statistics::units::Tick::get(),
               "Cumulative SRAM access latency in ticks"),
      ADD_STAT(avgAccessLatency, statistics::units::Tick::get(),
               "Average SRAM access latency in ticks")
{
    avgAccessLatency = totalAccessTicks / (numReads + numWrites);
}

SharedSRAM::SharedSRAM(const SharedSRAMParams &params)
    : memory::AbstractMemory(params),
      port(params.name + ".port", *this),
      numBanks(params.num_banks),
      bankWidth(params.bank_width),
      readLatency(params.read_latency),
      writeLatency(params.write_latency),
      cycleTime(params.cycle_time),
      dualPorted(params.port_type == "1R1W"),
      mappingPolicy(MappingPolicy::INTERLEAVED),
      bankReadFreeTick(params.num_banks, 0),
      bankWriteFreeTick(params.num_banks, 0),
      retryResp(false),
      dequeueEvent([this] { dequeueResponse(); }, name() + ".dequeueEvent"),
      stats(this)
{
    fatal_if(numBanks == 0, "%s: num_banks must be > 0", name());
    fatal_if(bankWidth == 0, "%s: bank_width must be > 0", name());
    fatal_if(params.port_type != "1RW" && params.port_type != "1R1W",
             "%s: unsupported port_type '%s' (expected '1RW' or '1R1W')",
             name(), params.port_type);

    if (params.mapping_policy == "interleaved") {
        mappingPolicy = MappingPolicy::INTERLEAVED;
    } else if (params.mapping_policy == "block") {
        mappingPolicy = MappingPolicy::BLOCK;
    } else if (params.mapping_policy == "xor") {
        mappingPolicy = MappingPolicy::XOR;
    } else {
        fatal("%s: unsupported mapping_policy '%s' "
              "(expected 'interleaved', 'block', or 'xor')",
              name(), params.mapping_policy);
    }

    DPRINTF(AccelSRAM,
            "Initialized SharedSRAM: range=%s, banks=%u, bank_width=%uB, "
            "r_lat=%lu, w_lat=%lu, cycle_time=%lu, port=%s, mapping=%s\n",
            getAddrRange().to_string(), numBanks, bankWidth,
            uint64_t(readLatency), uint64_t(writeLatency),
            uint64_t(cycleTime), params.port_type, params.mapping_policy);
}

void
SharedSRAM::init()
{
    memory::AbstractMemory::init();
    fatal_if(!port.isConnected(), "%s: ResponsePort is unconnected!", name());
    port.sendRangeChange();
}

Port &
SharedSRAM::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "port") {
        return port;
    }
    return memory::AbstractMemory::getPort(if_name, idx);
}

AddrRangeList
SharedSRAM::handleGetAddrRanges() const
{
    return { getAddrRange() };
}

unsigned
SharedSRAM::mapAddrToBank(Addr addr) const
{
    const Addr offset = addr - getAddrRange().start();
    const uint64_t line_idx = offset / bankWidth;

    switch (mappingPolicy) {
      case MappingPolicy::INTERLEAVED:
        return static_cast<unsigned>(line_idx % numBanks);

      case MappingPolicy::BLOCK: {
        const uint64_t bank_bytes =
            std::max<uint64_t>(bankWidth, getAddrRange().size() / numBanks);
        return static_cast<unsigned>((offset / bank_bytes) % numBanks);
      }

      case MappingPolicy::XOR: {
        const uint64_t high_idx = line_idx / numBanks;
        return static_cast<unsigned>((line_idx ^ high_idx) % numBanks);
      }
    }
    return 0;
}

Tick
SharedSRAM::handleAtomic(PacketPtr pkt)
{
    access(pkt);
    const Cycles lat = pkt->isRead() ? readLatency : writeLatency;
    return lat * clockPeriod();
}

void
SharedSRAM::handleFunctional(PacketPtr pkt)
{
    functionalAccess(pkt);
}

bool
SharedSRAM::handleTimingReq(PacketPtr pkt)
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
    const unsigned bank = mapAddrToBank(addr);

    Tick &free_tick =
        (dualPorted && !is_read) ? bankWriteFreeTick[bank]
                                 : bankReadFreeTick[bank];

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
            "%s addr=0x%lx size=%u -> bank=%u%s (arrive=%lu, start=%lu, "
            "ready=%lu, lat=%lu ticks)\n",
            is_read ? "Read" : "Write", addr, size, bank,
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
SharedSRAM::enqueueResponse(PacketPtr pkt, Tick ready_tick)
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
SharedSRAM::scheduleDequeue()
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
SharedSRAM::dequeueResponse()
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
SharedSRAM::handleRespRetry()
{
    assert(retryResp);
    retryResp = false;
    DPRINTF(AccelSRAM, "Received resp retry wakeup (queue=%lu)\n",
            respQueue.size());
    dequeueResponse();
}

} // namespace accel
} // namespace gem5
