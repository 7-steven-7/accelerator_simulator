#ifndef __ACCEL_SRAM_SRAM_HH__
#define __ACCEL_SRAM_SRAM_HH__

// =============================================================================
// SRAM (Single-Bank On-Chip Scratchpad SRAM Macro) Declaration
// Models ONE physical SRAM bank:
//   1. Inherits gem5::memory::AbstractMemory for true backing-store byte storage
//      (supports contiguous, interleaved, and XOR-masked AddrRanges natively);
//   2. Exposes a dedicated ResponsePort (SRAMPort) to on-chip NoncoherentXBar;
//   3. Models bank conflict queueing under 1RW or 1R1W port configurations;
//   4. Maintains an ordered response queue preserving same-address ordering;
//   5. Multi-bank on-chip SRAM topologies are composed in the system config by
//      instantiating N single-bank SRAM objects connected to N XBar ports.
// =============================================================================

#include <cstdint>
#include <list>
#include <string>

#include "base/statistics.hh"
#include "base/types.hh"
#include "mem/abstract_mem.hh"
#include "mem/packet.hh"
#include "mem/port.hh"
#include "params/SRAM.hh"
#include "sim/eventq.hh"

namespace gem5
{
namespace accel
{

class SRAM : public memory::AbstractMemory
{
  private:
    struct DeferredResp
    {
        Tick readyTick;
        PacketPtr pkt;

        DeferredResp(Tick ready_tick, PacketPtr packet)
            : readyTick(ready_tick), pkt(packet)
        {
        }
    };

    class SRAMPort : public ResponsePort
    {
      private:
        SRAM &owner;

      public:
        SRAMPort(const std::string &port_name, SRAM &sram_owner)
            : ResponsePort(port_name), owner(sram_owner)
        {
        }

      protected:
        AddrRangeList getAddrRanges() const override;
        Tick recvAtomic(PacketPtr pkt) override;
        void recvFunctional(PacketPtr pkt) override;
        bool recvTimingReq(PacketPtr pkt) override;
        void recvRespRetry() override;
    };

    SRAMPort port;
    const Cycles readLatency;
    const Cycles writeLatency;
    const Cycles cycleTime;
    const bool dualPorted;

    // Next cycle tick when this single bank is free to accept a new access.
    // In 1RW mode, reads and writes share readFreeTick; in 1R1W mode, reads
    // use readFreeTick and writes use writeFreeTick independently.
    Tick readFreeTick;
    Tick writeFreeTick;

    std::list<DeferredResp> respQueue;
    bool retryResp;
    EventFunctionWrapper dequeueEvent;

    struct SRAMStats : public statistics::Group
    {
        SRAMStats(statistics::Group *parent);
        statistics::Scalar numReads;
        statistics::Scalar numWrites;
        statistics::Scalar readBytes;
        statistics::Scalar writeBytes;
        statistics::Scalar bankConflicts;
        statistics::Scalar totalAccessTicks;
        statistics::Formula avgAccessLatency;
    } stats;

    void enqueueResponse(PacketPtr pkt, Tick ready_tick);
    void scheduleDequeue();
    void dequeueResponse();

    AddrRangeList handleGetAddrRanges() const;
    Tick handleAtomic(PacketPtr pkt);
    void handleFunctional(PacketPtr pkt);
    bool handleTimingReq(PacketPtr pkt);
    void handleRespRetry();

  public:
    explicit SRAM(const SRAMParams &params);

    void init() override;
    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;
};

} // namespace accel
} // namespace gem5

#endif // __ACCEL_SRAM_SRAM_HH__
