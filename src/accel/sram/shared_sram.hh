#ifndef __ACCEL_SRAM_SHARED_SRAM_HH__
#define __ACCEL_SRAM_SHARED_SRAM_HH__

// =============================================================================
// SharedSRAM (Multi-Bank On-Chip Scratchpad SRAM) Declaration
//   1. Inherits gem5::memory::AbstractMemory for true backing-store byte storage;
//   2. Exposes custom ResponsePort (SRAMPort) to on-chip NoncoherentXBar;
//   3. Supports interleaved / block / xor address-to-bank mapping policies;
//   4. Models per-bank conflict queueing under 1RW or 1R1W port configurations;
//   5. Tracks reads, writes, bytes, bankConflicts, and Formula avgAccessLatency.
// =============================================================================

#include <cstdint>
#include <list>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "base/types.hh"
#include "mem/abstract_mem.hh"
#include "mem/packet.hh"
#include "mem/port.hh"
#include "params/SharedSRAM.hh"
#include "sim/eventq.hh"

namespace gem5
{
namespace accel
{

class SharedSRAM : public memory::AbstractMemory
{
  private:
    enum class MappingPolicy
    {
        INTERLEAVED, // Low-order bank interleaving: (offset / bank_width) % num_banks
        BLOCK,       // High-order contiguous block per bank
        XOR,         // Low-order XOR high-order swizzle to break power-of-2 strides
    };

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
        SharedSRAM &owner;

      public:
        SRAMPort(const std::string &port_name, SharedSRAM &sram_owner)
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
    const unsigned numBanks;
    const unsigned bankWidth;
    const Cycles readLatency;
    const Cycles writeLatency;
    const Cycles cycleTime;
    const bool dualPorted;
    MappingPolicy mappingPolicy;

    std::vector<Tick> bankReadFreeTick;
    std::vector<Tick> bankWriteFreeTick;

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

    unsigned mapAddrToBank(Addr addr) const;
    void enqueueResponse(PacketPtr pkt, Tick ready_tick);
    void scheduleDequeue();
    void dequeueResponse();

    AddrRangeList handleGetAddrRanges() const;
    Tick handleAtomic(PacketPtr pkt);
    void handleFunctional(PacketPtr pkt);
    bool handleTimingReq(PacketPtr pkt);
    void handleRespRetry();

  public:
    explicit SharedSRAM(const SharedSRAMParams &params);

    void init() override;
    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;
};

} // namespace accel
} // namespace gem5

#endif // __ACCEL_SRAM_SHARED_SRAM_HH__
