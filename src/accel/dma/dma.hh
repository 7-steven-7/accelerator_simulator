#ifndef __ACCEL_DMA_DMA_HH__
#define __ACCEL_DMA_DMA_HH__

// =============================================================================
// DMA (Direct Memory Access Engine) Declaration
// Bridges off-chip MemCtrl (DRAM) and on-chip NoncoherentXBar (SharedSRAM):
//   1. Dual RequestPorts (memPort / sramPort) bound via SimObject::getPort();
//   2. Burst splitting + sliding window pipelining (inflight < max_inflight);
//   3. Asynchronous ReadResp -> WriteReq forwarding supporting out-of-order DRAM;
//   4. Independent source/destination Retry backpressure (retryReadPkt + pendingWrites);
//   5. Zero-latency Functional off-chip memory helpers for preload & verification.
// =============================================================================

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "accel/common/task.hh"
#include "base/statistics.hh"
#include "base/types.hh"
#include "mem/packet.hh"
#include "mem/port.hh"
#include "params/DMA.hh"
#include "sim/clocked_object.hh"
#include "sim/eventq.hh"

namespace gem5
{
namespace accel
{

class DMA : public ClockedObject
{
  private:
    class DMAPort : public RequestPort
    {
      private:
        DMA &owner;
        const bool isMemSide;

      public:
        DMAPort(const std::string &port_name, DMA &dma_owner, bool is_mem)
            : RequestPort(port_name), owner(dma_owner), isMemSide(is_mem)
        {
        }

      protected:
        bool recvTimingResp(PacketPtr pkt) override;
        void recvReqRetry() override;
    };

    DMAPort memPort;
    DMAPort sramPort;
    const RequestorID requestorId;
    const unsigned burstSize;
    const unsigned maxInflight;

    bool busy;
    TaskDesc activeTask;
    DoneCallback doneCallback;
    Tick taskStartTick;

    uint32_t bytesIssued;
    uint32_t burstsIssued;
    uint32_t burstsCompleted;
    uint32_t inflightBursts;

    bool srcBlocked;
    PacketPtr retryReadPkt;

    bool dstBlocked;
    std::deque<PacketPtr> pendingWrites;

    EventFunctionWrapper issueEvent;

    struct DMAStats : public statistics::Group
    {
        DMAStats(statistics::Group *parent);
        statistics::Scalar tasksCompleted;
        statistics::Scalar bytesTransferred;
        statistics::Scalar burstsSent;
        statistics::Scalar readRetries;
        statistics::Scalar writeRetries;
        statistics::Scalar busyCycles;
    } stats;

    DMAPort &srcPort();
    DMAPort &dstPort();

    void scheduleIssue();
    void tryIssueRead();
    void trySendWrites();

    bool handleTimingResp(PacketPtr pkt, bool from_mem);
    void handleReqRetry(bool from_mem);

  public:
    explicit DMA(const DMAParams &params);

    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;

    bool isBusy() const { return busy; }
    bool startTask(const TaskDesc &task, DoneCallback cb);

    void functionalWriteMem(Addr addr, const std::vector<uint8_t> &data);
    void functionalReadMem(Addr addr, std::vector<uint8_t> &data);
};

} // namespace accel
} // namespace gem5

#endif // __ACCEL_DMA_DMA_HH__
