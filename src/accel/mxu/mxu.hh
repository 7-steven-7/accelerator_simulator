#ifndef __ACCEL_MXU_MXU_HH__
#define __ACCEL_MXU_MXU_HH__

// =============================================================================
// MXU (Matrix Execution Unit) Declaration
// Hardware FSM:
//   IDLE -> READ_A -> READ_B -> [READ_C if accumulate] -> COMPUTE -> WRITE_C
//   - Connects to on-chip NoncoherentXBar / SharedSRAM via RequestPort;
//   - Supports burst pipelining (max_inflight), Retry backpressure, K-dim
//     partial-sum accumulation, optional B^T indexing, and INT16 rshift scaling.
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "accel/common/task.hh"
#include "base/statistics.hh"
#include "base/types.hh"
#include "mem/packet.hh"
#include "mem/port.hh"
#include "params/MXU.hh"
#include "sim/clocked_object.hh"
#include "sim/eventq.hh"

namespace gem5
{
namespace accel
{

class MXU : public ClockedObject
{
  private:
    enum class Phase
    {
        IDLE,
        READ_A,
        READ_B,
        READ_C,
        COMPUTE,
        WRITE_C,
    };

    class MXUPort : public RequestPort
    {
      private:
        MXU &owner;

      public:
        MXUPort(const std::string &port_name, MXU &mxu_owner)
            : RequestPort(port_name), owner(mxu_owner)
        {
        }

      protected:
        bool recvTimingResp(PacketPtr pkt) override;
        void recvReqRetry() override;
    };

    // ---- Hardware port & static architectural parameters ----
    MXUPort sramPort;
    const RequestorID requestorId;
    const unsigned mxuId;
    const unsigned arrayRows;
    const unsigned arrayCols;
    const Cycles defaultLatency;
    const unsigned burstSize;
    const unsigned maxInflight;
    const unsigned elemBytes;
    const bool functionalCompute;

    // ---- Runtime FSM & SRAM burst transaction state ----
    bool busy;
    Phase phase;
    TaskDesc currentTask;
    DoneCallback doneCallback;
    Tick taskStartTick;

    Addr phaseBaseAddr;
    uint32_t phaseTotalBytes;
    uint32_t bytesIssued;
    uint32_t burstsIssued;
    uint32_t burstsCompleted;
    uint32_t inflightBursts;

    bool portBlocked;
    PacketPtr retryPkt;

    std::vector<uint8_t> bufA;
    std::vector<uint8_t> bufB;
    std::vector<uint8_t> bufC;

    EventFunctionWrapper memIssueEvent;
    EventFunctionWrapper computeDoneEvent;

    // ---- Statistics ----
    struct MXUStats : public statistics::Group
    {
        MXUStats(statistics::Group *parent);
        statistics::Scalar tasksCompleted;
        statistics::Scalar computeCycles;
        statistics::Scalar busyCycles;
        statistics::Scalar sramReadBytes;
        statistics::Scalar sramWriteBytes;
        statistics::Scalar sramRetries;
    } stats;

    Cycles estimateComputeCycles(const TaskDesc &task) const;
    void beginMemoryPhase(Phase next_phase, Addr base_addr, uint32_t num_bytes);
    void scheduleMemIssue();
    void tryIssueMem();
    void startComputePhase();
    void performFunctionalGemm();
    void onComputeDone();
    void finishTask();

    bool handleTimingResp(PacketPtr pkt);
    void handleReqRetry();

  public:
    explicit MXU(const MXUParams &params);

    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;

    unsigned getId() const { return mxuId; }
    bool isBusy() const { return busy; }
    bool startTask(const TaskDesc &task, DoneCallback cb);
};

} // namespace accel
} // namespace gem5

#endif // __ACCEL_MXU_MXU_HH__
