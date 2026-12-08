#ifndef __ACCEL_VECTOR_VECTOR_UNIT_HH__
#define __ACCEL_VECTOR_VECTOR_UNIT_HH__

// =============================================================================
// VectorUnit Declaration (Act / Norm / Reduct / Fixed-Point Softmax & Scaling)
// Hardware FSM:
//   IDLE -> READ_IN -> [READ_AUX] -> COMPUTE -> WRITE_OUT -> [WRITE_AUX] -> IDLE
//   - Connects to on-chip NoncoherentXBar / SharedSRAM via RequestPort;
//   - Pure integer INT16 arithmetic (257-entry LUT + linear interpolation exp).
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "accel/common/task.hh"
#include "base/statistics.hh"
#include "base/types.hh"
#include "mem/packet.hh"
#include "mem/port.hh"
#include "params/VectorUnit.hh"
#include "sim/clocked_object.hh"
#include "sim/eventq.hh"

namespace gem5
{
namespace accel
{

class VectorUnit : public ClockedObject
{
  private:
    enum class Phase
    {
        IDLE,
        READ_IN,
        READ_AUX,
        COMPUTE,
        WRITE_OUT,
        WRITE_AUX,
    };

    class VecPort : public RequestPort
    {
      private:
        VectorUnit &owner;

      public:
        VecPort(const std::string &port_name, VectorUnit &vec_owner)
            : RequestPort(port_name), owner(vec_owner)
        {
        }

      protected:
        bool recvTimingResp(PacketPtr pkt) override;
        void recvReqRetry() override;
    };

    // ---- Hardware port & static parameters ----
    VecPort sramPort;
    const RequestorID requestorId;
    const unsigned vecLanes;
    const Cycles actLatency;
    const Cycles normLatency;
    const Cycles reductLatency;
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

    std::vector<uint8_t> inBuf;
    std::vector<uint8_t> outBuf;
    std::vector<uint8_t> auxBuf;

    EventFunctionWrapper memIssueEvent;
    EventFunctionWrapper computeDoneEvent;

    // ---- Statistics ----
    struct VectorStats : public statistics::Group
    {
        VectorStats(statistics::Group *parent);
        statistics::Scalar actTasks;
        statistics::Scalar normTasks;
        statistics::Scalar reductTasks;
        statistics::Scalar softmaxTasks;
        statistics::Scalar computeCycles;
        statistics::Scalar busyCycles;
        statistics::Scalar sramReadBytes;
        statistics::Scalar sramWriteBytes;
        statistics::Scalar sramRetries;
    } stats;

    bool needsReadAux(const TaskDesc &task) const;
    bool needsWriteAux(const TaskDesc &task) const;
    Cycles estimateComputeCycles(const TaskDesc &task) const;
    void beginMemoryPhase(Phase next_phase, Addr base_addr, uint32_t num_bytes);
    void scheduleMemIssue();
    void tryIssueMem();
    void startComputePhase();
    void performFunctionalOp();
    void onComputeDone();
    void finishTask();

    bool handleTimingResp(PacketPtr pkt);
    void handleReqRetry();

  public:
    explicit VectorUnit(const VectorUnitParams &params);

    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;

    bool isBusy() const { return busy; }
    bool startTask(const TaskDesc &task, DoneCallback cb);
};

} // namespace accel
} // namespace gem5

#endif // __ACCEL_VECTOR_VECTOR_UNIT_HH__
