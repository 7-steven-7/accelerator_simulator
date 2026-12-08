#ifndef __ACCEL_CONTROLLER_CONTROLLER_HH__
#define __ACCEL_CONTROLLER_CONTROLLER_HH__

// =============================================================================
// Controller Declaration
// Central hardware dispatcher coordinating DMA, multiple MXUs, and VectorUnit.
// Supports two scheduling policies via Python parameter `schedule_mode`:
//   - "serial"    : strict single-task in-order baseline;
//   - "scoreboard": dependency-tracking out-of-order issue enabling concurrent
//                   DMA + multi-MXU + VectorUnit pipelining.
// =============================================================================

#include <deque>
#include <functional>
#include <unordered_set>
#include <vector>

#include "accel/common/task.hh"
#include "accel/dma/dma.hh"
#include "accel/mxu/mxu.hh"
#include "accel/vector/vector_unit.hh"
#include "base/statistics.hh"
#include "params/Controller.hh"
#include "sim/clocked_object.hh"
#include "sim/eventq.hh"

namespace gem5
{
namespace accel
{

class Controller : public ClockedObject
{
  private:
    std::vector<MXU *> mxus;
    VectorUnit *vectorUnit;
    DMA *dma;
    const Cycles issueLatency;
    const bool useScoreboard;

    std::deque<TaskDesc> pendingTasks;
    std::unordered_set<uint64_t> completedTaskIds;
    uint64_t inflightCount;
    std::function<void()> allDoneCallback;

    EventFunctionWrapper issueEvent;

    struct ControllerStats : public statistics::Group
    {
        ControllerStats(statistics::Group *parent);
        statistics::Scalar tasksIssued;
        statistics::Scalar tasksCompleted;
        statistics::Scalar scoreboardSkips;
    } stats;

    bool areDepsSatisfied(const TaskDesc &task) const;
    void scheduleIssue();
    void tryIssue();
    bool tryDispatchTask(const TaskDesc &task);
    void onUnitDone(uint64_t task_id);

  public:
    explicit Controller(const ControllerParams &params);

    void enqueueTask(const TaskDesc &task);
    void setAllDoneCallback(std::function<void()> cb);
    void start();
    DMA *getDMA() const { return dma; }
};

} // namespace accel
} // namespace gem5

#endif // __ACCEL_CONTROLLER_CONTROLLER_HH__
