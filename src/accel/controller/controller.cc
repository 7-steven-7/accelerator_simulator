#include "accel/controller/controller.hh"

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/AccelCtrl.hh"

namespace gem5
{
namespace accel
{

Controller::ControllerStats::ControllerStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(tasksIssued, statistics::units::Count::get(),
               "Total tasks dispatched by Controller"),
      ADD_STAT(tasksCompleted, statistics::units::Count::get(),
               "Total tasks completed by Controller"),
      ADD_STAT(scoreboardSkips, statistics::units::Count::get(),
               "Tasks issued out-of-order past a blocked head via Scoreboard")
{
}

Controller::Controller(const ControllerParams &params)
    : ClockedObject(params),
      mxus(params.mxus),
      vectorUnit(params.vector_unit),
      dma(params.dma),
      issueLatency(params.issue_latency),
      useScoreboard(params.schedule_mode == "scoreboard"),
      inflightCount(0),
      issueEvent([this] { tryIssue(); }, name() + ".issueEvent"),
      stats(this)
{
    fatal_if(mxus.empty(), "%s: at least one MXU is required", name());
    fatal_if(!vectorUnit, "%s: VectorUnit must be non-null", name());
    fatal_if(!dma, "%s: DMA must be non-null", name());
    fatal_if(params.schedule_mode != "serial" &&
                 params.schedule_mode != "scoreboard",
             "%s: unsupported schedule_mode '%s' (expected 'serial' or "
             "'scoreboard')",
             name(), params.schedule_mode);

    DPRINTF(AccelCtrl,
            "Initialized Controller with %lu MXU(s), 1 VectorUnit, 1 DMA "
            "(schedule_mode=%s)\n",
            mxus.size(), params.schedule_mode);
}

void
Controller::enqueueTask(const TaskDesc &task)
{
    pendingTasks.push_back(task);
    DPRINTF(AccelCtrl,
            "Enqueued task #%lu (%s, tile=%u, deps=%lu), queue depth=%lu\n",
            task.id, taskTypeToStr(task.type), task.tile_id,
            task.deps.size(), pendingTasks.size());
}

void
Controller::setAllDoneCallback(std::function<void()> cb)
{
    allDoneCallback = std::move(cb);
}

void
Controller::start()
{
    DPRINTF(AccelCtrl, "Controller started with %lu pending task(s)\n",
            pendingTasks.size());
    scheduleIssue();
}

bool
Controller::areDepsSatisfied(const TaskDesc &task) const
{
    for (uint64_t dep_id : task.deps) {
        if (completedTaskIds.find(dep_id) == completedTaskIds.end()) {
            return false;
        }
    }
    return true;
}

void
Controller::scheduleIssue()
{
    if (!pendingTasks.empty() && !issueEvent.scheduled()) {
        schedule(issueEvent, clockEdge(issueLatency));
    }
}

bool
Controller::tryDispatchTask(const TaskDesc &task)
{
    auto cb = [this](uint64_t done_id) { onUnitDone(done_id); };

    switch (task.type) {
      case TaskType::MATMUL:
        for (auto *mxu : mxus) {
            if (!mxu->isBusy()) {
                DPRINTF(AccelCtrl,
                        "Dispatching task #%lu (MATMUL, tile=%u) to MXU[%u]\n",
                        task.id, task.tile_id, mxu->getId());
                return mxu->startTask(task, cb);
            }
        }
        return false;

      case TaskType::VEC_ACT:
      case TaskType::VEC_NORM:
      case TaskType::VEC_REDUCT:
      case TaskType::VEC_SOFTMAX:
      case TaskType::VEC_ONLINE_SOFTMAX:
      case TaskType::VEC_ROW_SCALE:
      case TaskType::VEC_ROW_DIV:
        if (!vectorUnit->isBusy()) {
            DPRINTF(AccelCtrl,
                    "Dispatching task #%lu (%s, tile=%u) to VectorUnit\n",
                    task.id, taskTypeToStr(task.type), task.tile_id);
            return vectorUnit->startTask(task, cb);
        }
        return false;

      case TaskType::DMA_LOAD:
      case TaskType::DMA_STORE:
        if (!dma->isBusy()) {
            DPRINTF(AccelCtrl,
                    "Dispatching task #%lu (%s, tile=%u) to DMA\n",
                    task.id, taskTypeToStr(task.type), task.tile_id);
            return dma->startTask(task, cb);
        }
        return false;
    }
    return false;
}

void
Controller::tryIssue()
{
    if (!useScoreboard) {
        if (inflightCount > 0 || pendingTasks.empty()) {
            return;
        }
        const TaskDesc task = pendingTasks.front();
        if (areDepsSatisfied(task) && tryDispatchTask(task)) {
            pendingTasks.pop_front();
            inflightCount++;
            stats.tasksIssued++;
        }
        return;
    }

    for (auto it = pendingTasks.begin(); it != pendingTasks.end();) {
        if (!areDepsSatisfied(*it)) {
            ++it;
            continue;
        }
        const bool bypassed_head = (it != pendingTasks.begin());
        if (tryDispatchTask(*it)) {
            if (bypassed_head) {
                stats.scoreboardSkips++;
                DPRINTF(AccelCtrl,
                        "Scoreboard bypassed blocked head to issue task #%lu "
                        "(%s, tile=%u)\n",
                        it->id, taskTypeToStr(it->type), it->tile_id);
            }
            it = pendingTasks.erase(it);
            inflightCount++;
            stats.tasksIssued++;
        } else {
            ++it;
        }
    }
}

void
Controller::onUnitDone(uint64_t task_id)
{
    assert(inflightCount > 0);
    completedTaskIds.insert(task_id);
    inflightCount--;
    stats.tasksCompleted++;

    DPRINTF(AccelCtrl,
            "Task #%lu finished (inflight=%lu, pending=%lu)\n",
            task_id, inflightCount, pendingTasks.size());

    if (!pendingTasks.empty()) {
        scheduleIssue();
    } else if (inflightCount == 0 && allDoneCallback) {
        DPRINTF(AccelCtrl, "All tasks completed at cycle %lu\n",
                uint64_t(curCycle()));
        allDoneCallback();
    }
}

} // namespace accel
} // namespace gem5
