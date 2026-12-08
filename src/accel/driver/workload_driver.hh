#ifndef __ACCEL_DRIVER_WORKLOAD_DRIVER_HH__
#define __ACCEL_DRIVER_WORKLOAD_DRIVER_HH__

// =============================================================================
// WorkloadDriver Declaration
// Generates tiled GEMM + Vector (Act / Norm / Reduct) operator DAGs,
// preloads off-chip DDR input matrices via Functional access, dispatches the
// dependency graph to Controller, and verifies bit-exact numerical output.
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "accel/controller/controller.hh"
#include "base/types.hh"
#include "params/WorkloadDriver.hh"
#include "sim/eventq.hh"
#include "sim/sim_object.hh"

namespace gem5
{
namespace accel
{

class WorkloadDriver : public SimObject
{
  private:
    Controller *controller;
    const Tick startDelay;
    const Addr sramBaseAddr;

    const uint32_t numTiles;
    const uint32_t tileM;
    const uint32_t tileN;
    const uint32_t tileK;
    TaskType vecTaskType;
    const bool useDoubleBuffer;
    const bool preloadAll;

    std::vector<std::vector<int16_t>> expectedOutputs;
    std::vector<Addr> outputAddrs;

    EventFunctionWrapper startEvent;

    void launchWorkload();
    void onWorkloadComplete();
    void verifyOutputs();

  public:
    explicit WorkloadDriver(const WorkloadDriverParams &params);

    void startup() override;
};

} // namespace accel
} // namespace gem5

#endif // __ACCEL_DRIVER_WORKLOAD_DRIVER_HH__
