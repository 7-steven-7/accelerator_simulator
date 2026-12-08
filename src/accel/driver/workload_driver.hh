#ifndef __ACCEL_DRIVER_WORKLOAD_DRIVER_HH__
#define __ACCEL_DRIVER_WORKLOAD_DRIVER_HH__

// =============================================================================
// WorkloadDriver Declaration
// Supports two execution modes:
//   1. Built-in tiled GEMM + Vector mode (when `program_file` is empty);
//   2. Generic external NPU program mode (.ntask + dram_init.bin + golden.bin)
//      compiled by Python operator mappers (Conv2D, FlashAttention, etc.).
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

    // Built-in GEMM workload parameters
    const uint32_t numTiles;
    const uint32_t tileM;
    const uint32_t tileN;
    const uint32_t tileK;
    TaskType vecTaskType;
    const bool useDoubleBuffer;
    const bool preloadAll;

    // External .ntask program parameters
    const std::string programFile;
    const std::string dramInitFile;
    const Addr dramInitAddr;
    const std::string goldenFile;
    const Addr verifyDramAddr;
    const uint32_t verifyBytes;

    std::vector<std::vector<int16_t>> expectedOutputs;
    std::vector<Addr> outputAddrs;

    EventFunctionWrapper startEvent;

    void launchWorkload();
    void launchBuiltinGemm();
    void launchExternalProgram();
    void onWorkloadComplete();
    void verifyOutputs();
    void verifyExternalOutput();

  public:
    explicit WorkloadDriver(const WorkloadDriverParams &params);

    void startup() override;
};

} // namespace accel
} // namespace gem5

#endif // __ACCEL_DRIVER_WORKLOAD_DRIVER_HH__
