#ifndef __ACCEL_COMMON_TASK_HH__
#define __ACCEL_COMMON_TASK_HH__

// =============================================================================
// Common Task Descriptor Definition
// Shared between WorkloadDriver, Controller, DMA, MXU, and VectorUnit.
// =============================================================================

#include <cstdint>
#include <functional>
#include <vector>

namespace gem5
{
namespace accel
{

enum class TaskType
{
    MATMUL,     // Matrix multiplication C[m,n] = A[m,k] * B[k,n] (MXU)
    VEC_ACT,    // Element-wise activation, e.g., ReLU (VectorUnit)
    VEC_NORM,   // Mean-centered normalization (VectorUnit)
    VEC_REDUCT, // Vector sum reduction (VectorUnit)
    DMA_LOAD,   // Off-chip DRAM -> On-chip SharedSRAM transfer (DMA)
    DMA_STORE,  // On-chip SharedSRAM -> Off-chip DRAM transfer (DMA)
};

inline const char *
taskTypeToStr(TaskType type)
{
    switch (type) {
      case TaskType::MATMUL:
        return "MATMUL";
      case TaskType::VEC_ACT:
        return "VEC_ACT";
      case TaskType::VEC_NORM:
        return "VEC_NORM";
      case TaskType::VEC_REDUCT:
        return "VEC_REDUCT";
      case TaskType::DMA_LOAD:
        return "DMA_LOAD";
      case TaskType::DMA_STORE:
        return "DMA_STORE";
    }
    return "UNKNOWN";
}

struct TaskDesc
{
    uint64_t id = 0;                  // Unique task identifier
    TaskType type = TaskType::MATMUL; // Operator / transfer type
    uint32_t tile_id = 0;             // Logical tile index

    // Matrix dimensions (MATMUL)
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;

    // Vector element count (VEC_ACT / VEC_NORM / VEC_REDUCT)
    uint32_t length = 0;

    // Physical addresses and transfer size
    uint64_t src_addr = 0;
    uint64_t wgt_addr = 0;
    uint64_t dst_addr = 0;
    uint32_t num_bytes = 0;

    // Producer task IDs that must complete before this task may be issued
    std::vector<uint64_t> deps;
};

using DoneCallback = std::function<void(uint64_t task_id)>;

} // namespace accel
} // namespace gem5

#endif // __ACCEL_COMMON_TASK_HH__
