#ifndef __ACCEL_COMMON_TASK_HH__
#define __ACCEL_COMMON_TASK_HH__

// =============================================================================
// Common Task Descriptor Definition
// Shared between WorkloadDriver, Controller, DMA, MXU, and VectorUnit.
// =============================================================================

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gem5
{
namespace accel
{

enum class TaskType
{
    MATMUL,             // Matrix multiplication C[m,n] =/+ (A[m,k] * B) >> rshift (MXU)
    VEC_ACT,            // Element-wise ReLU activation (VectorUnit)
    VEC_NORM,           // Mean-centered normalization (VectorUnit)
    VEC_REDUCT,         // Vector sum reduction (VectorUnit)
    VEC_SOFTMAX,        // Row-wise fixed-point INT16 Softmax Q7.8 -> Q0.12 (VectorUnit)
    VEC_ONLINE_SOFTMAX, // FlashAttention tile online Softmax + state update (VectorUnit)
    VEC_ROW_SCALE,      // Row-wise scaling O_i = (alpha * O_i) >> 12 (VectorUnit)
    VEC_ROW_DIV,        // Row-wise normalization O_i = (O_i * 4096) / l_i (VectorUnit)
    DMA_LOAD,           // Off-chip DRAM -> On-chip SharedSRAM transfer (DMA)
    DMA_STORE,          // On-chip SharedSRAM -> Off-chip DRAM transfer (DMA)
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
      case TaskType::VEC_SOFTMAX:
        return "VEC_SOFTMAX";
      case TaskType::VEC_ONLINE_SOFTMAX:
        return "VEC_ONLINE_SOFTMAX";
      case TaskType::VEC_ROW_SCALE:
        return "VEC_ROW_SCALE";
      case TaskType::VEC_ROW_DIV:
        return "VEC_ROW_DIV";
      case TaskType::DMA_LOAD:
        return "DMA_LOAD";
      case TaskType::DMA_STORE:
        return "DMA_STORE";
    }
    return "UNKNOWN";
}

inline bool
taskTypeFromStr(const std::string &s, TaskType &out)
{
    if (s == "MATMUL") { out = TaskType::MATMUL; return true; }
    if (s == "VEC_ACT") { out = TaskType::VEC_ACT; return true; }
    if (s == "VEC_NORM") { out = TaskType::VEC_NORM; return true; }
    if (s == "VEC_REDUCT") { out = TaskType::VEC_REDUCT; return true; }
    if (s == "VEC_SOFTMAX") { out = TaskType::VEC_SOFTMAX; return true; }
    if (s == "VEC_ONLINE_SOFTMAX") { out = TaskType::VEC_ONLINE_SOFTMAX; return true; }
    if (s == "VEC_ROW_SCALE") { out = TaskType::VEC_ROW_SCALE; return true; }
    if (s == "VEC_ROW_DIV") { out = TaskType::VEC_ROW_DIV; return true; }
    if (s == "DMA_LOAD") { out = TaskType::DMA_LOAD; return true; }
    if (s == "DMA_STORE") { out = TaskType::DMA_STORE; return true; }
    return false;
}

// Per-row FlashAttention online softmax state stored in SharedSRAM (8 bytes/row)
struct SoftmaxRowState
{
    int16_t m;     // Running row max in Q7.8 fixed-point
    int16_t alpha; // Rescale factor exp(m_old - m_new) in Q0.12 [0..4096]
    int32_t l;     // Running row exp sum in Q0.12 units
};
static_assert(sizeof(SoftmaxRowState) == 8, "SoftmaxRowState must be 8 bytes");

struct TaskDesc
{
    uint64_t id = 0;                  // Unique task identifier
    TaskType type = TaskType::MATMUL; // Operator / transfer type
    uint32_t tile_id = 0;             // Logical tile index

    // Matrix / 2D row-col dimensions
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;

    // Vector element count (for VectorUnit tasks)
    uint32_t length = 0;

    // Physical addresses and transfer sizes
    uint64_t src_addr = 0;
    uint64_t wgt_addr = 0;
    uint64_t dst_addr = 0;
    uint64_t aux_addr = 0;  // Optional auxiliary SRAM buffer (e.g., SoftmaxRowState)
    uint32_t num_bytes = 0; // Transfer bytes (DMA_LOAD / DMA_STORE)
    uint32_t aux_bytes = 0; // Auxiliary buffer size in bytes

    // Compute modifier flags
    bool accumulate = false;  // MATMUL: C += (A * B) >> rshift
    bool transpose_b = false; // MATMUL: B stored as [n, k] row-major (A * B^T)
    uint8_t rshift = 0;       // MATMUL: arithmetic right-shift before saturation
    bool init_state = false;  // VEC_ONLINE_SOFTMAX: initialize (m, l) for j == 0

    // Producer task IDs that must complete before this task may be issued
    std::vector<uint64_t> deps;
};

using DoneCallback = std::function<void(uint64_t task_id)>;

} // namespace accel
} // namespace gem5

#endif // __ACCEL_COMMON_TASK_HH__
