#include "accel/driver/workload_driver.hh"

#include <algorithm>
#include <cstring>
#include <limits>

#include "accel/common/task.hh"
#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/AccelDriver.hh"
#include "sim/sim_exit.hh"

namespace gem5
{
namespace accel
{

WorkloadDriver::WorkloadDriver(const WorkloadDriverParams &params)
    : SimObject(params),
      controller(params.controller),
      startDelay(params.start_delay),
      sramBaseAddr(params.sram_base_addr),
      numTiles(params.num_tiles),
      tileM(params.tile_m),
      tileN(params.tile_n),
      tileK(params.tile_k),
      vecTaskType(TaskType::VEC_ACT),
      useDoubleBuffer(params.use_double_buffer),
      preloadAll(params.preload_all),
      startEvent([this] { launchWorkload(); }, name() + ".startEvent")
{
    fatal_if(!controller, "%s: controller must be non-null", name());
    fatal_if(numTiles == 0, "%s: num_tiles must be > 0", name());
    fatal_if(tileM == 0 || tileN == 0 || tileK == 0,
             "%s: tile dimensions must be > 0", name());

    if (params.vector_op == "act") {
        vecTaskType = TaskType::VEC_ACT;
    } else if (params.vector_op == "norm") {
        vecTaskType = TaskType::VEC_NORM;
    } else if (params.vector_op == "reduct") {
        vecTaskType = TaskType::VEC_REDUCT;
    } else {
        fatal("%s: unsupported vector_op '%s' (expected 'act', 'norm', or "
              "'reduct')",
              name(), params.vector_op);
    }

    DPRINTF(AccelDriver,
            "Initialized WorkloadDriver (tiles=%u, %ux%ux%u, vec_op=%s, "
            "double_buf=%d, preload_all=%d)\n",
            numTiles, tileM, tileN, tileK, taskTypeToStr(vecTaskType),
            int(useDoubleBuffer), int(preloadAll));
}

void
WorkloadDriver::startup()
{
    schedule(startEvent, curTick() + startDelay);
}

void
WorkloadDriver::launchWorkload()
{
    DMA *dma = controller->getDMA();
    fatal_if(!dma, "%s: controller has null DMA", name());

    const uint32_t elem_bytes = sizeof(int16_t);
    const uint32_t bytes_a = tileM * tileK * elem_bytes;
    const uint32_t bytes_b = tileK * tileN * elem_bytes;
    const uint32_t bytes_c = tileM * tileN * elem_bytes;

    // 4KB-aligned per-tensor region stride inside each on-chip SRAM slot
    const uint64_t region_stride =
        std::max<uint64_t>(0x1000, ((std::max({bytes_a, bytes_b, bytes_c}) +
                                     0xFFF) /
                                    0x1000) *
                                       0x1000);
    const uint64_t slot_stride = 4 * region_stride;
    const uint32_t num_slots =
        preloadAll ? numTiles
                   : (useDoubleBuffer ? std::min<uint32_t>(numTiles, 4) : 1);

    DPRINTF(AccelDriver,
            "Launching tiled workload: %u tile(s), %ux%ux%u INT16, "
            "vec_op=%s, slots=%u\n",
            numTiles, tileM, tileN, tileK, taskTypeToStr(vecTaskType),
            num_slots);

    controller->setAllDoneCallback([this] { onWorkloadComplete(); });

    expectedOutputs.assign(numTiles, {});
    outputAddrs.assign(numTiles, 0);

    std::vector<uint64_t> matmul_ids(numTiles, 0);
    std::vector<uint64_t> vec_ids(numTiles, 0);
    std::vector<uint64_t> store_ids(numTiles, 0);

    uint64_t next_id = 0;
    std::vector<TaskDesc> preload_loads;
    std::vector<TaskDesc> preload_computes;
    std::vector<uint64_t> all_load_ids;

    for (uint32_t t = 0; t < numTiles; ++t) {
        const Addr ddr_a = 0x00000000ULL + t * region_stride;
        const Addr ddr_b = 0x00100000ULL + t * region_stride;
        const Addr ddr_y = 0x00200000ULL + t * region_stride;
        outputAddrs[t] = ddr_y;

        // 1. Generate deterministic signed INT16 inputs A_t, B_t
        std::vector<int16_t> mat_a(tileM * tileK);
        std::vector<int16_t> mat_b(tileK * tileN);
        for (size_t i = 0; i < mat_a.size(); ++i) {
            mat_a[i] = static_cast<int16_t>(((i * 7 + t * 5 + 3) % 9) - 4);
        }
        for (size_t i = 0; i < mat_b.size(); ++i) {
            mat_b[i] = static_cast<int16_t>(((i * 11 + t * 3 + 1) % 9) - 4);
        }

        // 2. Compute CPU golden reference: C = A * B, Y = VecOp(C)
        const uint32_t num_elems = tileM * tileN;
        std::vector<int16_t> mat_c(num_elems, 0);
        for (uint32_t i = 0; i < tileM; ++i) {
            for (uint32_t j = 0; j < tileN; ++j) {
                int32_t acc = 0;
                for (uint32_t k = 0; k < tileK; ++k) {
                    acc += static_cast<int32_t>(mat_a[i * tileK + k]) *
                           static_cast<int32_t>(mat_b[k * tileN + j]);
                }
                acc = std::clamp<int32_t>(
                    acc, std::numeric_limits<int16_t>::min(),
                    std::numeric_limits<int16_t>::max());
                mat_c[i * tileN + j] = static_cast<int16_t>(acc);
            }
        }

        expectedOutputs[t].assign(num_elems, 0);
        if (vecTaskType == TaskType::VEC_ACT) {
            for (uint32_t i = 0; i < num_elems; ++i) {
                expectedOutputs[t][i] = (mat_c[i] > 0) ? mat_c[i] : 0;
            }
        } else if (vecTaskType == TaskType::VEC_NORM) {
            int64_t sum = 0;
            for (uint32_t i = 0; i < num_elems; ++i) {
                sum += mat_c[i];
            }
            const int32_t mean = static_cast<int32_t>(sum / num_elems);
            for (uint32_t i = 0; i < num_elems; ++i) {
                int32_t v = static_cast<int32_t>(mat_c[i]) - mean;
                v = std::clamp<int32_t>(v, std::numeric_limits<int16_t>::min(),
                                        std::numeric_limits<int16_t>::max());
                expectedOutputs[t][i] = static_cast<int16_t>(v);
            }
        } else {
            int64_t sum = 0;
            for (uint32_t i = 0; i < num_elems; ++i) {
                sum += mat_c[i];
            }
            sum = std::clamp<int64_t>(sum, std::numeric_limits<int16_t>::min(),
                                      std::numeric_limits<int16_t>::max());
            expectedOutputs[t][0] = static_cast<int16_t>(sum);
        }

        // 3. Preload input tensors A_t, B_t into off-chip DRAM via Functional access
        std::vector<uint8_t> raw_a(bytes_a);
        std::vector<uint8_t> raw_b(bytes_b);
        std::memcpy(raw_a.data(), mat_a.data(), bytes_a);
        std::memcpy(raw_b.data(), mat_b.data(), bytes_b);
        dma->functionalWriteMem(ddr_a, raw_a);
        dma->functionalWriteMem(ddr_b, raw_b);

        // 4. Map tile to on-chip SharedSRAM logical buffer slot
        const uint32_t slot = t % num_slots;
        const Addr sram_base = sramBaseAddr + slot * slot_stride;
        const Addr sram_a = sram_base + 0 * region_stride;
        const Addr sram_b = sram_base + 1 * region_stride;
        const Addr sram_c = sram_base + 2 * region_stride;
        const Addr sram_y = sram_base + 3 * region_stride;

        // 5. Build 5-task tile subgraph with RAW + WAR/WAW dependencies
        TaskDesc load_a;
        load_a.id = next_id++;
        load_a.tile_id = t;
        load_a.type = TaskType::DMA_LOAD;
        load_a.src_addr = ddr_a;
        load_a.dst_addr = sram_a;
        load_a.num_bytes = bytes_a;
        if (!preloadAll && t >= num_slots) {
            load_a.deps.push_back(matmul_ids[t - num_slots]);
        }

        TaskDesc load_b;
        load_b.id = next_id++;
        load_b.tile_id = t;
        load_b.type = TaskType::DMA_LOAD;
        load_b.src_addr = ddr_b;
        load_b.dst_addr = sram_b;
        load_b.num_bytes = bytes_b;
        if (!preloadAll && t >= num_slots) {
            load_b.deps.push_back(matmul_ids[t - num_slots]);
        }
        all_load_ids.push_back(load_a.id);
        all_load_ids.push_back(load_b.id);

        TaskDesc matmul;
        matmul.id = next_id++;
        matmul.tile_id = t;
        matmul.type = TaskType::MATMUL;
        matmul.m = tileM;
        matmul.n = tileN;
        matmul.k = tileK;
        matmul.src_addr = sram_a;
        matmul.wgt_addr = sram_b;
        matmul.dst_addr = sram_c;
        if (!preloadAll) {
            matmul.deps = { load_a.id, load_b.id };
            if (t >= num_slots) {
                matmul.deps.push_back(vec_ids[t - num_slots]);
            }
        }
        matmul_ids[t] = matmul.id;

        TaskDesc vec_task;
        vec_task.id = next_id++;
        vec_task.tile_id = t;
        vec_task.type = vecTaskType;
        vec_task.length = num_elems;
        vec_task.src_addr = sram_c;
        vec_task.dst_addr = sram_y;
        vec_task.deps = { matmul.id };
        if (!preloadAll && t >= num_slots) {
            vec_task.deps.push_back(store_ids[t - num_slots]);
        }
        vec_ids[t] = vec_task.id;

        TaskDesc store_y;
        store_y.id = next_id++;
        store_y.tile_id = t;
        store_y.type = TaskType::DMA_STORE;
        store_y.src_addr = sram_y;
        store_y.dst_addr = ddr_y;
        store_y.num_bytes = bytes_c;
        store_y.deps = { vec_task.id };
        store_ids[t] = store_y.id;

        if (preloadAll) {
            preload_loads.push_back(load_a);
            preload_loads.push_back(load_b);
            preload_computes.push_back(matmul);
            preload_computes.push_back(vec_task);
            preload_computes.push_back(store_y);
        } else {
            controller->enqueueTask(load_a);
            controller->enqueueTask(load_b);
            controller->enqueueTask(matmul);
            controller->enqueueTask(vec_task);
            controller->enqueueTask(store_y);
        }
    }

    if (preloadAll) {
        for (const auto &ld : preload_loads) {
            controller->enqueueTask(ld);
        }
        for (auto &tk : preload_computes) {
            if (tk.type == TaskType::MATMUL) {
                tk.deps = all_load_ids;
            }
            controller->enqueueTask(tk);
        }
    }

    controller->start();
}

void
WorkloadDriver::onWorkloadComplete()
{
    verifyOutputs();
    exitSimulationLoopClassic("Accelerator workload completed and verified", 0);
}

void
WorkloadDriver::verifyOutputs()
{
    DMA *dma = controller->getDMA();
    const uint32_t elems_per_tile = tileM * tileN;
    const uint32_t bytes_per_tile = elems_per_tile * sizeof(int16_t);
    uint64_t total_elems_checked = 0;

    for (uint32_t t = 0; t < numTiles; ++t) {
        std::vector<uint8_t> raw_y(bytes_per_tile, 0);
        dma->functionalReadMem(outputAddrs[t], raw_y);
        const int16_t *actual =
            reinterpret_cast<const int16_t *>(raw_y.data());

        for (uint32_t i = 0; i < elems_per_tile; ++i) {
            if (actual[i] != expectedOutputs[t][i]) {
                fatal("%s: Numerical verification FAILED on tile %u elem %u: "
                      "expected=%d, actual=%d",
                      name(), t, i, int(expectedOutputs[t][i]),
                      int(actual[i]));
            }
        }
        total_elems_checked += elems_per_tile;
    }

    inform("%s: End-to-end %s(A*B) verification PASSED "
           "(%u tiles, %lu INT16 elements = %lu bytes 100%% bit-exact) "
           "at tick %lu\n",
           name(), taskTypeToStr(vecTaskType), numTiles, total_elems_checked,
           total_elems_checked * sizeof(int16_t), curTick());
}

} // namespace accel
} // namespace gem5
