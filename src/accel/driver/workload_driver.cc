#include "accel/driver/workload_driver.hh"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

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
      programFile(params.program_file),
      dramInitFile(params.dram_init_file),
      dramInitAddr(params.dram_init_addr),
      goldenFile(params.golden_file),
      verifyDramAddr(params.verify_dram_addr),
      verifyBytes(params.verify_bytes),
      startEvent([this] { launchWorkload(); }, name() + ".startEvent")
{
    fatal_if(!controller, "%s: controller must be non-null", name());

    if (programFile.empty()) {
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
            fatal("%s: unsupported vector_op '%s' (expected 'act', 'norm', "
                  "or 'reduct')",
                  name(), params.vector_op);
        }
        DPRINTF(AccelDriver,
                "Initialized WorkloadDriver [built-in GEMM] (tiles=%u, "
                "%ux%ux%u, vec_op=%s, double_buf=%d, preload_all=%d)\n",
                numTiles, tileM, tileN, tileK, taskTypeToStr(vecTaskType),
                int(useDoubleBuffer), int(preloadAll));
    } else {
        DPRINTF(AccelDriver,
                "Initialized WorkloadDriver [external program] "
                "(program=%s, dram_init=%s@0x%lx, golden=%s, "
                "verify=0x%lx[%uB])\n",
                programFile, dramInitFile, dramInitAddr, goldenFile,
                verifyDramAddr, verifyBytes);
    }
}

void
WorkloadDriver::startup()
{
    schedule(startEvent, curTick() + startDelay);
}

void
WorkloadDriver::launchWorkload()
{
    controller->setAllDoneCallback([this] { onWorkloadComplete(); });
    if (programFile.empty()) {
        launchBuiltinGemm();
    } else {
        launchExternalProgram();
    }
}

void
WorkloadDriver::launchExternalProgram()
{
    DMA *dma = controller->getDMA();
    fatal_if(!dma, "%s: controller has null DMA", name());

    // 1. Load initial DRAM binary image via zero-cycle Functional writes
    if (!dramInitFile.empty()) {
        std::ifstream init_ifs(dramInitFile, std::ios::binary | std::ios::ate);
        fatal_if(!init_ifs.is_open(), "%s: failed to open dram_init_file '%s'",
                 name(), dramInitFile);
        const std::streamsize fsize = init_ifs.tellg();
        init_ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> init_buf(static_cast<size_t>(fsize));
        fatal_if(fsize > 0 &&
                     !init_ifs.read(reinterpret_cast<char *>(init_buf.data()),
                                    fsize),
                 "%s: failed to read dram_init_file '%s'", name(),
                 dramInitFile);
        if (!init_buf.empty()) {
            dma->functionalWriteMem(dramInitAddr, init_buf);
        }
        DPRINTF(AccelDriver,
                "Loaded %lu bytes from '%s' to DRAM @ 0x%lx\n",
                init_buf.size(), dramInitFile, dramInitAddr);
    }

    // 2. Parse .ntask macro-instruction program
    std::ifstream prog_ifs(programFile);
    fatal_if(!prog_ifs.is_open(), "%s: failed to open program_file '%s'",
             name(), programFile);

    std::string line;
    uint64_t task_count = 0;
    uint64_t line_no = 0;
    while (std::getline(prog_ifs, line)) {
        line_no++;
        const auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }

        std::istringstream iss(line);
        TaskDesc tk;
        std::string op_str, src_s, wgt_s, dst_s, aux_s, deps_s;
        unsigned acc_u = 0, trans_u = 0, rshift_u = 0, init_u = 0;

        if (!(iss >> tk.id >> tk.tile_id >> op_str >> src_s >> wgt_s >>
              dst_s >> aux_s >> tk.m >> tk.n >> tk.k >> tk.length >>
              tk.num_bytes >> tk.aux_bytes >> acc_u >> trans_u >> rshift_u >>
              init_u >> deps_s)) {
            fatal("%s: malformed .ntask line %lu in '%s': %s", name(), line_no,
                  programFile, line);
        }

        fatal_if(!taskTypeFromStr(op_str, tk.type),
                 "%s: unknown TaskType '%s' on line %lu", name(), op_str,
                 line_no);

        tk.src_addr = std::stoull(src_s, nullptr, 0);
        tk.wgt_addr = std::stoull(wgt_s, nullptr, 0);
        tk.dst_addr = std::stoull(dst_s, nullptr, 0);
        tk.aux_addr = std::stoull(aux_s, nullptr, 0);
        tk.accumulate = (acc_u != 0);
        tk.transpose_b = (trans_u != 0);
        tk.rshift = static_cast<uint8_t>(rshift_u);
        tk.init_state = (init_u != 0);

        if (deps_s != "-") {
            std::istringstream diss(deps_s);
            std::string tok;
            while (std::getline(diss, tok, ',')) {
                if (!tok.empty()) {
                    tk.deps.push_back(std::stoull(tok, nullptr, 10));
                }
            }
        }

        controller->enqueueTask(tk);
        task_count++;
    }

    fatal_if(task_count == 0, "%s: program_file '%s' contains zero tasks",
             name(), programFile);
    DPRINTF(AccelDriver, "Enqueued %lu tasks from '%s'\n", task_count,
            programFile);
    controller->start();
}

void
WorkloadDriver::launchBuiltinGemm()
{
    DMA *dma = controller->getDMA();
    fatal_if(!dma, "%s: controller has null DMA", name());

    const uint32_t elem_bytes = sizeof(int16_t);
    const uint32_t bytes_a = tileM * tileK * elem_bytes;
    const uint32_t bytes_b = tileK * tileN * elem_bytes;
    const uint32_t bytes_c = tileM * tileN * elem_bytes;

    const uint64_t region_stride =
        std::max<uint64_t>(0x1000, ((std::max({bytes_a, bytes_b, bytes_c}) +
                                     0xFFF) /
                                    0x1000) *
                                       0x1000);
    const uint64_t slot_stride = 4 * region_stride;
    const uint32_t num_slots =
        preloadAll ? numTiles
                   : (useDoubleBuffer ? std::min<uint32_t>(numTiles, 4) : 1);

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

        std::vector<int16_t> mat_a(tileM * tileK);
        std::vector<int16_t> mat_b(tileK * tileN);
        for (size_t i = 0; i < mat_a.size(); ++i) {
            mat_a[i] = static_cast<int16_t>(((i * 7 + t * 5 + 3) % 9) - 4);
        }
        for (size_t i = 0; i < mat_b.size(); ++i) {
            mat_b[i] = static_cast<int16_t>(((i * 11 + t * 3 + 1) % 9) - 4);
        }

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

        std::vector<uint8_t> raw_a(bytes_a);
        std::vector<uint8_t> raw_b(bytes_b);
        std::memcpy(raw_a.data(), mat_a.data(), bytes_a);
        std::memcpy(raw_b.data(), mat_b.data(), bytes_b);
        dma->functionalWriteMem(ddr_a, raw_a);
        dma->functionalWriteMem(ddr_b, raw_b);

        const uint32_t slot = t % num_slots;
        const Addr sram_base = sramBaseAddr + slot * slot_stride;
        const Addr sram_a = sram_base + 0 * region_stride;
        const Addr sram_b = sram_base + 1 * region_stride;
        const Addr sram_c = sram_base + 2 * region_stride;
        const Addr sram_y = sram_base + 3 * region_stride;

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
    if (programFile.empty()) {
        verifyOutputs();
    } else {
        verifyExternalOutput();
    }
    exitSimulationLoopClassic("Accelerator workload completed and verified", 0);
}

void
WorkloadDriver::verifyExternalOutput()
{
    if (goldenFile.empty() || verifyBytes == 0) {
        inform("%s: External program completed at tick %lu (no golden file "
               "configured)\n",
               name(), curTick());
        return;
    }

    DMA *dma = controller->getDMA();
    std::ifstream ifs(goldenFile, std::ios::binary | std::ios::ate);
    fatal_if(!ifs.is_open(), "%s: failed to open golden_file '%s'", name(),
             goldenFile);
    const std::streamsize fsize = ifs.tellg();
    fatal_if(static_cast<uint64_t>(fsize) != verifyBytes,
             "%s: golden_file size (%lu) != verify_bytes (%u)", name(),
             static_cast<uint64_t>(fsize), verifyBytes);
    ifs.seekg(0, std::ios::beg);

    std::vector<uint8_t> golden_raw(verifyBytes, 0);
    fatal_if(!ifs.read(reinterpret_cast<char *>(golden_raw.data()), fsize),
             "%s: failed to read golden_file '%s'", name(), goldenFile);

    std::vector<uint8_t> actual_raw(verifyBytes, 0);
    dma->functionalReadMem(verifyDramAddr, actual_raw);

    const uint32_t num_elems = verifyBytes / sizeof(int16_t);
    const int16_t *expected =
        reinterpret_cast<const int16_t *>(golden_raw.data());
    const int16_t *actual =
        reinterpret_cast<const int16_t *>(actual_raw.data());

    for (uint32_t i = 0; i < num_elems; ++i) {
        if (actual[i] != expected[i]) {
            fatal("%s: External program verification FAILED at elem %u: "
                  "expected=%d, actual=%d",
                  name(), i, int(expected[i]), int(actual[i]));
        }
    }

    inform("%s: End-to-end external program verification PASSED "
           "(%u INT16 elements = %u bytes 100%% bit-exact) at tick %lu\n",
           name(), num_elems, verifyBytes, curTick());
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
