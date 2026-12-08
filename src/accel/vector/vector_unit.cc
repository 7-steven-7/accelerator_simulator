#include "accel/vector/vector_unit.hh"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/AccelVec.hh"
#include "mem/request.hh"
#include "sim/system.hh"

namespace gem5
{
namespace accel
{

namespace
{

// Pure-integer ROM LUT for exp(-d / 256.0) in Q0.12 [0..4096], step d = 8.
constexpr int16_t EXP_Q8_TO_Q12_LUT[257] = {
    4096, 3970, 3848, 3729, 3615, 3503, 3396, 3291, 3190, 3092, 2997, 2904,
    2815, 2729, 2645, 2563, 2484, 2408, 2334, 2262, 2192, 2125, 2060, 1996,
    1935, 1875, 1818, 1762, 1707, 1655, 1604, 1555, 1507, 1460, 1416, 1372,
    1330, 1289, 1249, 1211, 1174, 1137, 1102, 1069, 1036, 1004,  973,  943,
     914,  886,  859,  832,  807,  782,  758,  734,  712,  690,  669,  648,
     628,  609,  590,  572,  554,  537,  521,  505,  489,  474,  460,  445,
     432,  418,  406,  393,  381,  369,  358,  347,  336,  326,  316,  306,
     297,  288,  279,  270,  262,  254,  246,  238,  231,  224,  217,  210,
     204,  198,  192,  186,  180,  174,  169,  164,  159,  154,  149,  145,
     140,  136,  132,  128,  124,  120,  116,  113,  109,  106,  103,   99,
      96,   93,   90,   88,   85,   82,   80,   77,   75,   73,   70,   68,
      66,   64,   62,   60,   58,   57,   55,   53,   52,   50,   48,   47,
      46,   44,   43,   41,   40,   39,   38,   37,   35,   34,   33,   32,
      31,   30,   29,   28,   28,   27,   26,   25,   24,   24,   23,   22,
      21,   21,   20,   20,   19,   18,   18,   17,   17,   16,   16,   15,
      15,   14,   14,   13,   13,   13,   12,   12,   12,   11,   11,   10,
      10,   10,   10,    9,    9,    9,    8,    8,    8,    8,    7,    7,
       7,    7,    7,    6,    6,    6,    6,    6,    5,    5,    5,    5,
       5,    5,    5,    4,    4,    4,    4,    4,    4,    4,    4,    3,
       3,    3,    3,    3,    3,    3,    3,    3,    3,    2,    2,    2,
       2,    2,    2,    2,    2,    2,    2,    2,    2,    2,    2,    2,
       2,    2,    1,    1,    1,
};

// Pure integer LUT + 3-bit linear interpolation:
// Input: dx_q8 <= 0 in Q7.8 (256 == 1.0); Output: Q0.12 in [0..4096].
inline int16_t
fixedExpQ8ToQ12(int32_t dx_q8)
{
    if (dx_q8 >= 0) {
        return 4096;
    }
    const int32_t neg = -dx_q8;
    if (neg >= 2048) {
        return 0;
    }
    const int32_t idx = neg >> 3;
    const int32_t frac = neg & 7;
    const int32_t y0 = EXP_Q8_TO_Q12_LUT[idx];
    const int32_t y1 = EXP_Q8_TO_Q12_LUT[idx + 1];
    return static_cast<int16_t>(y0 - (((y0 - y1) * frac) >> 3));
}

inline int16_t
clampInt16(int64_t v)
{
    return static_cast<int16_t>(std::clamp<int64_t>(
        v, std::numeric_limits<int16_t>::min(),
        std::numeric_limits<int16_t>::max()));
}

} // anonymous namespace

bool
VectorUnit::VecPort::recvTimingResp(PacketPtr pkt)
{
    return owner.handleTimingResp(pkt);
}

void
VectorUnit::VecPort::recvReqRetry()
{
    owner.handleReqRetry();
}

VectorUnit::VectorStats::VectorStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(actTasks, statistics::units::Count::get(),
               "Number of Act / Scale tasks completed"),
      ADD_STAT(normTasks, statistics::units::Count::get(),
               "Number of Norm / Div tasks completed"),
      ADD_STAT(reductTasks, statistics::units::Count::get(),
               "Number of Reduct tasks completed"),
      ADD_STAT(softmaxTasks, statistics::units::Count::get(),
               "Number of Softmax / Online-Softmax tasks completed"),
      ADD_STAT(computeCycles, statistics::units::Cycle::get(),
               "Cycles spent in vector compute pipeline"),
      ADD_STAT(busyCycles, statistics::units::Cycle::get(),
               "Total busy cycles including SRAM read, compute, and write"),
      ADD_STAT(sramReadBytes, statistics::units::Byte::get(),
               "Total bytes read from SharedSRAM by VectorUnit"),
      ADD_STAT(sramWriteBytes, statistics::units::Byte::get(),
               "Total bytes written to SharedSRAM by VectorUnit"),
      ADD_STAT(sramRetries, statistics::units::Count::get(),
               "Number of SRAM port Retry backpressure events")
{
}

VectorUnit::VectorUnit(const VectorUnitParams &params)
    : ClockedObject(params),
      sramPort(params.name + ".sram_port", *this),
      requestorId(params.system->getRequestorId(this)),
      vecLanes(params.vec_lanes),
      actLatency(params.act_latency),
      normLatency(params.norm_latency),
      reductLatency(params.reduct_latency),
      burstSize(params.burst_size),
      maxInflight(params.max_inflight),
      elemBytes(params.elem_bytes),
      functionalCompute(params.functional_compute),
      busy(false),
      phase(Phase::IDLE),
      taskStartTick(0),
      phaseBaseAddr(0),
      phaseTotalBytes(0),
      bytesIssued(0),
      burstsIssued(0),
      burstsCompleted(0),
      inflightBursts(0),
      portBlocked(false),
      retryPkt(nullptr),
      memIssueEvent([this] { tryIssueMem(); }, name() + ".memIssue"),
      computeDoneEvent([this] { onComputeDone(); }, name() + ".computeDone"),
      stats(this)
{
    fatal_if(!params.system, "%s: system must be non-null", name());
    fatal_if(vecLanes == 0, "%s: vec_lanes must be positive", name());
    fatal_if(burstSize == 0 || maxInflight == 0,
             "%s: burst_size and max_inflight must be > 0", name());

    DPRINTF(AccelVec,
            "Initialized VectorUnit (lanes=%u, requestorId=%u, burst=%uB, "
            "inflight=%u)\n",
            vecLanes, requestorId, burstSize, maxInflight);
}

Port &
VectorUnit::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "sram_port") {
        return sramPort;
    }
    return ClockedObject::getPort(if_name, idx);
}

bool
VectorUnit::needsReadAux(const TaskDesc &task) const
{
    if (task.aux_bytes == 0) {
        return false;
    }
    if (task.type == TaskType::VEC_ROW_SCALE ||
        task.type == TaskType::VEC_ROW_DIV) {
        return true;
    }
    if (task.type == TaskType::VEC_ONLINE_SOFTMAX && !task.init_state) {
        return true;
    }
    return false;
}

bool
VectorUnit::needsWriteAux(const TaskDesc &task) const
{
    return (task.type == TaskType::VEC_ONLINE_SOFTMAX && task.aux_bytes > 0);
}

Cycles
VectorUnit::estimateComputeCycles(const TaskDesc &task) const
{
    const uint64_t vec_iters =
        std::max<uint64_t>(1, (task.length + vecLanes - 1) / vecLanes);

    switch (task.type) {
      case TaskType::VEC_ACT:
      case TaskType::VEC_ROW_SCALE:
        return Cycles(uint64_t(actLatency) + vec_iters);
      case TaskType::VEC_NORM:
      case TaskType::VEC_ROW_DIV:
        return Cycles(uint64_t(normLatency) + 2 * vec_iters);
      case TaskType::VEC_REDUCT:
        return Cycles(uint64_t(reductLatency) + vec_iters);
      case TaskType::VEC_SOFTMAX:
      case TaskType::VEC_ONLINE_SOFTMAX:
        return Cycles(uint64_t(normLatency) + 3 * vec_iters);
      default:
        panic("%s: unsupported task type %s", name(),
              taskTypeToStr(task.type));
    }
}

bool
VectorUnit::startTask(const TaskDesc &task, DoneCallback cb)
{
    if (busy) {
        return false;
    }

    fatal_if(task.length == 0, "%s: task #%lu has zero length", name(),
             task.id);

    busy = true;
    currentTask = task;
    doneCallback = std::move(cb);
    taskStartTick = curTick();

    const uint32_t total_bytes = task.length * elemBytes;
    DPRINTF(AccelVec,
            "VectorUnit start task #%lu (tile=%u, %s, len=%u, %ux%u, "
            "src=0x%lx, dst=0x%lx, aux=0x%lx[%uB], init=%d)\n",
            task.id, task.tile_id, taskTypeToStr(task.type), task.length,
            task.m, task.n, task.src_addr, task.dst_addr, task.aux_addr,
            task.aux_bytes, int(task.init_state));

    inBuf.assign(total_bytes, 0);
    outBuf.assign(total_bytes, 0);
    auxBuf.assign(task.aux_bytes, 0);

    beginMemoryPhase(Phase::READ_IN, task.src_addr, total_bytes);
    return true;
}

void
VectorUnit::beginMemoryPhase(Phase next_phase, Addr base_addr,
                             uint32_t num_bytes)
{
    phase = next_phase;
    phaseBaseAddr = base_addr;
    phaseTotalBytes = num_bytes;
    bytesIssued = 0;
    burstsIssued = 0;
    burstsCompleted = 0;
    inflightBursts = 0;
    portBlocked = false;
    retryPkt = nullptr;

    scheduleMemIssue();
}

void
VectorUnit::scheduleMemIssue()
{
    if (busy && !portBlocked && !memIssueEvent.scheduled()) {
        schedule(memIssueEvent, clockEdge(Cycles(1)));
    }
}

void
VectorUnit::tryIssueMem()
{
    if (!busy || portBlocked) {
        return;
    }
    if (phase != Phase::READ_IN && phase != Phase::READ_AUX &&
        phase != Phase::WRITE_OUT && phase != Phase::WRITE_AUX) {
        return;
    }
    if (bytesIssued >= phaseTotalBytes || inflightBursts >= maxInflight) {
        return;
    }

    const uint32_t remaining = phaseTotalBytes - bytesIssued;
    const uint32_t chunk = std::min<uint32_t>(burstSize, remaining);
    const Addr addr = phaseBaseAddr + bytesIssued;

    auto req = std::make_shared<Request>(addr, chunk, 0, requestorId);
    PacketPtr pkt = nullptr;
    if (phase == Phase::WRITE_OUT) {
        pkt = Packet::createWrite(req);
        pkt->allocate();
        pkt->setData(outBuf.data() + bytesIssued);
    } else if (phase == Phase::WRITE_AUX) {
        pkt = Packet::createWrite(req);
        pkt->allocate();
        pkt->setData(auxBuf.data() + bytesIssued);
    } else {
        pkt = Packet::createRead(req);
        pkt->allocate();
    }

    bytesIssued += chunk;
    burstsIssued++;
    inflightBursts++;

    if (sramPort.sendTimingReq(pkt)) {
        if (bytesIssued < phaseTotalBytes && inflightBursts < maxInflight) {
            scheduleMemIssue();
        }
    } else {
        retryPkt = pkt;
        portBlocked = true;
        stats.sramRetries++;
    }
}

void
VectorUnit::performFunctionalOp()
{
    if (!functionalCompute || elemBytes != sizeof(int16_t)) {
        return;
    }

    const uint32_t len = currentTask.length;
    const int16_t *in = reinterpret_cast<const int16_t *>(inBuf.data());
    int16_t *out = reinterpret_cast<int16_t *>(outBuf.data());

    switch (currentTask.type) {
      case TaskType::VEC_ACT:
        for (uint32_t i = 0; i < len; ++i) {
            out[i] = (in[i] > 0) ? in[i] : 0;
        }
        break;

      case TaskType::VEC_NORM: {
        int64_t sum = 0;
        for (uint32_t i = 0; i < len; ++i) {
            sum += in[i];
        }
        const int32_t mean =
            (len > 0) ? static_cast<int32_t>(sum / len) : 0;
        for (uint32_t i = 0; i < len; ++i) {
            out[i] = clampInt16(static_cast<int64_t>(in[i]) - mean);
        }
        break;
      }

      case TaskType::VEC_REDUCT: {
        int64_t sum = 0;
        for (uint32_t i = 0; i < len; ++i) {
            sum += in[i];
            out[i] = 0;
        }
        if (len > 0) {
            out[0] = clampInt16(sum);
        }
        break;
      }

      case TaskType::VEC_SOFTMAX: {
        const uint32_t rows = currentTask.m;
        const uint32_t cols = currentTask.n;
        fatal_if(rows * cols != len,
                 "%s: VEC_SOFTMAX m*n (%u*%u) != length (%u)",
                 name(), rows, cols, len);
        std::vector<int16_t> p_raw(cols, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            int32_t row_max = std::numeric_limits<int16_t>::min();
            for (uint32_t c = 0; c < cols; ++c) {
                row_max = std::max<int32_t>(row_max, in[r * cols + c]);
            }
            int64_t row_sum = 0;
            for (uint32_t c = 0; c < cols; ++c) {
                p_raw[c] = fixedExpQ8ToQ12(
                    static_cast<int32_t>(in[r * cols + c]) - row_max);
                row_sum += p_raw[c];
            }
            if (row_sum <= 0) {
                row_sum = 1;
            }
            for (uint32_t c = 0; c < cols; ++c) {
                out[r * cols + c] = clampInt16(
                    (static_cast<int64_t>(p_raw[c]) * 4096) / row_sum);
            }
        }
        break;
      }

      case TaskType::VEC_ONLINE_SOFTMAX: {
        const uint32_t rows = currentTask.m;
        const uint32_t cols = currentTask.n;
        fatal_if(rows * cols != len,
                 "%s: VEC_ONLINE_SOFTMAX m*n (%u*%u) != length (%u)",
                 name(), rows, cols, len);
        fatal_if(auxBuf.size() < rows * sizeof(SoftmaxRowState),
                 "%s: VEC_ONLINE_SOFTMAX aux_bytes=%lu < %lu",
                 name(), auxBuf.size(), rows * sizeof(SoftmaxRowState));
        auto *st = reinterpret_cast<SoftmaxRowState *>(auxBuf.data());
        for (uint32_t r = 0; r < rows; ++r) {
            int32_t m_tile = std::numeric_limits<int16_t>::min();
            for (uint32_t c = 0; c < cols; ++c) {
                m_tile = std::max<int32_t>(m_tile, in[r * cols + c]);
            }
            const int32_t m_old =
                currentTask.init_state ? std::numeric_limits<int16_t>::min()
                                       : static_cast<int32_t>(st[r].m);
            const int32_t l_old = currentTask.init_state ? 0 : st[r].l;
            const int32_t m_new =
                currentTask.init_state ? m_tile : std::max(m_old, m_tile);
            const int16_t alpha =
                currentTask.init_state ? 0 : fixedExpQ8ToQ12(m_old - m_new);

            int32_t l_tile = 0;
            for (uint32_t c = 0; c < cols; ++c) {
                const int16_t p = fixedExpQ8ToQ12(
                    static_cast<int32_t>(in[r * cols + c]) - m_new);
                out[r * cols + c] = p;
                l_tile += p;
            }
            const int32_t l_new =
                static_cast<int32_t>((static_cast<int64_t>(l_old) * alpha) >> 12) +
                l_tile;

            st[r].m = static_cast<int16_t>(m_new);
            st[r].alpha = alpha;
            st[r].l = l_new;
        }
        break;
      }

      case TaskType::VEC_ROW_SCALE: {
        const uint32_t rows = currentTask.m;
        const uint32_t cols = currentTask.n;
        fatal_if(rows * cols != len,
                 "%s: VEC_ROW_SCALE m*n (%u*%u) != length (%u)",
                 name(), rows, cols, len);
        fatal_if(auxBuf.size() < rows * sizeof(SoftmaxRowState),
                 "%s: VEC_ROW_SCALE aux_bytes=%lu < %lu",
                 name(), auxBuf.size(), rows * sizeof(SoftmaxRowState));
        const auto *st =
            reinterpret_cast<const SoftmaxRowState *>(auxBuf.data());
        for (uint32_t r = 0; r < rows; ++r) {
            const int32_t alpha = static_cast<int32_t>(st[r].alpha);
            for (uint32_t c = 0; c < cols; ++c) {
                const int32_t v =
                    (static_cast<int32_t>(in[r * cols + c]) * alpha) >> 12;
                out[r * cols + c] = clampInt16(v);
            }
        }
        break;
      }

      case TaskType::VEC_ROW_DIV: {
        const uint32_t rows = currentTask.m;
        const uint32_t cols = currentTask.n;
        fatal_if(rows * cols != len,
                 "%s: VEC_ROW_DIV m*n (%u*%u) != length (%u)",
                 name(), rows, cols, len);
        fatal_if(auxBuf.size() < rows * sizeof(SoftmaxRowState),
                 "%s: VEC_ROW_DIV aux_bytes=%lu < %lu",
                 name(), auxBuf.size(), rows * sizeof(SoftmaxRowState));
        const auto *st =
            reinterpret_cast<const SoftmaxRowState *>(auxBuf.data());
        for (uint32_t r = 0; r < rows; ++r) {
            const int64_t denom = std::max<int64_t>(1, st[r].l);
            for (uint32_t c = 0; c < cols; ++c) {
                const int64_t v =
                    (static_cast<int64_t>(in[r * cols + c]) * 4096) / denom;
                out[r * cols + c] = clampInt16(v);
            }
        }
        break;
      }

      default:
        break;
    }
}

void
VectorUnit::startComputePhase()
{
    phase = Phase::COMPUTE;
    performFunctionalOp();

    const Cycles lat = estimateComputeCycles(currentTask);
    stats.computeCycles += lat;

    DPRINTF(AccelVec,
            "VectorUnit task #%lu (tile=%u, %s) entering COMPUTE phase "
            "(%lu cycles, done @ tick %lu)\n",
            currentTask.id, currentTask.tile_id,
            taskTypeToStr(currentTask.type), uint64_t(lat), clockEdge(lat));

    schedule(computeDoneEvent, clockEdge(lat));
}

void
VectorUnit::onComputeDone()
{
    const uint32_t total_bytes = currentTask.length * elemBytes;
    DPRINTF(AccelVec,
            "VectorUnit task #%lu (tile=%u) COMPUTE done -> WRITE_OUT 0x%lx "
            "(%uB)\n",
            currentTask.id, currentTask.tile_id, currentTask.dst_addr,
            total_bytes);
    beginMemoryPhase(Phase::WRITE_OUT, currentTask.dst_addr, total_bytes);
}

bool
VectorUnit::handleTimingResp(PacketPtr pkt)
{
    const Addr addr = pkt->getAddr();
    const unsigned size = pkt->getSize();
    const uint64_t offset = addr - phaseBaseAddr;

    if (phase == Phase::READ_IN) {
        std::memcpy(inBuf.data() + offset, pkt->getConstPtr<uint8_t>(), size);
        stats.sramReadBytes += size;
    } else if (phase == Phase::READ_AUX) {
        std::memcpy(auxBuf.data() + offset, pkt->getConstPtr<uint8_t>(), size);
        stats.sramReadBytes += size;
    } else if (phase == Phase::WRITE_OUT || phase == Phase::WRITE_AUX) {
        stats.sramWriteBytes += size;
    } else {
        panic("%s: unexpected response in phase %d", name(), int(phase));
    }

    delete pkt;
    burstsCompleted++;
    inflightBursts--;

    if (bytesIssued == phaseTotalBytes && burstsCompleted == burstsIssued) {
        if (phase == Phase::READ_IN) {
            if (needsReadAux(currentTask)) {
                beginMemoryPhase(Phase::READ_AUX, currentTask.aux_addr,
                                 currentTask.aux_bytes);
            } else {
                startComputePhase();
            }
        } else if (phase == Phase::READ_AUX) {
            startComputePhase();
        } else if (phase == Phase::WRITE_OUT) {
            if (needsWriteAux(currentTask)) {
                beginMemoryPhase(Phase::WRITE_AUX, currentTask.aux_addr,
                                 currentTask.aux_bytes);
            } else {
                finishTask();
            }
        } else if (phase == Phase::WRITE_AUX) {
            finishTask();
        }
    } else if (bytesIssued < phaseTotalBytes && !portBlocked) {
        scheduleMemIssue();
    }
    return true;
}

void
VectorUnit::handleReqRetry()
{
    fatal_if(!portBlocked || retryPkt == nullptr,
             "%s: unexpected SRAM retry without pending packet", name());

    PacketPtr pkt = retryPkt;
    if (sramPort.sendTimingReq(pkt)) {
        retryPkt = nullptr;
        portBlocked = false;
        if (bytesIssued < phaseTotalBytes && inflightBursts < maxInflight) {
            scheduleMemIssue();
        }
    } else {
        stats.sramRetries++;
    }
}

void
VectorUnit::finishTask()
{
    const Tick elapsed = curTick() - taskStartTick;
    const Cycles elapsed_cycles =
        Cycles((elapsed + clockPeriod() - 1) / clockPeriod());

    switch (currentTask.type) {
      case TaskType::VEC_ACT:
      case TaskType::VEC_ROW_SCALE:
        stats.actTasks++;
        break;
      case TaskType::VEC_NORM:
      case TaskType::VEC_ROW_DIV:
        stats.normTasks++;
        break;
      case TaskType::VEC_REDUCT:
        stats.reductTasks++;
        break;
      case TaskType::VEC_SOFTMAX:
      case TaskType::VEC_ONLINE_SOFTMAX:
        stats.softmaxTasks++;
        break;
      default:
        break;
    }
    stats.busyCycles += elapsed_cycles;

    const uint64_t finished_id = currentTask.id;
    const uint32_t finished_tile = currentTask.tile_id;
    auto cb = std::move(doneCallback);
    doneCallback = nullptr;
    busy = false;
    phase = Phase::IDLE;

    DPRINTF(AccelVec,
            "VectorUnit completed task #%lu (tile=%u) at cycle %lu "
            "(total %lu cycles)\n",
            finished_id, finished_tile, uint64_t(curCycle()),
            uint64_t(elapsed_cycles));

    if (cb) {
        cb(finished_id);
    }
}

} // namespace accel
} // namespace gem5
