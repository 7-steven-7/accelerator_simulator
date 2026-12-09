# 纯数字 AI 加速器周期精确模拟器（基于 gem5 v26.0）

<p align="center">
  <strong>Cycle-Accurate Pure-Digital AI Accelerator Simulator Template Built on gem5 (NULL ISA)</strong>
</p>

<p align="center">
  <img alt="gem5" src="https://img.shields.io/badge/gem5-v26.0%20(NULL%20ISA)-1E293B?style=flat-square">
  <img alt="C++" src="https://img.shields.io/badge/C%2B%2B-17%20Event--Driven-334155?style=flat-square">
  <img alt="Verification" src="https://img.shields.io/badge/Verification-100%25%20Bit--Exact%20INT16-475569?style=flat-square">
  <img alt="Architecture" src="https://img.shields.io/badge/Arch-Multi--MXU%20%2B%2016--Bank%20SRAM%20%2B%20DDR4-64748B?style=flat-square">
</p>

本仓库是一个**轻量、高可扩展、周期精确（Cycle-Accurate）**的纯数字 AI 加速器开源仿真模板，基于 **gem5 v26.0 `NULL` ISA** 以独立 `EXTRAS` 插件形式构建，无需修改 gem5 主干源码，也不依赖操作系统镜像或交叉编译器。

模拟器采用**控制面与数据面解耦**的硬件微架构设计，完整实现了片外主存（`MemCtrl + DDR4/DDR5`）、双端异步 `DMA`、片上总线（`NoncoherentXBar`）、多体片上缓存（由多个独立单 Bank `SRAM` 组成）、多脉动矩阵阵列（`MXU[0..N-1]`）、SIMD 向量单元（`VectorUnit`）与动态依赖调度器（`Controller` Scoreboard）的全链路时序建模，并在所有 Timing 事务中同步搬运与计算真实 **INT16** 数据载荷，支持仿真结束时的端到端逐元素黄金参考校验。

---

## 目录

- [核心特性](#核心特性)
- [目录结构](#目录结构)
- [系统总体架构与地址空间](#系统总体架构与地址空间)
- [核心组件模拟原理](#核心组件模拟原理)
  - [1. Controller：Scoreboard 动态依赖调度与多槽位隔离](#1-controllerscoreboard-动态依赖调度与多槽位隔离)
  - [2. DMA 与片外主存：异步突发流水、双端背压与 DRAM 建模](#2-dma-与片外主存异步突发流水双端背压与-dram-建模)
  - [3. 单 Bank SRAM 与 NoncoherentXBar：真多体并发拓扑、Bank 冲突与有序响应](#3-单-bank-sram-与-noncoherentxbar真多体并发拓扑bank-冲突与有序响应)
  - [4. MXU 脉动阵列、VectorUnit 向量单元与 WorkloadDriver](#4-mxu-脉动阵列vectorunit-向量单元与-workloaddriver)
- [算子映射框架（Conv2D / FlashAttention / Naive Attention）](#算子映射框架conv2d-flashattention--naive-attention)
- [快速开始](#快速开始)
- [如何编译](#如何编译)
- [如何运行](#如何运行)
- [如何自定义架构与配置参数](#如何自定义架构与配置参数)

---

## 核心特性

| 维度 | 设计说明 |
| :--- | :--- |
| **零侵入 gem5 `EXTRAS` 架构** | 通过 `scons EXTRAS=.../src/accel` 编译至 `build/NULL/gem5.opt`，完全解耦于 gem5 上游源码树，增量编译仅需数秒。 |
| **真实 Timing + Functional 双重闭环** | 所有访存严格遵循 gem5 `sendTimingReq / recvReqRetry / sendTimingResp` 异步流控契约；仿真结束时通过零周期 Functional 通道比对 CPU 黄金结果，确保 100% 比特精确。 |
| **动态 Scoreboard 乱序调度** | 自动追踪每个任务的读/写物理地址区间，实时检测 `RAW / WAR / WAW` 冒险，越过阻塞队头（HOL Bypass），自动实现多 `MXU`、`VectorUnit` 与 `DMA` 的并行重叠。 |
| **单 Bank `SRAM` + 真多体并发拓扑** | `SRAM` 为**单 Bank** 硬件模型（继承 `memory::AbstractMemory`，支持 `1RW` / `1R1W` 端口、Bank 冲突排队与有序 `RespQueue`）；系统拓扑层通过实例化 `N` 个单 Bank `SRAM` 并以 gem5 原生 `interleaved` / `xor` / `block` `AddrRange` 分别挂载到 `NoncoherentXBar` 的 `N` 个独立端口，实现真正的多主控多 Bank 并发入口带宽与逐 Bank 统计。 |
| **即插即用片外 DRAM 模型** | 直接复用 gem5 工业级 `MemCtrl`（FR-FCFS + Row Buffer + Posted Write Queue），通过 `--dram-class` 即可切换 `DDR4_2400_16x4`、`DDR5_6400_4x8`、`LPDDR5`、`HBM` 等内存颗粒。 |
| **丰富可观测性** | 全面接入 gem5 `statistics::Scalar / Formula` 与分模块 `DebugFlag`（`AccelCtrl`、`AccelDMA`、`AccelSRAM`、`AccelMXU`、`AccelVec`、`AccelDriver`），一键导出周期级日志与统计报告。 |

---

## 目录结构

```text
.
├── configs/
│   └── run_accel.py                # 全系统拓扑组装与 CLI 参数入口
├── docs/
│   └── images/                     # 架构与组件建模原理图
├── scripts/
│   ├── build.sh                    # 一键编译脚本（支持环境变量覆盖）
│   └── run.sh                      # 一键运行脚本（自动配置输出目录与 DebugFlag）
├── workloads/
│   ├── npu_ir.py                   # .ntask 宏指令 IR、自动 RAW/WAR/WAW 依赖构建与定点 LUT
│   ├── conv2d_mapper.py            # Conv2D (im2col -> K 维累加 GEMM + ReLU) 映射编译器
│   └── attention_mapper.py         # FlashAttention 与 Naive Attention 映射编译器
└── src/accel/
    ├── SConscript                  # gem5 EXTRAS 构建规则与 DebugFlag 注册
    ├── Accelerator.py              # 所有 SimObject 的 Python 参数与端口声明
    ├── common/
    │   └── task.hh                 # 统一 TaskDesc 任务描述符与算子枚举
    ├── controller/
    │   └── controller.hh/.cc       # Scoreboard 依赖调度器（serial / scoreboard）
    ├── dma/
    │   └── dma.hh/.cc              # 双端异步突发 DMA 引擎（滑动窗口 + 独立 Retry）
    ├── driver/
    │   └── workload_driver.hh/.cc  # 多 Tile 任务生成、DDR4 初始化与 INT16 校验
    ├── mxu/
    │   └── mxu.hh/.cc              # 脉动矩阵阵列（4 阶段 FSM + INT16 饱和乘加）
    ├── sram/
    │   └── sram.hh/.cc             # 单 Bank 片上 SRAM 模型（1RW/1R1W、冲突排队与有序响应）
    └── vector/
        └── vector_unit.hh/.cc      # SIMD 向量单元（ACT / NORM / REDUCT）
```

---

## 系统总体架构与地址空间

### 全系统微架构与端口拓扑

模拟器采用**控制面与数据面分离**的硬件组织方式：

- **控制面**：`WorkloadDriver` 将多 Tile 计算图拆解为标准化的 `TaskDesc` 提交至 `Controller`；`Controller` 向空闲硬件单元派发任务，各单元完成后经 `onTaskDone(task_id)` 回调通知调度器释放硬件资源并唤醒依赖任务。
- **数据面**：所有片上计算单元（`MXU[0..N-1]`、`VectorUnit`）与 `DMA.sram_port` 均作为 `RequestPort` 接入 64 B 位宽的 `NoncoherentXBar`，并行访问由 `num_banks` 个独立单 Bank `SRAM` 组成的片上存储阵列（每个 Bank 独占一条 `NoncoherentXBar` `mem_side_ports` 与独立请求仲裁层）；`DMA.dram_port` 独立直连片外 `MemCtrl + DRAM`，避免片外主存时延直接阻塞片上总线。

<p align="center">
  <img src="docs/images/01_system_topology.png" alt="全系统微架构与端口拓扑" width="96%">
</p>

### 双物理地址空间与逻辑槽位布局

片外主存（`0x0000_0000`）与片上 `SRAM` 阵列（`0x8000_0000`）占据互不重叠的独立物理地址区间。片上 `SRAM` 在逻辑上被划分为 `num_slots` 个独立槽位（Slot），每个 Tile 通过 `slot = tile_id % num_slots` 映射到专属槽位，内部顺序排布输入矩阵 `A_sram`、权重矩阵 `B_sram`、矩阵乘中间结果 `C_sram` 与向量后处理输出 `Y_sram`。

<p align="center">
  <img src="docs/images/02_address_map.png" alt="双物理地址空间与逻辑槽位布局" width="94%">
</p>

---

## 核心组件模拟原理

### 1. Controller：Scoreboard 动态依赖调度与多槽位隔离

源码位置：[src/accel/controller/controller.hh](src/accel/controller/controller.hh)、[src/accel/controller/controller.cc](src/accel/controller/controller.cc)

#### 1.1 任务依赖图与区间级冒险检测

每个 Tile 包含 5 个基本任务节点：`DMA_LOAD A`、`DMA_LOAD B`、`MXU_GEMM`、`VEC_OP` 与 `DMA_STORE Y`。`Controller` 不依赖硬编码的同步屏障，而是直接解析每个 `TaskDesc` 的源读区间与目的写区间，通过半开区间交集 `overlaps([a1, a2), [b1, b2))` 统一判定 `RAW`、`WAR` 与 `WAW` 三类数据冒险：

<p align="center">
  <img src="docs/images/03_scoreboard_dag_hazard.png" alt="单 Tile 任务依赖图与地址区间冒险检测" width="94%">
</p>

#### 1.2 动态队列扫描与队头阻塞越过（HOL Bypass）

`Controller` 支持 `serial`（单任务串行）与 `scoreboard`（动态乱序并行）两种调度模式。在 `scoreboard` 模式下，当 `taskQueue` 队头任务因未解除的冒险或单元忙碌而阻塞时，调度器继续向后扫描队列：只要候选任务与所有在途任务（`activeTasks`）及更早排队任务（`olderQueued`）均无地址区间冒险且目标执行单元空闲，立即越过阻塞队头并发发射（记为一次 `scoreboardSkips`）。配合多槽位地址隔离，计算与访存自然重叠执行。

<p align="center">
  <img src="docs/images/04_scoreboard_hol_bypass.png" alt="Scoreboard 队列扫描与队头阻塞越过机制" width="95%">
</p>

---

### 2. DMA 与片外主存：异步突发流水、双端背压与 DRAM 建模

源码位置：[src/accel/dma/dma.hh](src/accel/dma/dma.hh)、[src/accel/dma/dma.cc](src/accel/dma/dma.cc)

#### 2.1 异步突发拆分与滑动窗口流水

`DMA` 负责在片外 DRAM 与片上 `SRAM` 之间执行双向大块数据搬运（`DMA_LOAD` 与 `DMA_STORE`）。其内部采用五级异步流水：
1. **突发拆分**：按 `burst_size`（默认 64 B）将任意字节长度的大块传输拆分为连续 Timing Packet，并自动裁切非对齐尾块；
2. **滑动窗口并发**：在 `inflight < max_inflight` 约束下持续并发发射多笔在途读请求，每收到一笔目的端 `WriteResp` 即释放一个窗口槽位并补发后续突发；
3. **异步读转写 FIFO**：`recvTimingResp(ReadResp)` 将读回的 64 B 有效载荷封装为 `WriteReq` 压入 `pendingWrites` 队列后立即返回 `true`，绝不在读回调中阻塞等待写端。

<p align="center">
  <img src="docs/images/05_dma_pipeline.png" alt="DMA 内部异步突发拆分与滑动窗口流水" width="96%">
</p>

#### 2.2 双端独立 Retry 背压与 MemCtrl 读写语义

在 gem5 Timing 协议下，下游队列满时 `sendTimingReq()` 返回 `false`。`DMA` 为源端和目的端分别维护独立的背压锁存指针 `retryReadPkt` 与 `retryWritePkt`，读背压仅暂停源端发读、写背压仅暂停目的端发写，待下游通过 `recvReqRetry()` 回调唤醒后精准重发，保证零丢包且无交叉死锁。

片外主存直接复用 gem5 `MemCtrl`：读路径（`DMA_LOAD`）必须同步穿透 DRAM 行激活（`tRCD`）与列选通（`tCL`）返回数据；写路径（`DMA_STORE`）遵循真实硬件的 **Posted Write** 语义，数据包进入控制器 Write Queue 即可立即应答 `WriteResp`，由控制器后台按水位线批量刷入 DRAM 颗粒。

<p align="center">
  <img src="docs/images/06_dma_retry_protocol.png" alt="双端独立 Retry 背压协议与 MemCtrl 读写非对称语义" width="94%">
</p>

---

### 3. 单 Bank SRAM 与 NoncoherentXBar：真多体并发拓扑、Bank 冲突与有序响应

源码位置：[src/accel/sram/sram.hh](src/accel/sram/sram.hh)、[src/accel/sram/sram.cc](src/accel/sram/sram.cc)、[configs/run_accel.py](configs/run_accel.py)

> **架构说明**：C++ SimObject `SRAM` 被明确建模为**单 Bank 的片上 SRAM（Single-Bank SRAM）**，每个 `SRAM` 实例代表一块独立的物理 SRAM Bank，仅包含单个 `ResponsePort` 与该 Bank 自身的时序状态。多体片上存储阵列是在系统拓扑层（`configs/run_accel.py`）通过实例化 `num_banks` 个独立的单 Bank `SRAM`（`system.sram_banks[0..N-1]`），并将其分别挂接到 `NoncoherentXBar` 的 `N` 个 `mem_side_ports` 组装而成。

#### 3.1 多体并发拓扑、端口时间戳模型与有序 RespQueue

每个单 Bank `SRAM` 继承自 `gem5::memory::AbstractMemory`（原生支持连续、交错与 XOR 掩码 `AddrRange` 下的真实字节存储），并结合 `NoncoherentXBar` 完成周期精确的多体并行与 Bank 冲突建模：
- **拓扑层多 Bank 地址路由与真并发入口**：`configs/run_accel.py` 中的 `build_sram_bank_ranges()` 利用 gem5 原生 `AddrRange`（及 `ModuloAddrRange`）为 `N` 个单 Bank `SRAM` 分配互不重叠的地址空间，支持 `interleaved`（64 B 轮转交错）、`xor`（高低位掩码异或打散 $2^k$ 跨步热点）与 `block`（连续分块）三种映射。由于每个 `SRAM` Bank 独占一个 `NoncoherentXBar` `mem_side_port`，交叉开关自动为每个 Bank 创建独立的 `reqLayer[b]`，多个 `MXU`、`VectorUnit` 与 `DMA` 在同一周期访问不同 Bank 时可完全并行进入与返回，彻底消除单端口入口瓶颈，并在 `stats.txt` 中自动生成逐 Bank 独立统计（`system.sram_banks0..N-1`）；
- **单 Bank 端口时间戳模型**：每个单 Bank `SRAM` 内部维护空闲时间戳——在 `1RW` 模式下读写共享 `readFreeTick`，满足 $t_{\text{service}} = \max(t_{\text{arrive}},\, \text{freeTick})$、$\text{freeTick}' = t_{\text{service}} + T_{\text{cycle}}$、$t_{\text{resp}} = t_{\text{service}} + T_{\text{access}}$，当 $t_{\text{arrive}} < \text{freeTick}$ 时计为一次 Bank 冲突；在 `1R1W` 模式下拆分为 `readFreeTick` 与 `writeFreeTick`，支持同 Bank 读写并行；
- **独立 `RespQueue` 与有序响应**：每个单 Bank `SRAM` 各自维护独立的 `respQueue`、`retryResp` 与 `dequeueEvent`（不同 Bank 之间不会因响应侧背压互相阻塞）。队列按 $t_{\text{resp}}$ 升序维护并通过 `matchAddr()` 保证同地址严格保序，同时在队头提前时调用 `reschedule()` 及时触发响应返回。

<p align="center">
  <img src="docs/images/07_sram_bank_architecture.png" alt="片上多 Bank SRAM 映射、Bank 时间戳与有序响应队列示意" width="96%">
</p>

#### 3.2 Bank 冲突微观时序机制

下图对比了 `access_lat = 2 cyc`、`cycle_time = 4 cyc` 条件下无冲突与同体冲突的微观时序差异：在 `interleaved` 映射下，连续请求分散落入不同 Bank，前序 Bank 的恢复期完全被其他 Bank 的并行服务隐藏；而在 `block` 映射下，连续请求撞击同一 Bank 0，必须按 `cycle_time` 间隔串行化排队，等待时间逐笔线性累积。

<p align="center">
  <img src="docs/images/08_sram_bank_conflict.png" alt="interleaved 无冲突并发与 block 同体冲突排队微观时序对比" width="96%">
</p>

---

### 4. MXU 脉动阵列、VectorUnit 向量单元与 WorkloadDriver

源码位置：[src/accel/mxu/mxu.cc](src/accel/mxu/mxu.cc)、[src/accel/vector/vector_unit.cc](src/accel/vector/vector_unit.cc)、[src/accel/driver/workload_driver.cc](src/accel/driver/workload_driver.cc)

#### 4.1 MXU（脉动矩阵乘法单元）

每个 `MXU` 实例维护独立的四阶段状态机（`READ_A → READ_B → COMPUTE → WRITE_C → IDLE`）。访存阶段通过 `sram_port` 以 64 B 突发并发拉取与回写；计算阶段执行真实饱和 INT16 矩阵乘法，并按脉动阵列物理周期公式精准推进时钟：

$$T_{\text{compute}} = \left\lceil \frac{M}{R} \right\rceil \cdot \left\lceil \frac{N}{C} \right\rceil \cdot (R + C + K - 2) + T_{\text{drain}}$$

`MXU` 将结果矩阵 `C` 写回片上 `SRAM` 后通知 `Controller`，使矩阵阵列与向量单元在数据流上完全解耦，便于多 `MXU` 并行扩展与任意算子编排。

<p align="center">
  <img src="docs/images/09_mxu_fsm.png" alt="MXU 四阶段有限状态机与脉动阵列周期模型" width="96%">
</p>

#### 4.2 VectorUnit（SIMD 向量后处理单元）

`VectorUnit` 采用三阶段状态机（`READ_IN → COMPUTE → WRITE_OUT → IDLE`），按 `lanes`（默认 16）通道宽度计算向量执行周期 $T_{\text{vec}} = \lceil L / \text{lanes} \rceil \times T_{\text{op}}$，支持通过 `--vector-op` 切换 `VEC_ACT`（ReLU）、`VEC_NORM`（均值中心化定点归一化）与 `VEC_REDUCT`（按行归约求和广播）三类算子。

<p align="center">
  <img src="docs/images/10_vector_fsm.png" alt="VectorUnit 三阶段有限状态机与 SIMD 算子" width="96%">
</p>

#### 4.3 WorkloadDriver（工作负载驱动与端到端自检）

`WorkloadDriver` 支持**内建分块 GEMM 模式**与**通用外部程序模式（`.ntask`）**：在外部程序模式下，启动时通过零周期 Functional 通道将 `dram_init.bin` 灌入片外 DRAM 并加载 `program.ntask` 全部宏指令提交给 `Controller`；仿真结束后读回片外输出并与 `golden.bin` 逐元素比对，确认 100% 比特精确后调用 `exitSimulationLoopClassic()` 优雅结束。

---

## 算子映射框架（Conv2D / FlashAttention / Naive Attention）

为支持无需重编 gem5 即可快速探索不同算子、Tiling 切分与片上复用策略，模拟器采用**软硬件解耦的前端映射架构**：

1. **Python 映射编译器（`workloads/`）**：纯标准库实现（无第三方依赖），负责将高层算子切分为底层原语任务流（`program.ntask`），通过 `ProgramBuilder` 按物理地址区间**自动推导 `RAW / WAR / WAW` 依赖边**，同时导出片外输入镜像（`dram_init.bin`）与纯 INT16 定点参考结果（`golden.bin`）。
2. **纯 INT16 硬件原语扩展**：
   - **`MXU`**：新增 `accumulate`（Output-Stationary K 维累加 `READ_C → C += (A×B) >> rshift → WRITE_C`）、`transpose_b`（原生支持 $Q_i K_j^T$）与算术右移 `rshift`（免费融合 $1/\sqrt{d}$ 缩放）；
   - **`VectorUnit`**：内置 257 项纯整数查表 + 3-bit 线性插值 `exp` 单元（Q7.8 → Q0.12，零浮点运算），支持 `VEC_SOFTMAX`、`VEC_ONLINE_SOFTMAX`（维护 8 字节/行的片上 `{m, alpha, l}` 状态缓冲）、`VEC_ROW_SCALE` 与 `VEC_ROW_DIV`。
3. **内置三个完整算子映射器**：
   - **Conv2D（`--workload conv2d`）**：Python 侧完成 `im2col` 展开，采用多输出空间槽位（`--sram-slots`）+ **共享权重块广播** + **K 维 Ping-Pong 累加** + 片上 ReLU；
   - **FlashAttention（`--workload flash_attn`）**：多个 $Q_i$ 块常驻片上 SRAM，**共享同一份 Ping-Pong $K_j, V_j$ 缓冲**，所有中间 $S_{ij}, \tilde{P}_{ij}, O_i$ 与在线 Softmax 状态均留在片上，`S/P` 永不落盘 DDR4；
   - **Naive Attention（`--workload naive_attn`）**：使用完全相同的 INT16 $Q, K, V$ 输入，执行非融合三遍流程（$S, P$ 均写回并重读 DDR4），用于与 FlashAttention 直接做同参数 A/B 对比。

### 一键运行算子映射实验

```bash
# 1. Conv2D (16x16x32 -> 16x16x32, 3x3, pad=1)：对比串行基线 vs Scoreboard 权重共享并行
OUT_DIR=m5out/conv2d_ser ./scripts/run.sh --workload conv2d --schedule-mode serial --no-double-buffer
OUT_DIR=m5out/conv2d_sb  ./scripts/run.sh --workload conv2d --schedule-mode scoreboard --conv-tm 32 --conv-tn 32 --conv-tk 64

# 2. Naive Attention vs FlashAttention 同参数 A/B 对比 (N=128/256, d=64, Br=32, Bc=32)
OUT_DIR=m5out/naive_128 ./scripts/run.sh --workload naive_attn --seq-len 128 --head-dim 64 --attn-br 32
OUT_DIR=m5out/flash_128 ./scripts/run.sh --workload flash_attn --seq-len 128 --head-dim 64 --attn-br 32 --attn-bc 32

OUT_DIR=m5out/naive_256 ./scripts/run.sh --workload naive_attn --seq-len 256 --head-dim 64 --attn-br 32
OUT_DIR=m5out/flash_256 ./scripts/run.sh --workload flash_attn --seq-len 256 --head-dim 64 --attn-br 32 --attn-bc 32
```

### 实测对照结果（gem5 v26.0 · 1 GHz · 4× MXU `16×16` · 16-Bank Interleaved SRAM · DDR4-2400）

| 算子与配置 | 总周期数 | 片外 DMA 流量 | 片上 SRAM 占用 | 活跃 MXU 任务分布 | INT16 校验 |
| :--- | ---: | ---: | ---: | :--- | :---: |
| `conv2d` 串行基线 (`16×16×32, 3×3`) | 65,969 | 304.0 KB | 16 KB | `[40, 0, 0, 0]` | PASS |
| **`conv2d` Scoreboard 权重共享** (`tk=64`) | **23,208** | **196.0 KB** | 56 KB | `[21, 16, 3, 0]` | PASS |
| **`conv2d` Scoreboard 权重共享** (`tk=128`) | **22,751** | **196.0 KB** | 96 KB | `[12, 8, 2, 2]` | PASS |
| `naive_attn` (`N=128, d=64`) | 22,866 | 192.0 KB | 72 KB | `[4, 4, 0, 0]` | PASS |
| **`flash_attn` (`N=128, d=64`)** | **19,050** | **64.0 KB (-3.0×)** | **65 KB** | `[12, 10, 7, 3]` | PASS (`0.50 LSB`) |
| `naive_attn` (`N=256, d=64`) | 83,138 | 640.0 KB | 168 KB | `[8, 8, 0, 0]` | PASS |
| **`flash_attn` (`N=256, d=64`)** | **65,203** | **192.0 KB (-3.3×)** | **65 KB** | `[57, 35, 31, 5]` | PASS (`0.51 LSB`) |

> 注：纯定点 FlashAttention 与 Naive Attention 在完全相同输入下的平均绝对误差仅 `0.50–0.51 LSB`，且每个配置均通过 100% 比特精确硬件校验。

---

## 快速开始

### 环境要求

- **操作系统**：Linux x86_64（推荐 Ubuntu 20.04 / 22.04 或兼容发行版）
- **gem5 源码**：gem5 v26.0（默认位于本仓库同级目录 `../gem5`）
- **工具链**：GCC ≥ 10 / Clang ≥ 13、Python 3.10–3.12（含 `python3-dev`）、SCons ≥ 4.0、zlib、m4

### 三步跑通默认仿真

```bash
# 1. 进入仓库根目录
cd /path/to/my_accellerator

# 2. 编译 gem5 NULL ISA + 本加速器 EXTRAS 模块（并行 32 核）
./scripts/build.sh 32

# 3. 运行默认全系统仿真（4 Tiles × 64×64×64 · Scoreboard · 16-Bank Interleaved SRAM · DDR4）
./scripts/run.sh
```

看到如下输出即表示全系统功能与时序仿真通过：

```text
info: system.driver: End-to-end VEC_ACT(A*B) verification PASSED (4 tiles, 16384 INT16 elements = 32768 bytes 100% bit-exact) at tick 11883000
```

查看核心统计指标：

```bash
grep -E "^simTicks|scoreboardSkips|bankConflicts|avgAccessLatency|totalCycles|bytesTransferred" m5out/default/stats.txt
```

---

## 如何编译

编译脚本 [scripts/build.sh](scripts/build.sh) 封装了 gem5 `NULL` ISA 与 `EXTRAS` 插件的构建命令：

```bash
# 默认并行度为 64，可传入任意正整数覆盖
./scripts/build.sh 32
```

### 环境变量覆盖

默认约定本仓库与 `gem5/` 处于同一父目录（`../gem5`）。若 gem5 或 Conda/Python 环境位于其他路径，可通过环境变量覆盖：

```bash
GEM5_DIR=/opt/gem5 \
ENV_DIR=/opt/conda/envs/gem5 \
./scripts/build.sh 16
```

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `GEM5_DIR` | `<repo_parent>/gem5` | gem5 源码根目录 |
| `ENV_DIR` | `<repo_parent>/.gem5-env` | 可选 Python/Conda 环境目录（存在时自动加入 `PATH` 与 `LD_LIBRARY_PATH`） |
| 第 1 个位置参数 | `64` | SCons 并行编译作业数 `-j` |

### 增量编译说明

- **仅修改 `configs/run_accel.py` 或命令行参数**：**无需重新编译**，直接运行 `./scripts/run.sh` 即可生效。
- **修改 `src/accel/` 下的 `.hh` / `.cc` / `Accelerator.py`**：执行 `./scripts/build.sh` 进行增量编译，SCons 仅重编变更目标并重新链接 `gem5.opt`。

---

## 如何运行

[scripts/run.sh](scripts/run.sh) 负责启动 `gem5.opt` 并将所有位置参数透传给 [configs/run_accel.py](configs/run_accel.py)：

```bash
OUT_DIR=m5out/my_exp DEBUG_FLAGS="" ./scripts/run.sh [参数列表]
```

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `OUT_DIR` | `m5out/default` | gem5 输出目录（保存 `stats.txt`、`config.ini`、`config.json`） |
| `DEBUG_FLAGS` | 空（关闭日志） | gem5 调试开关，如 `Accel`（全部）或 `AccelCtrl,AccelMXU`（按模块组合） |
| `GEM5_BIN` | `${GEM5_DIR}/build/NULL/gem5.opt` | 自定义 `gem5.opt` 可执行文件路径 |

### 完整命令行参数速查表

| 参数 | 默认值 | 可选值 / 说明 |
| :--- | :--- | :--- |
| `--clock` | `1GHz` | 全局时钟频率（如 `500MHz`、`2GHz`） |
| `--dram-class` | `DDR4_2400_16x4` | 任意 gem5 内置 DRAM 类名（如 `DDR5_6400_4x8`、`LPDDR5_6400_1x16_BG_BL32`、`HBM_2000_4H_1x64`） |
| `--dram-size` | `64MB` | 片外主存容量（需满足所选 DRAM 类容量要求，如 DDR5 可设为 `1GB` 或 `2GB`） |
| `--num-mxus` | `4` | 脉动阵列数量（自动连入 `sram_xbar` 与 `Controller`） |
| `--array-size` | `16` | 单个 MXU 脉动阵列行列尺寸 `R = C`（如 `8`、`16`、`32`） |
| `--vec-lanes` | `16` | `VectorUnit` SIMD 并行通道宽度 |
| `--burst-size` | `64` | DMA 与计算单元单笔 Timing 突发字节数 |
| `--dma-inflight` | `16` | DMA 滑动窗口最大在途事务数 |
| `--unit-inflight` | `8` | MXU / VectorUnit 访存并发窗口深度 |
| `--xbar-width` | `64` | 片上 `NoncoherentXBar` 单端口数据位宽（字节/周期） |
| `--sram-size` | `2MiB` | 片上多 Bank `SRAM` 总容量（由 `num_banks` 个单 Bank `SRAM` 均分） |
| `--num-banks` | `16` | 独立单 Bank `SRAM` 实例数量（`xor` 模式需为 2 的幂） |
| `--sram-read-lat` | `2` | SRAM 读响应延迟（周期） |
| `--sram-write-lat` | `2` | SRAM 写响应延迟（周期） |
| `--sram-cycle-time` | `4` | 单个 Bank 的最小连续服务间隔（周期） |
| `--port-type` | `1RW` | `1RW`（单端口读写互斥）或 `1R1W`（伪双端口读写并行） |
| `--mapping` | `interleaved` | `interleaved` / `xor` / `block` |
| `--schedule-mode` | `scoreboard` | `scoreboard`（动态乱序并行）或 `serial`（单任务串行） |
| `--vector-op` | `act` | `act`（ReLU） / `norm`（中心化归一化） / `reduct`（行归约） |
| `--num-tiles` | `4` | 待执行 Tile 总数 |
| `--tile-m` / `--tile-n` / `--tile-k` | `64` / `64` / `64` | 单个 Tile 的矩阵乘法维度 `A[M×K] × B[K×N]` |
| `--no-double-buffer` | 关闭 | 关闭多槽位 Ping-Pong，所有 Tile 复用 `Slot 0` |
| `--preload-all` | 关闭 | 全量片上预取模式：先由 DMA 预取所有 Tile 入片上，再并行触发所有 MXU |

### 典型实验命令示例

```bash
# 1. Serial 串行模式 vs Scoreboard 多槽位并行模式
OUT_DIR=m5out/exp_serial     ./scripts/run.sh --schedule-mode serial --no-double-buffer
OUT_DIR=m5out/exp_scoreboard ./scripts/run.sh --schedule-mode scoreboard

# 2. Preload-All 片上预取多 MXU 并发，对比 interleaved 与 block 映射
OUT_DIR=m5out/exp_pre_int ./scripts/run.sh --preload-all --mapping interleaved
OUT_DIR=m5out/exp_pre_blk ./scripts/run.sh --preload-all --mapping block

# 3. 32×32×32 (6 Tiles) 对比三种片上 SRAM 地址映射策略
for m in interleaved xor block; do
  OUT_DIR=m5out/exp_sram_${m} ./scripts/run.sh \
    --tile-m 32 --tile-n 32 --tile-k 32 --num-tiles 6 --mapping "${m}"
done

# 4. 切换向量后处理算子（norm / reduct）
OUT_DIR=m5out/exp_norm   ./scripts/run.sh --tile-m 32 --tile-n 32 --tile-k 32 --num-tiles 2 --vector-op norm
OUT_DIR=m5out/exp_reduct ./scripts/run.sh --tile-m 32 --tile-n 32 --tile-k 32 --num-tiles 2 --vector-op reduct

# 5. 一键切换片外主存颗粒为 DDR5-6400
OUT_DIR=m5out/exp_ddr5 ./scripts/run.sh --dram-class DDR5_6400_4x8 --dram-size 1GB

# 6. 开启分模块硬件事件追踪
OUT_DIR=m5out/exp_trace DEBUG_FLAGS="AccelCtrl,AccelMXU" ./scripts/run.sh \
  --tile-m 32 --tile-n 32 --tile-k 32 --num-tiles 2 | head -n 60
```

---

## 如何自定义架构与配置参数

本模板支持从命令行快速调参到 C++ 新增自定义 `SimObject` 的三级架构定制：

### Level 1：命令行参数设计空间探索（无需编译）

直接组合 `scripts/run.sh` 参数扫描设计空间：
- **算力与访存配比**：调整 `--num-mxus 1|2|4|8`、`--array-size 8|16|32`、`--dma-inflight 1|4|16|32`；
- **片上存储微架构**：调整 `--num-banks 4|8|16|32`、`--sram-cycle-time 1|2|4|8`、`--port-type 1RW|1R1W`、`--mapping interleaved|xor|block`；
- **片外主存模型**：切换 `--dram-class DDR4_2400_16x4` / `DDR5_6400_4x8` / `HBM_2000_4H_1x64`。

### Level 2：自定义系统拓扑（修改 `configs/run_accel.py`，无需编译）

所有硬件对象实例化与端口连线均位于 [configs/run_accel.py](configs/run_accel.py)：
- **多时钟域建模**：为 `MXU` 或单 Bank `SRAM`（`sram_banks`）独立绑定不同的 `SrcClockDomain`，gem5 的全局 Tick 机制会自动对齐跨时钟域事务；
- **多通道片外主存 / 多 DMA 引擎**：实例化多个 `MemCtrl` 通道并通过额外 `NoncoherentXBar` 按地址交错映射连接至 `DMA.dram_port`。

### Level 3：新增算子或自定义硬件组件（C++ + Python SimObject）

#### 场景 A：为 `VectorUnit` 新增向量算子（如 `GELU` / `Softmax`）
1. 在 [src/accel/common/task.hh](src/accel/common/task.hh) 的 `TaskType` 枚举中新增算子类型；
2. 在 [src/accel/vector/vector_unit.cc](src/accel/vector/vector_unit.cc) 中实现对应的定点数值计算与周期延时分支；
3. 在 [src/accel/driver/workload_driver.cc](src/accel/driver/workload_driver.cc) 中补充对应的 CPU 参考实现分支以保持端到端校验闭环；
4. 执行 `./scripts/build.sh` 增量编译。

#### 场景 B：新增独立执行引擎（如 `SparseEngine` / `SFU`）
1. **Python 声明**：在 [src/accel/Accelerator.py](src/accel/Accelerator.py) 中继承 `ClockedObject`，定义 `cxx_header`、`cxx_class`、时序参数与 `sram_port = RequestPort(...)`；
2. **C++ 实现**：新建 `src/accel/<module>/<unit>.hh/.cc`，实现 `submitTask(const TaskDesc&)` 与 Timing 状态机（包含 `recvTimingResp` 与 `recvReqRetry` 背压处理），完成后回调 `controller->onTaskDone(taskId)`；
3. **构建注册**：在 [src/accel/SConscript](src/accel/SConscript) 中添加 `Source('<module>/<unit>.cc')` 与可选 `DebugFlag`；
4. **调度与连线**：在 [src/accel/controller/controller.cc](src/accel/controller/controller.cc) 的 `getReadRanges / getWriteRanges` 与任务派发逻辑中接入新引擎，并在 [configs/run_accel.py](configs/run_accel.py) 中将其 `sram_port` 连入 `sram_xbar.cpu_side_ports`；
5. 运行 `./scripts/build.sh` 并使用 `./scripts/run.sh` 验证。

---

## 许可证与致谢

本模板基于 [gem5 Simulator](https://www.gem5.org/) v26.0 构建，欢迎用于体系结构教学、AI 加速器设计空间探索（DSE）与开源项目二次开发。
