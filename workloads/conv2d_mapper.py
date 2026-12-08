"""Conv2D (im2col -> K-tiled Output-Stationary GEMM + ReLU) NPU Mapper.

Maps a 2D convolution Y = ReLU(Conv2D(X, W)) onto the pure-INT16 NPU:
  1. Performs im2col lowering in Python:
       A[M_total, K_total] where M_total = H_out * W_out, K_total = Kh * Kw * Cin
       B[K_total, N_total] where N_total = Cout
  2. Tiles (M, N, K) into (tm, tn, tk) blocks with Output-Stationary K-dimension
     partial-sum accumulation (`accumulate=True`) in on-chip SharedSRAM;
  3. Uses multi-slot output parallelism (to drive multiple MXUs concurrently) and
     optional K-dimension Ping-Pong double buffering (to overlap DMA & MXU);
  4. Emits program.ntask, dram_init.bin, and bit-exact INT16 golden.bin.
"""

import os

from workloads.npu_ir import (
    DramImage,
    ProgramBuilder,
    align_up,
    clamp_int16,
    write_int16_bin,
)


def compile_conv2d(
    out_dir: str,
    in_h: int = 16,
    in_w: int = 16,
    in_c: int = 32,
    out_c: int = 32,
    k_h: int = 3,
    k_w: int = 3,
    stride: int = 1,
    pad: int = 1,
    tm: int = 32,
    tn: int = 32,
    tk: int = 64,
    rshift: int = 3,
    relu: bool = True,
    num_slots: int = 4,
    double_buf_k: bool = True,
    sram_base: int = 0x80000000,
):
    out_h = (in_h + 2 * pad - k_h) // stride + 1
    out_w = (in_w + 2 * pad - k_w) // stride + 1
    m_total = out_h * out_w
    k_total = k_h * k_w * in_c
    n_total = out_c

    # 1. Deterministic INT16 input feature map X[H, W, Cin] and weights W[Kh, Kw, Cin, Cout]
    x_feat = [
        ((i * 7 + 3) % 9) - 4 for i in range(in_h * in_w * in_c)
    ]
    w_filt = [
        ((i * 11 + 5) % 9) - 4 for i in range(k_total * n_total)
    ]

    # 2. im2col lowering: A_im2col[m_total][k_total]
    a_im2col = [0] * (m_total * k_total)
    for oh in range(out_h):
        for ow in range(out_w):
            row = oh * out_w + ow
            row_off = row * k_total
            col = 0
            for kh in range(k_h):
                ih = oh * stride - pad + kh
                for kw in range(k_w):
                    iw = ow * stride - pad + kw
                    if 0 <= ih < in_h and 0 <= iw < in_w:
                        src_off = (ih * in_w + iw) * in_c
                        a_im2col[row_off + col : row_off + col + in_c] = x_feat[
                            src_off : src_off + in_c
                        ]
                    col += in_c

    # 3. Partition into tiled DRAM blocks & compute exact INT16 hardware golden
    m_ranges = [(m0, min(tm, m_total - m0)) for m0 in range(0, m_total, tm)]
    n_ranges = [(n0, min(tn, n_total - n0)) for n0 in range(0, n_total, tn)]
    k_ranges = [(k0, min(tk, k_total - k0)) for k0 in range(0, k_total, tk)]

    dram = DramImage(base_addr=0x0)
    dram_a_addrs = {}
    dram_b_addrs = {}

    for mi, (m0, cur_m) in enumerate(m_ranges):
        for ki, (k0, cur_k) in enumerate(k_ranges):
            block_a = []
            for r in range(m0, m0 + cur_m):
                base = r * k_total + k0
                block_a.extend(a_im2col[base : base + cur_k])
            addr = dram.alloc(cur_m * cur_k * 2)
            dram.put_int16(addr, block_a)
            dram_a_addrs[(mi, ki)] = (addr, block_a)

    for ki, (k0, cur_k) in enumerate(k_ranges):
        for ni, (n0, cur_n) in enumerate(n_ranges):
            block_b = []
            for kk in range(k0, k0 + cur_k):
                base = kk * n_total + n0
                block_b.extend(w_filt[base : base + cur_n])
            addr = dram.alloc(cur_k * cur_n * 2)
            dram.put_int16(addr, block_b)
            dram_b_addrs[(ki, ni)] = (addr, block_b)

    # Contiguous tiled output region in DRAM for bit-exact verification
    verify_dram_addr = dram.alloc(m_total * n_total * 2)
    out_tile_addrs = {}
    out_cursor = verify_dram_addr
    for mi, (_, cur_m) in enumerate(m_ranges):
        for ni, (_, cur_n) in enumerate(n_ranges):
            out_tile_addrs[(mi, ni)] = out_cursor
            out_cursor += cur_m * cur_n * 2

    # 4. Allocate SharedSRAM:
    #    - Shared Ping-Pong B_buf[0..1] reused across all M-slots in a parallel batch
    #    - Per M-slot private buffers: A_buf[0..1], C_acc (Output-Stationary), Y_out
    eff_m_slots = max(1, min(num_slots, len(m_ranges)))
    k_bufs = 2 if double_buf_k else 1

    a_stride = align_up(tm * tk * 2, 64)
    b_stride = align_up(tk * tn * 2, 64)
    c_stride = align_up(tm * tn * 2, 64)

    sram_b = [sram_base + kb * b_stride for kb in range(k_bufs)]
    slots_base = align_up(sram_base + k_bufs * b_stride, 256)
    slot_stride = align_up(k_bufs * a_stride + 2 * c_stride, 256)
    sram_used_bytes = (slots_base + eff_m_slots * slot_stride) - sram_base

    prog = ProgramBuilder()
    golden_map = {}

    # Output-Stationary + Multi-MXU Weight-Broadcast scheduling:
    # Process N tiles in outer loop, batching `eff_m_slots` spatial M tiles together
    # so B(ki, ni) is fetched ONCE from DRAM and read concurrently by all active MXUs.
    for ni, (_, cur_n) in enumerate(n_ranges):
        for m_batch_start in range(0, len(m_ranges), eff_m_slots):
            batch_mi = list(
                range(m_batch_start, min(m_batch_start + eff_m_slots, len(m_ranges)))
            )
            c_accs = {}
            slot_addrs = {}
            for s_idx, mi in enumerate(batch_mi):
                _, cur_m = m_ranges[mi]
                sb = slots_base + s_idx * slot_stride
                sa = [sb + kb * a_stride for kb in range(k_bufs)]
                sc = sb + k_bufs * a_stride
                sy = sc + c_stride
                slot_addrs[mi] = (sa, sc, sy)
                c_accs[mi] = [0] * (cur_m * cur_n)

            for ki, (_, cur_k) in enumerate(k_ranges):
                kb = ki % k_bufs
                ddr_b, blk_b = dram_b_addrs[(ki, ni)]
                # Fetch shared weight tile ONCE for all M-tiles in this batch
                prog.dma_load(ki, ddr_b, sram_b[kb], cur_k * cur_n * 2)

                for mi in batch_mi:
                    _, cur_m = m_ranges[mi]
                    tile_id = mi * len(n_ranges) + ni
                    sa, sc, _ = slot_addrs[mi]
                    ddr_a, blk_a = dram_a_addrs[(mi, ki)]

                    prog.dma_load(tile_id, ddr_a, sa[kb], cur_m * cur_k * 2)
                    prog.matmul(
                        tile_id,
                        sa[kb],
                        sram_b[kb],
                        sc,
                        cur_m,
                        cur_n,
                        cur_k,
                        accumulate=(ki > 0),
                        transpose_b=False,
                        rshift=rshift,
                    )

                    # Reference K-step computation
                    c_acc = c_accs[mi]
                    for i in range(cur_m):
                        a_row = i * cur_k
                        c_row = i * cur_n
                        for j in range(cur_n):
                            s = 0
                            for kk in range(cur_k):
                                s += blk_a[a_row + kk] * blk_b[kk * cur_n + j]
                            scaled = (s >> rshift) if rshift > 0 else s
                            val = (c_acc[c_row + j] + scaled) if ki > 0 else scaled
                            c_acc[c_row + j] = clamp_int16(val)

            for mi in batch_mi:
                _, cur_m = m_ranges[mi]
                tile_id = mi * len(n_ranges) + ni
                _, sc, sy = slot_addrs[mi]
                if relu:
                    prog.vec_act(tile_id, sc, sy, cur_m * cur_n)
                    prog.dma_store(
                        tile_id, sy, out_tile_addrs[(mi, ni)], cur_m * cur_n * 2
                    )
                    golden_map[(mi, ni)] = [v if v > 0 else 0 for v in c_accs[mi]]
                else:
                    prog.dma_store(
                        tile_id, sc, out_tile_addrs[(mi, ni)], cur_m * cur_n * 2
                    )
                    golden_map[(mi, ni)] = c_accs[mi]

    golden_flat = []
    for mi in range(len(m_ranges)):
        for ni in range(len(n_ranges)):
            golden_flat.extend(golden_map[(mi, ni)])
    eff_slots = eff_m_slots

    # 5. Write artifacts into out_dir
    os.makedirs(out_dir, exist_ok=True)
    program_path = os.path.join(out_dir, "program.ntask")
    dram_init_path = os.path.join(out_dir, "dram_init.bin")
    golden_path = os.path.join(out_dir, "golden.bin")

    header = (
        f"Workload: Conv2D (im2col -> K-Accum GEMM{' + ReLU' if relu else ''})\n"
        f"Shape: X[{in_h}x{in_w}x{in_c}] * W[{k_h}x{k_w}x{in_c}x{out_c}] -> "
        f"Y[{out_h}x{out_w}x{out_c}] (GEMM {m_total}x{n_total}x{k_total})\n"
        f"Tiling: tm={tm}, tn={tn}, tk={tk}, k_chunks={len(k_ranges)}, "
        f"slots={eff_slots}, double_buf_k={double_buf_k}, rshift={rshift}\n"
        f"Peak SharedSRAM footprint: {sram_used_bytes} B, Total tasks: {len(prog.tasks)}"
    )
    prog.write_ntask(program_path, header)
    dram.write_file(dram_init_path)
    write_int16_bin(golden_path, golden_flat)

    return {
        "program_file": program_path,
        "dram_init_file": dram_init_path,
        "dram_init_addr": 0x0,
        "golden_file": golden_path,
        "verify_dram_addr": verify_dram_addr,
        "verify_bytes": len(golden_flat) * 2,
        "num_tasks": len(prog.tasks),
        "sram_bytes": sram_used_bytes,
        "summary": (
            f"conv2d({in_h}x{in_w}x{in_c}->out{out_c}, k={k_h}x{k_w}, "
            f"gemm={m_total}x{n_total}x{k_total}, tile={tm}x{tn}x{tk}, "
            f"tasks={len(prog.tasks)}, sram={sram_used_bytes // 1024}KB)"
        ),
    }
