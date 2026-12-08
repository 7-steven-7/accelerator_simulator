"""Naive Attention & FlashAttention Pure-INT16 NPU Mappers.

Both mappers operate on the EXACT SAME deterministic INT16 Q, K, V tensors so
users can run direct apples-to-apples A/B comparisons on DDR4 traffic, cycle
count, SRAM utilization, and numerical fidelity:

  - Naive Attention (unfused 3-pass):
      Pass 1: S = (Q * K^T) >> rshift_qk  -> written to off-chip DRAM (N x N)
      Pass 2: P = Softmax(S)              -> read S from DRAM, write P to DRAM (N x N)
      Pass 3: O = (P * V) >> 12           -> read P, V from DRAM, write O to DRAM

  - FlashAttention (tiled on-chip fused online-softmax):
      Outer loop over Q_i [Br, d] (loaded ONCE, stays SRAM-resident):
        Inner loop over K_j, V_j [Bc, d] (Ping-Pong double-buffered):
          1. S_ij = (Q_i * K_j^T) >> rshift_qk          [stays in SharedSRAM]
          2. P_ij, (m, alpha, l) = OnlineSoftmax(S_ij)  [stays in SharedSRAM]
          3. if j > 0: O_i = (alpha * O_i) >> 12        [in-place in SharedSRAM]
          4. O_i += (P_ij * V_j) >> 12                  [accumulate in SharedSRAM]
        Epilogue: O_i = (O_i * 4096) / l_i              [in-place in SharedSRAM]
      Write final O_i to off-chip DRAM ONCE (S and P NEVER touch DRAM!).
"""

import math
import os

from workloads.npu_ir import (
    DramImage,
    ProgramBuilder,
    align_up,
    c_div,
    clamp_int16,
    fixed_exp_q8_to_q12,
    write_int16_bin,
)


def _generate_qkv(seq_len: int, head_dim: int):
    """Deterministic INT16 Q, K, V matrices with realistic attention logit spread."""
    q = [0] * (seq_len * head_dim)
    k = [0] * (seq_len * head_dim)
    v = [0] * (seq_len * head_dim)
    for r in range(seq_len):
        for c in range(head_dim):
            idx = r * head_dim + c
            # Structured + pseudo-random patterns creating sharp attention peaks
            qv = ((r * 13 + c * 7 + (r ^ c) * 3) % 65) - 32
            kv = ((r * 17 + c * 11 + (r & c) * 5) % 65) - 32
            vv = ((r * 19 + c * 5 + 7) % 127) - 63
            q[idx] = qv
            k[idx] = kv
            v[idx] = vv
    return q, k, v


def _default_rshift_qk(head_dim: int) -> int:
    # Divide by sqrt(d) via pure integer shift: e.g., d=64 -> shift 3 (div 8)
    return max(1, int(round(math.log2(max(2.0, math.sqrt(float(head_dim)))))))


def _ref_naive_attention(q, k, v, seq_len: int, head_dim: int, rshift_qk: int):
    """Bit-exact pure-INT16 Naive Attention reference matching hardware ops."""
    # Pass 1: S[N, N] = (Q @ K^T) >> rshift_qk
    s_mat = [0] * (seq_len * seq_len)
    for i in range(seq_len):
        qi = i * head_dim
        si = i * seq_len
        for j in range(seq_len):
            kj = j * head_dim
            acc = 0
            for d in range(head_dim):
                acc += q[qi + d] * k[kj + d]
            s_mat[si + j] = clamp_int16(acc >> rshift_qk)

    # Pass 2: P[N, N] = RowSoftmax(S)
    p_mat = [0] * (seq_len * seq_len)
    for i in range(seq_len):
        row = s_mat[i * seq_len : (i + 1) * seq_len]
        rmax = max(row)
        p_raw = [fixed_exp_q8_to_q12(val - rmax) for val in row]
        rsum = sum(p_raw) or 1
        base = i * seq_len
        for j in range(seq_len):
            p_mat[base + j] = clamp_int16(c_div(p_raw[j] * 4096, rsum))

    # Pass 3: O[N, d] = (P @ V) >> 12
    o_mat = [0] * (seq_len * head_dim)
    for i in range(seq_len):
        pi = i * seq_len
        oi = i * head_dim
        for d in range(head_dim):
            acc = 0
            for j in range(seq_len):
                acc += p_mat[pi + j] * v[j * head_dim + d]
            o_mat[oi + d] = clamp_int16(acc >> 12)
    return o_mat


def _ref_flash_attention(
    q, k, v, seq_len: int, head_dim: int, br: int, bc: int, rshift_qk: int
):
    """Bit-exact pure-INT16 FlashAttention reference matching hardware ops."""
    o_mat = [0] * (seq_len * head_dim)
    for i0 in range(0, seq_len, br):
        cur_br = min(br, seq_len - i0)
        o_tile = [0] * (cur_br * head_dim)
        m_state = [-32768] * cur_br
        l_state = [0] * cur_br

        for j_idx, j0 in enumerate(range(0, seq_len, bc)):
            cur_bc = min(bc, seq_len - j0)
            # 1. S_ij = (Q_i @ K_j^T) >> rshift_qk
            s_ij = [0] * (cur_br * cur_bc)
            for r in range(cur_br):
                qr = (i0 + r) * head_dim
                for c in range(cur_bc):
                    kc = (j0 + c) * head_dim
                    acc = 0
                    for d in range(head_dim):
                        acc += q[qr + d] * k[kc + d]
                    s_ij[r * cur_bc + c] = clamp_int16(acc >> rshift_qk)

            # 2. Online Softmax update
            p_ij = [0] * (cur_br * cur_bc)
            alphas = [0] * cur_br
            for r in range(cur_br):
                row = s_ij[r * cur_bc : (r + 1) * cur_bc]
                m_tile = max(row)
                if j_idx == 0:
                    m_new = m_tile
                    alpha = 0
                    l_old = 0
                else:
                    m_old = m_state[r]
                    m_new = m_old if m_old >= m_tile else m_tile
                    alpha = fixed_exp_q8_to_q12(m_old - m_new)
                    l_old = l_state[r]
                l_tile = 0
                for c in range(cur_bc):
                    p = fixed_exp_q8_to_q12(row[c] - m_new)
                    p_ij[r * cur_bc + c] = p
                    l_tile += p
                l_new = ((l_old * alpha) >> 12) + l_tile
                m_state[r] = m_new
                alphas[r] = alpha
                l_state[r] = l_new

            # 3. Rescale O_i for j > 0
            if j_idx > 0:
                for r in range(cur_br):
                    alpha = alphas[r]
                    base = r * head_dim
                    for d in range(head_dim):
                        o_tile[base + d] = clamp_int16((o_tile[base + d] * alpha) >> 12)

            # 4. O_i += (P_ij @ V_j) >> 12
            for r in range(cur_br):
                pr = r * cur_bc
                orow = r * head_dim
                for d in range(head_dim):
                    acc = 0
                    for c in range(cur_bc):
                        acc += p_ij[pr + c] * v[(j0 + c) * head_dim + d]
                    scaled = acc >> 12
                    val = (o_tile[orow + d] + scaled) if j_idx > 0 else scaled
                    o_tile[orow + d] = clamp_int16(val)

        # 5. Final normalization O_i = (O_i * 4096) / l_i
        for r in range(cur_br):
            denom = max(1, l_state[r])
            orow = r * head_dim
            for d in range(head_dim):
                o_tile[orow + d] = clamp_int16(c_div(o_tile[orow + d] * 4096, denom))

        dst_off = i0 * head_dim
        o_mat[dst_off : dst_off + cur_br * head_dim] = o_tile
    return o_mat


def compile_naive_attention(
    out_dir: str,
    seq_len: int = 128,
    head_dim: int = 64,
    br: int = 32,
    rshift_qk: int = -1,
    num_slots: int = 2,
    sram_base: int = 0x80000000,
):
    if rshift_qk < 0:
        rshift_qk = _default_rshift_qk(head_dim)

    q, k, v = _generate_qkv(seq_len, head_dim)
    golden = _ref_naive_attention(q, k, v, seq_len, head_dim, rshift_qk)

    # DRAM layout: Q[N,d], K[N,d], V[N,d], S[N,N] (materialized!), P[N,N] (materialized!), O[N,d]
    dram = DramImage(base_addr=0x0)
    dram_q = dram.alloc(seq_len * head_dim * 2)
    dram_k = dram.alloc(seq_len * head_dim * 2)
    dram_v = dram.alloc(seq_len * head_dim * 2)
    dram_s = dram.alloc(seq_len * seq_len * 2)
    dram_p = dram.alloc(seq_len * seq_len * 2)
    dram_o = dram.alloc(seq_len * head_dim * 2)
    dram.put_int16(dram_q, q)
    dram.put_int16(dram_k, k)
    dram.put_int16(dram_v, v)

    # SharedSRAM layout:
    #   Shared static K/V staging + num_slots row-strip slots (Q_i, S_i, P_i, O_i)
    row_blocks = [(i0, min(br, seq_len - i0)) for i0 in range(0, seq_len, br)]
    eff_slots = max(1, min(num_slots, len(row_blocks)))

    kv_bytes = align_up(seq_len * head_dim * 2, 64)
    sram_k_full = sram_base
    sram_v_full = sram_k_full + kv_bytes

    q_bytes = align_up(br * head_dim * 2, 64)
    sp_bytes = align_up(br * seq_len * 2, 64)
    slot_stride = align_up(q_bytes + 2 * sp_bytes + q_bytes, 256)
    slots_base = align_up(sram_v_full + kv_bytes, 256)
    sram_used_bytes = (slots_base + eff_slots * slot_stride) - sram_base

    prog = ProgramBuilder()

    # Pass 1: S = (Q @ K^T) >> rshift_qk -> materialized to off-chip DRAM_S
    prog.dma_load(0, dram_k, sram_k_full, seq_len * head_dim * 2)
    for bi, (i0, cur_br) in enumerate(row_blocks):
        slot = bi % eff_slots
        sb = slots_base + slot * slot_stride
        sq = sb
        ss = sq + q_bytes
        prog.dma_load(bi, dram_q + i0 * head_dim * 2, sq, cur_br * head_dim * 2)
        prog.matmul(
            bi,
            sq,
            sram_k_full,
            ss,
            cur_br,
            seq_len,
            head_dim,
            accumulate=False,
            transpose_b=True,
            rshift=rshift_qk,
        )
        prog.dma_store(bi, ss, dram_s + i0 * seq_len * 2, cur_br * seq_len * 2)

    # Pass 2: Read S from DRAM_S -> VEC_SOFTMAX -> write P to DRAM_P
    for bi, (i0, cur_br) in enumerate(row_blocks):
        slot = bi % eff_slots
        sb = slots_base + slot * slot_stride
        ss = sb + q_bytes
        sp = ss + sp_bytes
        prog.dma_load(bi, dram_s + i0 * seq_len * 2, ss, cur_br * seq_len * 2)
        prog.vec_softmax(bi, ss, sp, cur_br, seq_len)
        prog.dma_store(bi, sp, dram_p + i0 * seq_len * 2, cur_br * seq_len * 2)

    # Pass 3: Read P from DRAM_P & V from DRAM_V -> O = (P @ V) >> 12 -> write O to DRAM_O
    prog.dma_load(0, dram_v, sram_v_full, seq_len * head_dim * 2)
    for bi, (i0, cur_br) in enumerate(row_blocks):
        slot = bi % eff_slots
        sb = slots_base + slot * slot_stride
        sp = sb + q_bytes + sp_bytes
        so = sp + sp_bytes
        prog.dma_load(bi, dram_p + i0 * seq_len * 2, sp, cur_br * seq_len * 2)
        prog.matmul(
            bi,
            sp,
            sram_v_full,
            so,
            cur_br,
            head_dim,
            seq_len,
            accumulate=False,
            transpose_b=False,
            rshift=12,
        )
        prog.dma_store(bi, so, dram_o + i0 * head_dim * 2, cur_br * head_dim * 2)

    os.makedirs(out_dir, exist_ok=True)
    program_path = os.path.join(out_dir, "program.ntask")
    dram_init_path = os.path.join(out_dir, "dram_init.bin")
    golden_path = os.path.join(out_dir, "golden.bin")

    header = (
        f"Workload: Naive Attention (Unfused 3-Pass, S and P materialized to DRAM)\n"
        f"Shape: seq_len={seq_len}, head_dim={head_dim}, Br={br}, rshift_qk={rshift_qk}\n"
        f"Peak SharedSRAM footprint: {sram_used_bytes} B, Total tasks: {len(prog.tasks)}"
    )
    prog.write_ntask(program_path, header)
    dram.write_file(dram_init_path)
    write_int16_bin(golden_path, golden)

    return {
        "program_file": program_path,
        "dram_init_file": dram_init_path,
        "dram_init_addr": 0x0,
        "golden_file": golden_path,
        "verify_dram_addr": dram_o,
        "verify_bytes": len(golden) * 2,
        "num_tasks": len(prog.tasks),
        "sram_bytes": sram_used_bytes,
        "summary": (
            f"naive_attn(N={seq_len}, d={head_dim}, Br={br}, "
            f"tasks={len(prog.tasks)}, sram={sram_used_bytes // 1024}KB)"
        ),
    }


def compile_flash_attention(
    out_dir: str,
    seq_len: int = 128,
    head_dim: int = 64,
    br: int = 32,
    bc: int = 32,
    rshift_qk: int = -1,
    num_q_slots: int = 4,
    double_buf_kv: bool = True,
    sram_base: int = 0x80000000,
):
    if rshift_qk < 0:
        rshift_qk = _default_rshift_qk(head_dim)

    q, k, v = _generate_qkv(seq_len, head_dim)
    golden = _ref_flash_attention(q, k, v, seq_len, head_dim, br, bc, rshift_qk)
    naive_ref = _ref_naive_attention(q, k, v, seq_len, head_dim, rshift_qk)
    diffs = [abs(a - b) for a, b in zip(golden, naive_ref)]
    max_diff = max(diffs) if diffs else 0
    mean_diff = (sum(diffs) / len(diffs)) if diffs else 0.0

    # DRAM layout: ONLY Q, K, V, and final O (NO intermediate N x N S or P!)
    dram = DramImage(base_addr=0x0)
    dram_q = dram.alloc(seq_len * head_dim * 2)
    dram_k = dram.alloc(seq_len * head_dim * 2)
    dram_v = dram.alloc(seq_len * head_dim * 2)
    dram_o = dram.alloc(seq_len * head_dim * 2)
    dram.put_int16(dram_q, q)
    dram.put_int16(dram_k, k)
    dram.put_int16(dram_v, v)

    q_blocks = [(i0, min(br, seq_len - i0)) for i0 in range(0, seq_len, br)]
    kv_blocks = [(j0, min(bc, seq_len - j0)) for j0 in range(0, seq_len, bc)]
    eff_q_slots = max(1, min(num_q_slots, len(q_blocks)))
    kv_bufs = 2 if double_buf_kv else 1

    # SharedSRAM layout:
    #   - Shared Ping-Pong K_buf[0..1] and V_buf[0..1] broadcast-reused by ALL Q-slots!
    #   - Per Q-slot private resident buffers: Q_i | O_i | STATE (m,alpha,l) | S_ij | P_ij
    q_stride = align_up(br * head_dim * 2, 64)
    st_stride = align_up(br * 8, 64)
    kv_stride = align_up(bc * head_dim * 2, 64)
    sp_stride = align_up(br * bc * 2, 64)

    sram_k = [sram_base + kb * kv_stride for kb in range(kv_bufs)]
    v_base = sram_base + kv_bufs * kv_stride
    sram_v = [v_base + kb * kv_stride for kb in range(kv_bufs)]
    slots_base = align_up(v_base + kv_bufs * kv_stride, 256)
    slot_stride = align_up(2 * q_stride + st_stride + 2 * sp_stride, 256)
    sram_used_bytes = (slots_base + eff_q_slots * slot_stride) - sram_base

    prog = ProgramBuilder()

    # Batch `eff_q_slots` resident Q_i blocks so each (K_j, V_j) is fetched ONCE
    # from DDR4 and shared concurrently by all active MXUs in SharedSRAM!
    for q_batch_start in range(0, len(q_blocks), eff_q_slots):
        batch = q_blocks[q_batch_start : q_batch_start + eff_q_slots]

        # 1. Load all Q_i in this parallel batch into resident SRAM slots ONCE
        slot_meta = []
        for s_idx, (i0, cur_br) in enumerate(batch):
            q_id = q_batch_start + s_idx
            sb = slots_base + s_idx * slot_stride
            sram_q = sb
            sram_o = sram_q + q_stride
            sram_st = sram_o + q_stride
            sram_s = sram_st + st_stride
            sram_p = sram_s + sp_stride

            prog.dma_load(q_id, dram_q + i0 * head_dim * 2, sram_q, cur_br * head_dim * 2)
            slot_meta.append(
                (q_id, i0, cur_br, sram_q, sram_o, sram_st, sram_s, sram_p)
            )

        # 2. Stream shared K_j, V_j ONCE per j across all resident Q_i slots
        for j_idx, (j0, cur_bc) in enumerate(kv_blocks):
            kb = j_idx % kv_bufs
            prog.dma_load(
                j_idx, dram_k + j0 * head_dim * 2, sram_k[kb], cur_bc * head_dim * 2
            )
            prog.dma_load(
                j_idx, dram_v + j0 * head_dim * 2, sram_v[kb], cur_bc * head_dim * 2
            )
            for (
                q_id,
                i0,
                cur_br,
                sram_q,
                sram_o,
                sram_st,
                sram_s,
                sram_p,
            ) in slot_meta:
                prog.matmul(
                    q_id,
                    sram_q,
                    sram_k[kb],
                    sram_s,
                    cur_br,
                    cur_bc,
                    head_dim,
                    accumulate=False,
                    transpose_b=True,
                    rshift=rshift_qk,
                )
                prog.vec_online_softmax(
                    q_id,
                    sram_s,
                    sram_p,
                    sram_st,
                    cur_br,
                    cur_bc,
                    init_state=(j_idx == 0),
                )
                if j_idx > 0:
                    prog.vec_row_scale(q_id, sram_o, sram_o, sram_st, cur_br, head_dim)
                prog.matmul(
                    q_id,
                    sram_p,
                    sram_v[kb],
                    sram_o,
                    cur_br,
                    head_dim,
                    cur_bc,
                    accumulate=(j_idx > 0),
                    transpose_b=False,
                    rshift=12,
                )

        # 3. Final row-wise normalization & single DRAM write-back of O_i
        for (
            q_id,
            i0,
            cur_br,
            sram_q,
            sram_o,
            sram_st,
            sram_s,
            sram_p,
        ) in slot_meta:
            prog.vec_row_div(q_id, sram_o, sram_o, sram_st, cur_br, head_dim)
            prog.dma_store(
                q_id, sram_o, dram_o + i0 * head_dim * 2, cur_br * head_dim * 2
            )

    os.makedirs(out_dir, exist_ok=True)
    program_path = os.path.join(out_dir, "program.ntask")
    dram_init_path = os.path.join(out_dir, "dram_init.bin")
    golden_path = os.path.join(out_dir, "golden.bin")

    header = (
        f"Workload: FlashAttention (Tiled On-Chip Fused Online-Softmax, Pure INT16)\n"
        f"Shape: seq_len={seq_len}, head_dim={head_dim}, Br={br}, Bc={bc}, "
        f"rshift_qk={rshift_qk}, q_slots={eff_q_slots}, double_buf_kv={double_buf_kv}\n"
        f"Peak SharedSRAM footprint: {sram_used_bytes} B, Total tasks: {len(prog.tasks)}\n"
        f"Fixed-point Flash vs Naive Attention diff: max={max_diff} LSB, mean={mean_diff:.3f} LSB"
    )
    prog.write_ntask(program_path, header)
    dram.write_file(dram_init_path)
    write_int16_bin(golden_path, golden)

    return {
        "program_file": program_path,
        "dram_init_file": dram_init_path,
        "dram_init_addr": 0x0,
        "golden_file": golden_path,
        "verify_dram_addr": dram_o,
        "verify_bytes": len(golden) * 2,
        "num_tasks": len(prog.tasks),
        "sram_bytes": sram_used_bytes,
        "flash_vs_naive_max_lsb": max_diff,
        "flash_vs_naive_mae_lsb": mean_diff,
        "summary": (
            f"flash_attn(N={seq_len}, d={head_dim}, Br={br}, Bc={bc}, "
            f"q_slots={eff_q_slots}, tasks={len(prog.tasks)}, "
            f"sram={sram_used_bytes // 1024}KB, vs_naive_mae={mean_diff:.2f}LSB)"
        ),
    }
