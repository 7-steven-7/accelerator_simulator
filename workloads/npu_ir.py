"""NPU Task IR, automatic RAW/WAR/WAW dependency builder, DRAM image helper,
and bit-exact pure-integer fixed-point arithmetic matching C++ MXU & VectorUnit.
"""

import math
import os
import struct

# 257-entry ROM LUT matching C++ VectorUnit::EXP_Q8_TO_Q12_LUT bit-for-bit
EXP_Q8_TO_Q12_LUT = [
    int(round(4096.0 * math.exp(-(i * 8) / 256.0))) for i in range(257)
]


def clamp_int16(v: int) -> int:
    if v < -32768:
        return -32768
    if v > 32767:
        return 32767
    return int(v)


def c_div(a: int, b: int) -> int:
    """C/C++ integer division truncating toward zero (for b > 0)."""
    if a >= 0:
        return a // b
    return -((-a) // b)


def fixed_exp_q8_to_q12(dx_q8: int) -> int:
    """Pure integer LUT + 3-bit linear interpolation matching C++ VectorUnit."""
    if dx_q8 >= 0:
        return 4096
    neg = -dx_q8
    if neg >= 2048:
        return 0
    idx = neg >> 3
    frac = neg & 7
    y0 = EXP_Q8_TO_Q12_LUT[idx]
    y1 = EXP_Q8_TO_Q12_LUT[idx + 1]
    return y0 - (((y0 - y1) * frac) >> 3)


def align_up(val: int, align: int = 64) -> int:
    return ((val + align - 1) // align) * align


class DramImage:
    """Contiguous off-chip DRAM allocator & binary image builder (INT16 little-endian)."""

    def __init__(self, base_addr: int = 0x0):
        self.base_addr = base_addr
        self.cursor = base_addr
        self.buf = bytearray()

    def alloc(self, num_bytes: int, align: int = 64) -> int:
        addr = align_up(self.cursor, align)
        end_off = (addr + num_bytes) - self.base_addr
        if end_off > len(self.buf):
            self.buf.extend(b"\x00" * (end_off - len(self.buf)))
        self.cursor = addr + num_bytes
        return addr

    def put_int16(self, addr: int, values) -> None:
        raw = struct.pack(f"<{len(values)}h", *values)
        off = addr - self.base_addr
        end = off + len(raw)
        if end > len(self.buf):
            self.buf.extend(b"\x00" * (end - len(self.buf)))
        self.buf[off:end] = raw

    def write_file(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(self.buf)


def _ranges_overlap(r1, r2) -> bool:
    for a0, a1 in r1:
        if a1 <= a0:
            continue
        for b0, b1 in r2:
            if b1 <= b0:
                continue
            if a0 < b1 and b0 < a1:
                return True
    return False


class ProgramBuilder:
    """Builds a dependency-tracked NPU macro-instruction program (.ntask).

    Automatically infers RAW, WAR, and WAW dependencies from the physical
    address intervals accessed by each emitted task so the hardware Controller
    Scoreboard can safely maximize DMA / MXU / VectorUnit concurrency.
    """

    def __init__(self):
        self.tasks = []
        self._reads = []
        self._writes = []

    def _emit(
        self,
        op: str,
        tile_id: int,
        read_ranges,
        write_ranges,
        src_addr: int = 0,
        wgt_addr: int = 0,
        dst_addr: int = 0,
        aux_addr: int = 0,
        m: int = 0,
        n: int = 0,
        k: int = 0,
        length: int = 0,
        num_bytes: int = 0,
        aux_bytes: int = 0,
        acc: bool = False,
        trans_b: bool = False,
        rshift: int = 0,
        init_state: bool = False,
        extra_deps=None,
    ) -> int:
        tid = len(self.tasks)
        deps = set(extra_deps or [])

        # Automatic RAW / WAR / WAW hazard edge inference across prior tasks
        for prev_id in range(tid):
            p_r = self._reads[prev_id]
            p_w = self._writes[prev_id]
            if (
                _ranges_overlap(read_ranges, p_w)
                or _ranges_overlap(write_ranges, p_r)
                or _ranges_overlap(write_ranges, p_w)
            ):
                deps.add(prev_id)

        self.tasks.append(
            {
                "id": tid,
                "tile_id": tile_id,
                "op": op,
                "src": src_addr,
                "wgt": wgt_addr,
                "dst": dst_addr,
                "aux": aux_addr,
                "m": m,
                "n": n,
                "k": k,
                "length": length,
                "num_bytes": num_bytes,
                "aux_bytes": aux_bytes,
                "acc": 1 if acc else 0,
                "trans_b": 1 if trans_b else 0,
                "rshift": int(rshift),
                "init_state": 1 if init_state else 0,
                "deps": sorted(deps),
            }
        )
        self._reads.append(list(read_ranges))
        self._writes.append(list(write_ranges))
        return tid

    def dma_load(self, tile_id: int, dram_src: int, sram_dst: int, num_bytes: int) -> int:
        return self._emit(
            "DMA_LOAD",
            tile_id,
            read_ranges=[(dram_src, dram_src + num_bytes)],
            write_ranges=[(sram_dst, sram_dst + num_bytes)],
            src_addr=dram_src,
            dst_addr=sram_dst,
            num_bytes=num_bytes,
        )

    def dma_store(self, tile_id: int, sram_src: int, dram_dst: int, num_bytes: int) -> int:
        return self._emit(
            "DMA_STORE",
            tile_id,
            read_ranges=[(sram_src, sram_src + num_bytes)],
            write_ranges=[(dram_dst, dram_dst + num_bytes)],
            src_addr=sram_src,
            dst_addr=dram_dst,
            num_bytes=num_bytes,
        )

    def matmul(
        self,
        tile_id: int,
        a_addr: int,
        b_addr: int,
        c_addr: int,
        m: int,
        n: int,
        k: int,
        accumulate: bool = False,
        transpose_b: bool = False,
        rshift: int = 0,
    ) -> int:
        ba = m * k * 2
        bb = k * n * 2
        bc = m * n * 2
        reads = [(a_addr, a_addr + ba), (b_addr, b_addr + bb)]
        if accumulate:
            reads.append((c_addr, c_addr + bc))
        writes = [(c_addr, c_addr + bc)]
        return self._emit(
            "MATMUL",
            tile_id,
            read_ranges=reads,
            write_ranges=writes,
            src_addr=a_addr,
            wgt_addr=b_addr,
            dst_addr=c_addr,
            m=m,
            n=n,
            k=k,
            acc=accumulate,
            trans_b=transpose_b,
            rshift=rshift,
        )

    def vec_act(self, tile_id: int, src_addr: int, dst_addr: int, length: int) -> int:
        nb = length * 2
        return self._emit(
            "VEC_ACT",
            tile_id,
            read_ranges=[(src_addr, src_addr + nb)],
            write_ranges=[(dst_addr, dst_addr + nb)],
            src_addr=src_addr,
            dst_addr=dst_addr,
            length=length,
        )

    def vec_softmax(
        self, tile_id: int, src_addr: int, dst_addr: int, rows: int, cols: int
    ) -> int:
        length = rows * cols
        nb = length * 2
        return self._emit(
            "VEC_SOFTMAX",
            tile_id,
            read_ranges=[(src_addr, src_addr + nb)],
            write_ranges=[(dst_addr, dst_addr + nb)],
            src_addr=src_addr,
            dst_addr=dst_addr,
            m=rows,
            n=cols,
            length=length,
        )

    def vec_online_softmax(
        self,
        tile_id: int,
        src_addr: int,
        dst_addr: int,
        state_addr: int,
        rows: int,
        cols: int,
        init_state: bool,
    ) -> int:
        length = rows * cols
        nb = length * 2
        sb = rows * 8
        reads = [(src_addr, src_addr + nb)]
        if not init_state:
            reads.append((state_addr, state_addr + sb))
        writes = [(dst_addr, dst_addr + nb), (state_addr, state_addr + sb)]
        return self._emit(
            "VEC_ONLINE_SOFTMAX",
            tile_id,
            read_ranges=reads,
            write_ranges=writes,
            src_addr=src_addr,
            dst_addr=dst_addr,
            aux_addr=state_addr,
            m=rows,
            n=cols,
            length=length,
            aux_bytes=sb,
            init_state=init_state,
        )

    def vec_row_scale(
        self,
        tile_id: int,
        src_addr: int,
        dst_addr: int,
        state_addr: int,
        rows: int,
        cols: int,
    ) -> int:
        length = rows * cols
        nb = length * 2
        sb = rows * 8
        return self._emit(
            "VEC_ROW_SCALE",
            tile_id,
            read_ranges=[(src_addr, src_addr + nb), (state_addr, state_addr + sb)],
            write_ranges=[(dst_addr, dst_addr + nb)],
            src_addr=src_addr,
            dst_addr=dst_addr,
            aux_addr=state_addr,
            m=rows,
            n=cols,
            length=length,
            aux_bytes=sb,
        )

    def vec_row_div(
        self,
        tile_id: int,
        src_addr: int,
        dst_addr: int,
        state_addr: int,
        rows: int,
        cols: int,
    ) -> int:
        length = rows * cols
        nb = length * 2
        sb = rows * 8
        return self._emit(
            "VEC_ROW_DIV",
            tile_id,
            read_ranges=[(src_addr, src_addr + nb), (state_addr, state_addr + sb)],
            write_ranges=[(dst_addr, dst_addr + nb)],
            src_addr=src_addr,
            dst_addr=dst_addr,
            aux_addr=state_addr,
            m=rows,
            n=cols,
            length=length,
            aux_bytes=sb,
        )

    def write_ntask(self, path: str, header_comment: str = "") -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("# NPU Macro-Instruction Program (.ntask)\n")
            if header_comment:
                for line in header_comment.strip().splitlines():
                    f.write(f"# {line}\n")
            f.write(
                "# id tile OP src wgt dst aux m n k len bytes aux_bytes "
                "acc transB rshift init deps\n"
            )
            for t in self.tasks:
                deps_s = ",".join(str(d) for d in t["deps"]) if t["deps"] else "-"
                f.write(
                    f"{t['id']} {t['tile_id']} {t['op']} "
                    f"0x{t['src']:x} 0x{t['wgt']:x} 0x{t['dst']:x} 0x{t['aux']:x} "
                    f"{t['m']} {t['n']} {t['k']} {t['length']} "
                    f"{t['num_bytes']} {t['aux_bytes']} "
                    f"{t['acc']} {t['trans_b']} {t['rshift']} {t['init_state']} "
                    f"{deps_s}\n"
                )


def write_int16_bin(path: str, values) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(values)}h", *values))
