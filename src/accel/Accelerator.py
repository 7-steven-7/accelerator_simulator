# ==============================================================================
# Accelerator SimObject Definitions (Python <-> C++ Parameter & Port Schema)
# ==============================================================================

from m5.objects.AbstractMemory import AbstractMemory  # pyright: ignore[reportMissingImports]
from m5.objects.ClockedObject import ClockedObject
from m5.params import Param, RequestPort, ResponsePort, VectorParam
from m5.proxy import Parent
from m5.SimObject import SimObject


class MXU(ClockedObject):
    """Systolic Matrix Execution Unit attached to on-chip NoncoherentXBar."""

    type = "MXU"
    cxx_header = "accel/mxu/mxu.hh"
    cxx_class = "gem5::accel::MXU"

    system = Param.System(Parent.any, "System this MXU belongs to")
    sram_port = RequestPort("Request port to on-chip NoncoherentXBar / SharedSRAM")

    mxu_id = Param.Unsigned(0, "Identifier of this MXU instance")
    array_rows = Param.Unsigned(16, "Systolic array rows")
    array_cols = Param.Unsigned(16, "Systolic array columns")
    default_latency = Param.Cycles(
        32, "Fallback compute latency when M/N/K are unspecified"
    )
    burst_size = Param.Unsigned(64, "SRAM access burst size in bytes")
    max_inflight = Param.Unsigned(8, "Maximum concurrent in-flight SRAM requests")
    elem_bytes = Param.Unsigned(2, "Bytes per matrix element (2 = INT16)")
    functional_compute = Param.Bool(
        True, "Perform real INT16 GEMM on SRAM tile data for bit-exact checks"
    )


class VectorUnit(ClockedObject):
    """Vector / Non-linear Processing Unit (Act / Norm / Reduct)."""

    type = "VectorUnit"
    cxx_header = "accel/vector/vector_unit.hh"
    cxx_class = "gem5::accel::VectorUnit"

    system = Param.System(Parent.any, "System this VectorUnit belongs to")
    sram_port = RequestPort("Request port to on-chip NoncoherentXBar / SharedSRAM")

    vec_lanes = Param.Unsigned(16, "Number of parallel vector lanes")
    act_latency = Param.Cycles(4, "Base pipeline latency for Act Unit")
    norm_latency = Param.Cycles(12, "Base pipeline latency for Norm Unit")
    reduct_latency = Param.Cycles(8, "Base pipeline latency for Reduct Unit")
    burst_size = Param.Unsigned(64, "SRAM access burst size in bytes")
    max_inflight = Param.Unsigned(8, "Maximum concurrent in-flight SRAM requests")
    elem_bytes = Param.Unsigned(2, "Bytes per vector element (2 = INT16)")
    functional_compute = Param.Bool(
        True, "Perform real INT16 Act/Norm/Reduct on SRAM vector data"
    )


class DMA(ClockedObject):
    """Dual-port burst-pipelined DMA engine bridging off-chip DRAM and on-chip SRAM."""

    type = "DMA"
    cxx_header = "accel/dma/dma.hh"
    cxx_class = "gem5::accel::DMA"

    system = Param.System(Parent.any, "System this DMA belongs to")
    mem_port = RequestPort("Request port to off-chip MemCtrl / DRAM")
    sram_port = RequestPort("Request port to on-chip NoncoherentXBar / SharedSRAM")

    burst_size = Param.Unsigned(64, "Bytes per DMA burst packet")
    max_inflight = Param.Unsigned(16, "Maximum concurrent in-flight bursts")


class SharedSRAM(AbstractMemory):
    """Multi-bank on-chip Scratchpad SRAM with configurable mapping and bank conflicts."""

    type = "SharedSRAM"
    cxx_header = "accel/sram/shared_sram.hh"
    cxx_class = "gem5::accel::SharedSRAM"

    port = ResponsePort("Response port connected to on-chip NoncoherentXBar")

    num_banks = Param.Unsigned(16, "Number of independent SRAM banks")
    bank_width = Param.Unsigned(64, "Bank interleaving granularity in bytes")

    read_latency = Param.Cycles(2, "SRAM read access latency in cycles")
    write_latency = Param.Cycles(2, "SRAM write access latency in cycles")
    cycle_time = Param.Cycles(
        4, "Minimum cycles between consecutive accesses to the same bank"
    )

    port_type = Param.String(
        "1RW", "Bank port model: '1RW' (shared R/W) or '1R1W' (separate R/W)"
    )
    mapping_policy = Param.String(
        "interleaved",
        "Bank mapping policy: 'interleaved', 'block', or 'xor'",
    )


class Controller(ClockedObject):
    """Top-level hardware scheduler supporting serial and Scoreboard parallel issue."""

    type = "Controller"
    cxx_header = "accel/controller/controller.hh"
    cxx_class = "gem5::accel::Controller"

    mxus = VectorParam.MXU("List of MXU instances controlled by Controller")
    vector_unit = Param.VectorUnit("Vector Unit controlled by Controller")
    dma = Param.DMA("DMA engine controlled by Controller")
    issue_latency = Param.Cycles(1, "Control dispatch latency in cycles")
    schedule_mode = Param.String(
        "scoreboard", "Scheduling mode: 'serial' or 'scoreboard'"
    )


class WorkloadDriver(SimObject):
    """Host-side stimulus generator and bit-exact numerical verifier."""

    type = "WorkloadDriver"
    cxx_header = "accel/driver/workload_driver.hh"
    cxx_class = "gem5::accel::WorkloadDriver"

    controller = Param.Controller("Target Controller")
    start_delay = Param.Latency("10ns", "Delay before launching workload")

    sram_base_addr = Param.Addr(
        0x80000000, "Base physical address of on-chip SharedSRAM"
    )
    num_tiles = Param.Unsigned(4, "Number of matrix tiles to execute")
    tile_m = Param.Unsigned(64, "Tile matrix M dimension")
    tile_n = Param.Unsigned(64, "Tile matrix N dimension")
    tile_k = Param.Unsigned(64, "Tile matrix K dimension")
    vector_op = Param.String(
        "act", "Post-GEMM vector operation: 'act' (ReLU), 'norm', or 'reduct'"
    )
    use_double_buffer = Param.Bool(
        True, "Enable multi-slot ping-pong buffering in SharedSRAM"
    )
    preload_all = Param.Bool(
        False, "Preload all tile inputs into SharedSRAM before launching compute"
    )
