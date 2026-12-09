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
    sram_port = RequestPort("Request port to on-chip NoncoherentXBar / SRAM")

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
    """Vector / Non-linear Processing Unit (Act / Norm / Reduct / Softmax)."""

    type = "VectorUnit"
    cxx_header = "accel/vector/vector_unit.hh"
    cxx_class = "gem5::accel::VectorUnit"

    system = Param.System(Parent.any, "System this VectorUnit belongs to")
    sram_port = RequestPort("Request port to on-chip NoncoherentXBar / SRAM")

    vec_lanes = Param.Unsigned(16, "Number of parallel vector lanes")
    act_latency = Param.Cycles(4, "Base pipeline latency for Act / Scale Unit")
    norm_latency = Param.Cycles(12, "Base pipeline latency for Norm / Softmax Unit")
    reduct_latency = Param.Cycles(8, "Base pipeline latency for Reduct Unit")
    burst_size = Param.Unsigned(64, "SRAM access burst size in bytes")
    max_inflight = Param.Unsigned(8, "Maximum concurrent in-flight SRAM requests")
    elem_bytes = Param.Unsigned(2, "Bytes per vector element (2 = INT16)")
    functional_compute = Param.Bool(
        True, "Perform real INT16 vector/softmax operations on SRAM data"
    )


class DMA(ClockedObject):
    """Dual-port burst-pipelined DMA engine bridging off-chip DRAM and on-chip SRAM."""

    type = "DMA"
    cxx_header = "accel/dma/dma.hh"
    cxx_class = "gem5::accel::DMA"

    system = Param.System(Parent.any, "System this DMA belongs to")
    mem_port = RequestPort("Request port to off-chip MemCtrl / DRAM")
    sram_port = RequestPort("Request port to on-chip NoncoherentXBar / SRAM")

    burst_size = Param.Unsigned(64, "Bytes per DMA burst packet")
    max_inflight = Param.Unsigned(16, "Maximum concurrent in-flight bursts")


class SRAM(AbstractMemory):
    """Single-bank on-chip Scratchpad SRAM macro.

    Models a single physical SRAM bank with configurable access latency, cycle
    time, and port model ('1RW' or '1R1W'). Multi-bank scratchpad topologies
    are composed in the Python system configuration by instantiating multiple
    single-bank SRAM objects with interleaved, XOR-masked, or block-partitioned
    AddrRanges connected to separate NoncoherentXBar mem_side_ports.
    """

    type = "SRAM"
    cxx_header = "accel/sram/sram.hh"
    cxx_class = "gem5::accel::SRAM"

    port = ResponsePort("Response port connected to on-chip NoncoherentXBar")

    read_latency = Param.Cycles(2, "SRAM read access latency in cycles")
    write_latency = Param.Cycles(2, "SRAM write access latency in cycles")
    cycle_time = Param.Cycles(
        4, "Minimum cycles between consecutive accesses to this SRAM bank"
    )

    port_type = Param.String(
        "1RW", "Bank port model: '1RW' (shared R/W) or '1R1W' (separate R/W)"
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
    """Host-side stimulus generator / generic .ntask program loader & verifier."""

    type = "WorkloadDriver"
    cxx_header = "accel/driver/workload_driver.hh"
    cxx_class = "gem5::accel::WorkloadDriver"

    controller = Param.Controller("Target Controller")
    start_delay = Param.Latency("10ns", "Delay before launching workload")

    sram_base_addr = Param.Addr(
        0x80000000, "Base physical address of on-chip SRAM"
    )
    num_tiles = Param.Unsigned(4, "Number of matrix tiles (built-in GEMM mode)")
    tile_m = Param.Unsigned(64, "Tile matrix M dimension (built-in GEMM mode)")
    tile_n = Param.Unsigned(64, "Tile matrix N dimension (built-in GEMM mode)")
    tile_k = Param.Unsigned(64, "Tile matrix K dimension (built-in GEMM mode)")
    vector_op = Param.String(
        "act", "Post-GEMM vector op (built-in mode): 'act', 'norm', or 'reduct'"
    )
    use_double_buffer = Param.Bool(
        True, "Enable multi-slot ping-pong buffering (built-in GEMM mode)"
    )
    preload_all = Param.Bool(
        False, "Preload all tiles into on-chip SRAM before compute (built-in mode)"
    )

    # Generic external program mode (.ntask + binary DRAM init & golden output)
    program_file = Param.String(
        "", "Path to compiled .ntask program file (empty uses built-in GEMM)"
    )
    dram_init_file = Param.String(
        "", "Path to raw DRAM initialization image for external program mode"
    )
    dram_init_addr = Param.Addr(
        0x0, "Base physical DRAM address where dram_init_file is loaded"
    )
    golden_file = Param.String(
        "", "Path to expected INT16 golden output binary for verification"
    )
    verify_dram_addr = Param.Addr(
        0x0, "Base physical DRAM address of output tensor to verify"
    )
    verify_bytes = Param.Unsigned(
        0, "Byte size of output tensor to verify in external program mode"
    )
