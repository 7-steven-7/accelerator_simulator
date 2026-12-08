import argparse
import os
import sys

# Allow importing Python frontend mappers from <repo>/workloads/
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import m5
import m5.objects as m5_objects
from m5.objects import (
    AddrRange,
    MemCtrl,
    NoncoherentXBar,
    Root,
    SrcClockDomain,
    System,
    VoltageDomain,
)
from m5.objects.Accelerator import (
    Controller,
    DMA,
    MXU,
    SharedSRAM,
    VectorUnit,
    WorkloadDriver,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="gem5 Pure-Digital AI Accelerator Simulator"
    )
    # System & Off-Chip Memory
    parser.add_argument("--clock", default="1GHz", help="Accelerator clock frequency")
    parser.add_argument(
        "--dram-class",
        default="DDR4_2400_16x4",
        help="gem5 DRAM interface class (e.g. DDR4_2400_16x4, DDR5_6400_4x8, HBM_2000_4H_1x64)",
    )
    parser.add_argument("--dram-size", default="1GiB", help="Off-chip DRAM size")

    # Compute Array (MXU + VectorUnit)
    parser.add_argument("--num-mxus", type=int, default=4, help="Number of MXU instances")
    parser.add_argument("--array-size", type=int, default=16, help="MXU systolic array dimension (N x N)")
    parser.add_argument("--vec-lanes", type=int, default=16, help="VectorUnit SIMD lanes")
    parser.add_argument("--burst-size", type=int, default=64, help="Memory burst packet size (bytes)")
    parser.add_argument("--dma-inflight", type=int, default=16, help="DMA max concurrent in-flight bursts")
    parser.add_argument("--unit-inflight", type=int, default=8, help="MXU / VectorUnit max in-flight bursts")

    # On-Chip Interconnect & Multi-Bank SharedSRAM
    parser.add_argument("--xbar-width", type=int, default=64, help="NoncoherentXBar width (bytes/cycle)")
    parser.add_argument("--sram-size", default="2MiB", help="On-chip SharedSRAM capacity")
    parser.add_argument("--num-banks", type=int, default=16, help="SharedSRAM bank count")
    parser.add_argument("--sram-read-lat", type=int, default=2, help="SharedSRAM read latency (cycles)")
    parser.add_argument("--sram-write-lat", type=int, default=2, help="SharedSRAM write latency (cycles)")
    parser.add_argument("--sram-cycle-time", type=int, default=4, help="SharedSRAM per-bank recovery interval (cycles)")
    parser.add_argument("--port-type", choices=["1RW", "1R1W"], default="1RW", help="SRAM bank port model")
    parser.add_argument(
        "--mapping",
        choices=["interleaved", "block", "xor"],
        default="interleaved",
        help="SharedSRAM address-to-bank mapping policy",
    )

    # Scheduling & Workload Selection
    parser.add_argument(
        "--schedule-mode",
        choices=["serial", "scoreboard"],
        default="scoreboard",
        help="Controller dispatch policy: serial or scoreboard",
    )
    parser.add_argument(
        "--workload",
        choices=["gemm", "conv2d", "flash_attn", "naive_attn", "external"],
        default="gemm",
        help="Workload to execute: gemm (built-in), conv2d, flash_attn, naive_attn, or external (.ntask)",
    )

    # Built-in GEMM options
    parser.add_argument(
        "--vector-op",
        choices=["act", "norm", "reduct"],
        default="act",
        help="Post-GEMM vector op (gemm mode): act (ReLU), norm, or reduct",
    )
    parser.add_argument("--num-tiles", type=int, default=4, help="Number of tiles (gemm mode)")
    parser.add_argument("--tile-m", type=int, default=64, help="Tile M dimension (gemm/conv2d)")
    parser.add_argument("--tile-n", type=int, default=64, help="Tile N dimension (gemm/conv2d)")
    parser.add_argument("--tile-k", type=int, default=64, help="Tile K dimension (gemm/conv2d)")
    parser.add_argument(
        "--no-double-buffer",
        action="store_true",
        help="Disable multi-slot / ping-pong buffering in SharedSRAM",
    )
    parser.add_argument(
        "--preload-all",
        action="store_true",
        help="Preload all tile inputs into SharedSRAM before compute (gemm mode)",
    )

    # Conv2D options
    parser.add_argument("--conv-h", type=int, default=16, help="Conv2D input height")
    parser.add_argument("--conv-w", type=int, default=16, help="Conv2D input width")
    parser.add_argument("--conv-ic", type=int, default=32, help="Conv2D input channels")
    parser.add_argument("--conv-oc", type=int, default=32, help="Conv2D output channels")
    parser.add_argument("--conv-kh", type=int, default=3, help="Conv2D kernel height")
    parser.add_argument("--conv-kw", type=int, default=3, help="Conv2D kernel width")
    parser.add_argument("--conv-stride", type=int, default=1, help="Conv2D stride")
    parser.add_argument("--conv-pad", type=int, default=1, help="Conv2D padding")
    parser.add_argument("--conv-tm", type=int, default=32, help="Conv2D output M tile size")
    parser.add_argument("--conv-tn", type=int, default=32, help="Conv2D output N tile size")
    parser.add_argument("--conv-tk", type=int, default=64, help="Conv2D reduction K tile size")
    parser.add_argument("--conv-rshift", type=int, default=3, help="Conv2D fixed-point right shift")
    parser.add_argument("--conv-no-relu", action="store_true", help="Disable post-Conv2D ReLU")
    parser.add_argument("--sram-slots", type=int, default=4, help="Concurrent on-chip SRAM tile slots")

    # Attention (FlashAttention / Naive Attention) options
    parser.add_argument("--seq-len", type=int, default=128, help="Attention sequence length N")
    parser.add_argument("--head-dim", type=int, default=64, help="Attention head dimension d")
    parser.add_argument("--attn-br", type=int, default=32, help="Attention Q block rows Br")
    parser.add_argument("--attn-bc", type=int, default=32, help="FlashAttention K/V block cols Bc")
    parser.add_argument(
        "--attn-rshift-qk",
        type=int,
        default=-1,
        help="Fixed-point right shift for Q*K^T (-1 = auto ~log2(sqrt(d)))",
    )

    # Direct external .ntask program options
    parser.add_argument("--program-file", default="", help="Path to external .ntask file")
    parser.add_argument("--dram-init-file", default="", help="Path to external dram_init.bin")
    parser.add_argument("--golden-file", default="", help="Path to external golden.bin")
    parser.add_argument("--verify-dram-addr", type=lambda x: int(x, 0), default=0, help="Output DRAM addr")
    parser.add_argument("--verify-bytes", type=int, default=0, help="Output verification byte size")
    return parser.parse_args()


def main():
    args = parse_args()

    # 0. Compile Python operator workload into OUT_DIR if requested
    out_dir = m5.options.outdir
    ext_meta = None
    if args.workload == "conv2d":
        from workloads.conv2d_mapper import compile_conv2d

        ext_meta = compile_conv2d(
            out_dir=out_dir,
            in_h=args.conv_h,
            in_w=args.conv_w,
            in_c=args.conv_ic,
            out_c=args.conv_oc,
            k_h=args.conv_kh,
            k_w=args.conv_kw,
            stride=args.conv_stride,
            pad=args.conv_pad,
            tm=args.conv_tm,
            tn=args.conv_tn,
            tk=args.conv_tk,
            rshift=args.conv_rshift,
            relu=not args.conv_no_relu,
            num_slots=1 if args.no_double_buffer else args.sram_slots,
            double_buf_k=not args.no_double_buffer,
            sram_base=0x80000000,
        )
    elif args.workload == "flash_attn":
        from workloads.attention_mapper import compile_flash_attention

        ext_meta = compile_flash_attention(
            out_dir=out_dir,
            seq_len=args.seq_len,
            head_dim=args.head_dim,
            br=args.attn_br,
            bc=args.attn_bc,
            rshift_qk=args.attn_rshift_qk,
            num_q_slots=1 if args.no_double_buffer else args.sram_slots,
            double_buf_kv=not args.no_double_buffer,
            sram_base=0x80000000,
        )
    elif args.workload == "naive_attn":
        from workloads.attention_mapper import compile_naive_attention

        ext_meta = compile_naive_attention(
            out_dir=out_dir,
            seq_len=args.seq_len,
            head_dim=args.head_dim,
            br=args.attn_br,
            rshift_qk=args.attn_rshift_qk,
            num_slots=1 if args.no_double_buffer else min(args.sram_slots, 2),
            sram_base=0x80000000,
        )
    elif args.workload == "external":
        if not args.program_file:
            raise ValueError("--program-file is required when --workload=external")
        ext_meta = {
            "program_file": args.program_file,
            "dram_init_file": args.dram_init_file,
            "dram_init_addr": 0x0,
            "golden_file": args.golden_file,
            "verify_dram_addr": args.verify_dram_addr,
            "verify_bytes": args.verify_bytes,
            "summary": f"external({args.program_file})",
        }

    # 1. Global system, clock domain, timing mode, and non-overlapping address map
    system = System()
    system.clk_domain = SrcClockDomain(
        clock=args.clock,
        voltage_domain=VoltageDomain(voltage="1.0V"),
    )
    system.mem_mode = "timing"

    ddr_range = AddrRange(start=0x00000000, size=args.dram_size)
    sram_range = AddrRange(start=0x80000000, size=args.sram_size)
    system.mem_ranges = [ddr_range, sram_range]

    # 2. Off-chip main memory (MemCtrl + selectable gem5 DRAM device)
    dram_cls = getattr(m5_objects, args.dram_class, None)
    if dram_cls is None:
        raise ValueError(f"Unknown gem5 DRAM class: {args.dram_class}")
    system.mem_ctrl = MemCtrl()
    system.mem_ctrl.dram = dram_cls(range=ddr_range)

    # 3. On-chip interconnect & multi-bank SharedSRAM
    system.sram_xbar = NoncoherentXBar(
        width=args.xbar_width,
        frontend_latency=1,
        forward_latency=1,
        response_latency=1,
    )
    system.shared_sram = SharedSRAM(
        range=sram_range,
        num_banks=args.num_banks,
        bank_width=args.burst_size,
        read_latency=args.sram_read_lat,
        write_latency=args.sram_write_lat,
        cycle_time=args.sram_cycle_time,
        port_type=args.port_type,
        mapping_policy=args.mapping,
    )

    # 4. Accelerator compute, DMA, and controller components
    system.mxus = [
        MXU(
            mxu_id=i,
            array_rows=args.array_size,
            array_cols=args.array_size,
            burst_size=args.burst_size,
            max_inflight=args.unit_inflight,
            elem_bytes=2,
            functional_compute=True,
        )
        for i in range(args.num_mxus)
    ]
    system.vector_unit = VectorUnit(
        vec_lanes=args.vec_lanes,
        burst_size=args.burst_size,
        max_inflight=args.unit_inflight,
        elem_bytes=2,
        functional_compute=True,
    )
    system.dma = DMA(
        burst_size=args.burst_size,
        max_inflight=args.dma_inflight,
    )
    system.controller = Controller(
        mxus=system.mxus,
        vector_unit=system.vector_unit,
        dma=system.dma,
        issue_latency=1,
        schedule_mode=args.schedule_mode,
    )

    # 5. Host workload driver & numerical verifier
    driver_kwargs = dict(
        controller=system.controller,
        start_delay="10ns",
        sram_base_addr=0x80000000,
        num_tiles=args.num_tiles,
        tile_m=args.tile_m,
        tile_n=args.tile_n,
        tile_k=args.tile_k,
        vector_op=args.vector_op,
        use_double_buffer=not args.no_double_buffer,
        preload_all=args.preload_all,
    )
    if ext_meta is not None:
        driver_kwargs.update(
            program_file=ext_meta["program_file"],
            dram_init_file=ext_meta["dram_init_file"],
            dram_init_addr=ext_meta["dram_init_addr"],
            golden_file=ext_meta["golden_file"],
            verify_dram_addr=ext_meta["verify_dram_addr"],
            verify_bytes=ext_meta["verify_bytes"],
        )
    system.driver = WorkloadDriver(**driver_kwargs)

    # 6. Port wiring (RequestPort <-> ResponsePort)
    system.dma.mem_port = system.mem_ctrl.port
    system.dma.sram_port = system.sram_xbar.cpu_side_ports
    for mxu in system.mxus:
        mxu.sram_port = system.sram_xbar.cpu_side_ports
    system.vector_unit.sram_port = system.sram_xbar.cpu_side_ports
    system.sram_xbar.mem_side_ports = system.shared_sram.port

    root = Root(full_system=False, system=system)
    m5.instantiate()

    wl_desc = (
        ext_meta["summary"]
        if ext_meta is not None
        else f"gemm({args.num_tiles}x[{args.tile_m}x{args.tile_n}x{args.tile_k}], vec={args.vector_op})"
    )
    print(
        f"=== Starting Accelerator Simulation "
        f"(workload={wl_desc}, mode={args.schedule_mode}, "
        f"mxus={args.num_mxus}x[{args.array_size}x{args.array_size}], "
        f"sram={args.num_banks}B/{args.mapping}/c={args.sram_cycle_time}, "
        f"dram={args.dram_class}) ==="
    )
    exit_event = m5.simulate()
    print(
        f"=== Exiting @ tick {m5.curTick()} because {exit_event.getCause()} ==="
    )


if __name__ == "__main__" or __name__ == "__m5_main__":
    main()
