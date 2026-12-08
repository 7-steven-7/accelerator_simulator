import argparse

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

    # Scheduling & Workload
    parser.add_argument(
        "--schedule-mode",
        choices=["serial", "scoreboard"],
        default="scoreboard",
        help="Controller dispatch policy: serial or scoreboard",
    )
    parser.add_argument(
        "--vector-op",
        choices=["act", "norm", "reduct"],
        default="act",
        help="Post-GEMM vector operation: act (ReLU), norm, or reduct",
    )
    parser.add_argument("--num-tiles", type=int, default=4, help="Number of tiles")
    parser.add_argument("--tile-m", type=int, default=64, help="Tile M dimension")
    parser.add_argument("--tile-n", type=int, default=64, help="Tile N dimension")
    parser.add_argument("--tile-k", type=int, default=64, help="Tile K dimension")
    parser.add_argument(
        "--no-double-buffer",
        action="store_true",
        help="Disable multi-slot ping-pong buffering in SharedSRAM",
    )
    parser.add_argument(
        "--preload-all",
        action="store_true",
        help="Preload all tile inputs into SharedSRAM before launching compute",
    )
    return parser.parse_args()


def main():
    args = parse_args()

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
    system.driver = WorkloadDriver(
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

    # 6. Port wiring (RequestPort <-> ResponsePort)
    system.dma.mem_port = system.mem_ctrl.port
    system.dma.sram_port = system.sram_xbar.cpu_side_ports
    for mxu in system.mxus:
        mxu.sram_port = system.sram_xbar.cpu_side_ports
    system.vector_unit.sram_port = system.sram_xbar.cpu_side_ports
    system.sram_xbar.mem_side_ports = system.shared_sram.port

    root = Root(full_system=False, system=system)
    m5.instantiate()

    print(
        f"=== Starting Accelerator Simulation "
        f"(mode={args.schedule_mode}, double_buf={not args.no_double_buffer}, "
        f"preload_all={args.preload_all}, mxus={args.num_mxus}x[{args.array_size}x{args.array_size}], "
        f"tiles={args.num_tiles}x[{args.tile_m}x{args.tile_n}x{args.tile_k}], "
        f"vec_op={args.vector_op}, sram={args.num_banks}B/{args.mapping}/c={args.sram_cycle_time}, "
        f"dram={args.dram_class}) ==="
    )
    exit_event = m5.simulate()
    print(
        f"=== Exiting @ tick {m5.curTick()} because {exit_event.getCause()} ==="
    )


if __name__ == "__main__" or __name__ == "__m5_main__":
    main()
