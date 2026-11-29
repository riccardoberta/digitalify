"""
Command line: ``python -m digitalify <command>`` (or ``digitalify <command>``).

    digitalify plan  model.onnx --device kv260 --fps 20000 -o plan.json
    digitalify build model.onnx --plan plan.json -o vhdl_out/
    digitalify devices

``plan`` chooses the knobs of every stage for a device and a throughput
target and writes them to an editable JSON / YAML file; ``--keep`` re-plans
around the knobs changed by hand in an earlier plan.  ``build`` writes the
VHDL (with a plan, or fully parallel without one).
"""

from __future__ import annotations

import argparse
import sys


def _plan(args) -> int:
    import digitalify

    p = digitalify.plan(args.model, device=args.device, fps=args.fps, clock_mhz=args.clock,
                        keep=args.keep, name=args.name)
    print(p.summary())
    if args.output:
        p.save(args.output)
        print(f"\nPlan written to {args.output}")
    return 0


def _build(args) -> int:
    import digitalify

    plan = digitalify.load_plan(args.plan) if args.plan else None
    files = digitalify.convert(args.model, output_dir=args.output, name=args.name, plan=plan,
                               device=None if plan else args.device)
    if plan is not None:
        print(plan.summary() + "\n")
    print(f"{len(files)} VHDL files written to {args.output} (top level: "
          f"{next(f for f in files if f.endswith('_top.vhd'))})")
    return 0


def _devices(args) -> int:
    from digitalify.device import BOARDS, DEVICES

    for name, dev in DEVICES.items():
        print(dev)
    print("\nBoards: " + ", ".join(f"{b} ({p})" for b, p in BOARDS.items()))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="digitalify", description="QONNX to bit-exact streaming VHDL.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="choose the knobs of every stage from a target")
    p.add_argument("model", help="QONNX model (.onnx)")
    p.add_argument("--device", default=None, help="part, board or family (default xc7a200t)")
    p.add_argument("--fps", type=float, default=None,
                   help="target inferences per second (default: maximum throughput)")
    p.add_argument("--clock", type=float, default=None, help="clock in MHz (default: device nominal)")
    p.add_argument("--keep", default=None, help="edited plan whose changed knobs are kept")
    p.add_argument("--name", default=None, help="entity prefix (default: ONNX graph name)")
    p.add_argument("-o", "--output", default=None, help="plan file to write (.json, .yaml)")
    p.set_defaults(func=_plan)

    b = sub.add_parser("build", help="write the VHDL")
    b.add_argument("model", help="QONNX model (.onnx)")
    b.add_argument("--plan", default=None, help="plan file (default: fully parallel, no pipeline)")
    b.add_argument("--device", default=None, help="device, when building without a plan")
    b.add_argument("--name", default=None, help="entity prefix (default: ONNX graph name)")
    b.add_argument("-o", "--output", default="vhdl_out", help="output directory (default vhdl_out)")
    b.set_defaults(func=_build)

    d = sub.add_parser("devices", help="list the known device profiles and boards")
    d.set_defaults(func=_devices)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
