"""
digitalify — QONNX-to-VHDL synthesis library.

Translates quantised neural networks expressed in QONNX (as exported by
Brevitas ``export_qonnx``, converted from QKeras, or built by hand) into
fully synthesisable, bit-exact structural VHDL.

Quick start
-----------
>>> import digitalify
>>> files  = digitalify.convert("model.onnx", output_dir="vhdl_out/")
>>> check  = digitalify.verify("model.onnx")      # integer model vs QONNX
>>> sim    = digitalify.simulate("model.onnx")    # VHDL vs integer model (GHDL)
>>> print(check.summary(), sim.summary(), sep="\\n")

From a target instead of hand-picked knobs (in Jupyter):

>>> ui = digitalify.interface("model.onnx", device="kv260", fps=20_000)
>>> ui            # editor: knobs per stage, estimates, Build / Simulate / Save
>>> files = digitalify.convert("model.onnx", plan=ui.plan)

Or from a resource budget: the fastest plan whose estimated LUT / FF / DSP /
BRAM fit (``digitalify.plan(model, device="xc7a35t", budget=0.5)``).
"""

from __future__ import annotations

from digitalify._version import get_version

__version__ = get_version()

from digitalify.backend.vhdl.generator import VHDLGenerator
from digitalify.device import Device, get_device, list_devices
from digitalify.exceptions import (
    QONNXImportError,
    UnsupportedOperatorError,
    VHDLGenerationError,
)
from digitalify.frontend.qonnx_importer import from_qonnx, load_qonnx
from digitalify.ir import IntType, IRGraph, IRNode
from digitalify.planner import Plan, load_plan
from digitalify.planner import make_plan as plan
from digitalify.notebook import interface
from digitalify.verify import VerificationResult, verify


def _import(model, name, plan):
    """IRGraph of *model*, imported with the plan's thresholds choices."""
    if isinstance(model, IRGraph):
        return model
    if plan is None:
        return from_qonnx(model, name=name)
    return from_qonnx(model, name=name, thresholds=load_plan(plan).thresholds_map())


def convert(model, output_dir: str | None = None, name: str | None = None,
            pipeline=None, folding=None, plan=None, device=None, memory=None) -> dict[str, str]:
    """
    High-level entry point: QONNX → IR → VHDL.

    Parameters
    ----------
    model : str | os.PathLike | onnx.ModelProto | qonnx ModelWrapper | IRGraph
        The quantised network (or an already imported IRGraph).
    output_dir : str or None
        If given, the VHDL files are also written to this directory.
    name : str or None
        Prefix for the VHDL entities (defaults to the ONNX graph name).
    pipeline : bool | str | iterable of str, optional
        Extra registers inside every linear layer: ``"products"`` (after
        the products), ``"tree"`` / ``"tree:K"`` (inside the adder tree,
        every level / every K levels), ``"acc"`` (after the adder tree +
        bias), ``"mult"`` (after the requantisation product, or the threshold
        comparisons), ``"round"`` (after the rounding decision: floor, round-up
        bit and saturation flags), and inside pool stages ``"pool"`` (halfway
        through the max / sum tree over the window); ``True`` for
        all of them.  Default: none (one register per layer).  Each
        register adds one clock of latency and shortens the critical path.
    folding : dict, optional
        ``{linear_stage_name: (PE, SIMD)}``: compute that stage with
        ``PE·SIMD`` multipliers over ``(out/PE)·(in/SIMD)`` clocks per beat
        instead of fully in parallel.  Stage names are in ``ir.summary()``.
        ``pipeline`` applies to folded stages too (``"products"`` also
        registers the weight-ROM output).
    memory : dict, optional
        ``{linear_stage_name: "lut" | "bram"}``: where a folded stage keeps
        its weights.  ``"lut"`` (default) is a distributed ROM; ``"bram"`` is
        block RAM, read through two registers (two more clocks of latency).
    plan : Plan | path, optional
        Per-stage knobs from :func:`plan` (or a plan file saved from it,
        possibly edited): folding, pipeline and thresholds of every stage.
        Excludes ``pipeline``, ``folding``, ``memory`` and ``device``.
    device : str | Device, optional
        Target device (part, board or family, see :func:`get_device`); it
        sets how many registers ``pipeline=True`` puts on wide products.
        Default ``xc7a200t``.

    Returns
    -------
    dict[str, str]
        ``{filename: vhdl_source}``; the top level is ``<name>_top.vhd``.
    """
    plan = load_plan(plan) if plan is not None else None
    ir = _import(model, name, plan)
    files = VHDLGenerator(pipeline, folding, device, plan, memory).generate(ir)

    if output_dir is not None:
        import os
        os.makedirs(output_dir, exist_ok=True)
        for fname, content in files.items():
            with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as fh:
                fh.write(content)
    return files


def _timeout(ir, plan, folding, n_vectors, inputs) -> int:
    """Testbench timeout: the beats at a generous rate plus every inference
    at the slowest stage's clocks (fully folded where the folding is not
    known), so that slow stages (attention, layer norm, folded linears)
    finish."""
    from digitalify.planner import FOLDABLE, _stage_clocks
    n = len(inputs) if inputs is not None else n_vectors
    worst = 1
    for node in ir.nodes:
        fold = None
        if node.op_type in FOLDABLE:
            fold = plan.fold_of(node.name) if plan is not None and node.name in plan.nodes else                 ((1, 1) if folding is not None else None)
        worst = max(worst, _stage_clocks(node, fold))
    return 200 * n * (ir.in_pixels + ir.out_pixels) + 100_000 + 3 * (n + 2) * worst


def simulate(
    model,
    n_vectors: int = 16,
    seed: int = 42,
    ghdl_path: str | None = None,
    work_dir: str | None = None,
    keep_work_dir: bool = False,
    vcd: bool = False,
    name: str | None = None,
    pipeline=None,
    folding=None,
    backpressure: bool = True,
    inputs=None,
    plan=None,
    device=None,
    memory=None,
):
    """
    QONNX → VHDL → self-checking testbench → GHDL simulation.

    The testbench compares the VHDL against the bit-exact integer reference
    model; use :func:`verify` to compare that reference with the original
    QONNX model.  ``pipeline``, ``folding``, ``memory``, ``plan`` and ``device`` have the
    same meaning as in :func:`convert`.  With ``backpressure`` (default) the testbench throttles
    ``in_valid`` and ``out_ready`` pseudo-randomly; with False the reported
    cycle count measures full throughput.  ``inputs`` (integer, stream
    order, e.g. ``ir.quantize_input(images)``) replaces the generated test
    vectors.
    Requires GHDL ≥ 3.0 (on PATH, in ``DIGITALIFY_GHDL``, or passed as
    ``ghdl_path``).

    Returns
    -------
    GHDLResult
        ``passed``, ``n_passed``, ``n_failed``, ``log``, ``vcd_path``,
        ``work_dir``, ``cycles``, ``first_output``; ``.summary()`` gives a
        one-line status.
    """
    from pathlib import Path

    from digitalify.testing.ghdl_runner import run_ghdl
    from digitalify.testing.tb_generator import generate_testbench

    plan = load_plan(plan) if plan is not None else None
    ir = _import(model, name, plan)
    vhdl_files = VHDLGenerator(pipeline, folding, device, plan, memory).generate(ir)
    tb_filename, tb_source = generate_testbench(ir, n_vectors=n_vectors, seed=seed,
                                                backpressure=backpressure, inputs=inputs,
                                                timeout_cycles=_timeout(ir, plan, folding, n_vectors, inputs))

    return run_ghdl(
        vhdl_files=vhdl_files,
        tb_filename=tb_filename,
        tb_source=tb_source,
        tb_entity=f"tb_{ir.name}",
        ghdl_path=ghdl_path,
        work_dir=Path(work_dir) if work_dir else None,
        keep_work_dir=keep_work_dir,
        vcd=vcd,
    )


__all__ = [
    "__version__",
    "convert",
    "plan",
    "interface",
    "Plan",
    "load_plan",
    "Device",
    "get_device",
    "list_devices",
    "simulate",
    "verify",
    "from_qonnx",
    "load_qonnx",
    "VHDLGenerator",
    "IRGraph",
    "IRNode",
    "IntType",
    "VerificationResult",
    "UnsupportedOperatorError",
    "QONNXImportError",
    "VHDLGenerationError",
]
