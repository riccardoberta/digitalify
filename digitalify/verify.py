"""
End-to-end numerical check: integer hardware model vs. QONNX execution.

The VHDL testbench proves that the generated hardware matches the integer
reference model.  This module proves that the reference model matches the
*original* QONNX model, executed by ``qonnx.core.onnx_exec`` in floating
point.  Together they guarantee  hardware ≡ QONNX model.

Models with Softmax or LayerNormalization are executed in float64: their
stages compute the real-valued result, correctly rounded except within a
tiny distance of a rounding boundary (see ``docs/dataflow_design.md``), and
float32 decides values near those boundaries by its own rounding errors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

from digitalify.frontend.qonnx_importer import from_qonnx, load_qonnx
from digitalify.ir.graph import IRGraph
from digitalify.testing.reference import generate_test_vectors, run_reference


@dataclass
class VerificationResult:
    """
    Attributes
    ----------
    n_vectors : int
    n_mismatch : int
        Output vectors with at least one element differing by more than the
        tolerance.
    max_error_lsb : float
        Largest |QONNX − reference| over all elements, in output LSBs.
    requant_exact : bool
        All requantisation factors are represented exactly (power-of-two
        scale ratios).  When False, rare ±1 LSB differences near rounding
        ties are expected.
    bias_exact : bool
        All biases are exact multiples of the accumulator scale.
    inputs, reference, golden : np.ndarray
        Integer inputs, reference outputs and QONNX outputs (in LSBs).
    """

    n_vectors: int
    n_mismatch: int
    max_error_lsb: float
    requant_exact: bool
    bias_exact: bool
    inputs: np.ndarray
    reference: np.ndarray
    golden: np.ndarray

    @property
    def passed(self) -> bool:
        return self.n_mismatch == 0

    def summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        notes = []
        if not self.requant_exact:
            notes.append("approximate requantisation")
        if not self.bias_exact:
            notes.append("rounded bias")
        note = f"  ({', '.join(notes)})" if notes else ""
        return (f"[{status}]  {self.n_vectors - self.n_mismatch}/{self.n_vectors} vectors match "
                f"QONNX, max error {self.max_error_lsb:.3g} LSB{note}")


#: Ops whose real-valued result float32 approximates too coarsely: a model
#: containing one is checked against a float64 execution.
FLOAT64_OPS = {"Softmax", "LayerNormalization"}


def float64_model(mw):
    """A copy of a QONNX model whose float tensors are float64."""
    from qonnx.core.modelwrapper import ModelWrapper

    m = onnx.ModelProto()
    m.CopyFrom(mw.model)
    g = m.graph
    for i, t in enumerate(g.initializer):
        a = numpy_helper.to_array(t)
        if a.dtype == np.float32:
            g.initializer[i].CopyFrom(numpy_helper.from_array(a.astype(np.float64), t.name))
    for v in list(g.input) + list(g.output) + list(g.value_info):
        if v.type.tensor_type.elem_type == TensorProto.FLOAT:
            v.type.tensor_type.elem_type = TensorProto.DOUBLE
    return ModelWrapper(m)


def execute_float64(mw64, inputs: dict, full_context: bool = False) -> dict:
    """Execute a :func:`float64_model` node by node (qonnx custom ops such as
    Quant return float32: their exact values are widened again).  Returns the
    graph outputs, or every tensor with *full_context*."""
    from qonnx.core.onnx_exec import execute_node
    from qonnx.util.basic import get_preferred_qonnx_opset

    ctx = mw64.make_empty_exec_context()
    ctx.update({k: np.asarray(v, dtype=np.float64) for k, v in inputs.items()})
    opsets = {o.domain: o.version for o in mw64.model.opset_import}
    for node in mw64.graph.node:
        for t in node.input:
            if t and getattr(ctx.get(t), "dtype", None) == np.float32:
                ctx[t] = ctx[t].astype(np.float64)
        execute_node(node, ctx, mw64.graph, opsets.get(node.domain, get_preferred_qonnx_opset()))
    return ctx if full_context else {o.name: ctx[o.name] for o in mw64.graph.output}


def verify(
    model,
    ir: IRGraph | None = None,
    n_vectors: int = 64,
    seed: int = 0,
    tolerance_lsb: float = 0.0,
    inputs: np.ndarray | None = None,
    precision: str = "auto",
) -> VerificationResult:
    """
    Compare the integer reference model of *model* with QONNX execution.

    Parameters
    ----------
    model : path | onnx.ModelProto | qonnx ModelWrapper
    ir : IRGraph, optional
        Pre-imported graph (imported from *model* when omitted).
    n_vectors : int
        Number of input vectors (edge cases + random).
    seed : int
        RNG seed.
    tolerance_lsb : float
        Allowed difference in output LSBs (use 1 for models with
        non-power-of-two scales).
    inputs : np.ndarray, optional
        Integer inputs in stream order, shape ``(n, H·W·C)`` (for example
        ``ir.quantize_input(images)``), used instead of generated vectors.
    precision : "auto" | "float32" | "float64"
        Arithmetic of the QONNX execution.  ``"auto"``: float64 when the
        model contains Softmax or LayerNormalization, float32 otherwise.
    """
    from qonnx.core.onnx_exec import execute_onnx

    mw = load_qonnx(model)
    if ir is None:
        ir = from_qonnx(mw)

    if inputs is None:
        inputs, reference = generate_test_vectors(ir, n_vectors=n_vectors, seed=seed)
    else:
        inputs = np.asarray(inputs, dtype=np.int64).reshape(-1, ir.in_size)
        reference = run_reference(ir, inputs)
    in_name = mw.graph.input[0].name
    out_name = mw.graph.output[0].name
    in_shape = mw.get_tensor_shape(in_name)

    if precision == "auto":
        precision = "float64" if any(n.op_type in FLOAT64_OPS for n in mw.graph.node) else "float32"
    if precision not in ("float32", "float64"):
        raise ValueError(f"precision must be 'auto', 'float32' or 'float64', got {precision!r}")
    mw64 = float64_model(mw) if precision == "float64" else None

    golden = np.empty(reference.shape, dtype=np.float64)
    onnx_inputs = ir.stream_to_onnx(inputs, "input")
    for k in range(len(inputs)):
        x = (onnx_inputs[k].astype(np.float64) * ir.input_scale).astype(np.float32).reshape(in_shape)
        if mw64 is None:
            y = execute_onnx(mw, {in_name: x})[out_name]
        else:
            y = execute_float64(mw64, {in_name: x})[out_name]
        y = np.asarray(y, dtype=np.float64)
        golden[k] = ir.onnx_to_stream(y.reshape(1, *ir.output_shape), "output")[0] / ir.output_scale

    err = np.abs(golden - reference)
    # Allow the rounding noise of the execution (a few ulp of the largest
    # value seen on each output) on top of the requested tolerance.  For
    # requantised outputs (|value| < 2^bits) this stays far below half an LSB.
    float_noise = np.abs(golden).max(axis=0, keepdims=True) * (4e-6 if mw64 is None else 1e-12)
    bad = err > tolerance_lsb + 1e-3 + float_noise
    linear = [n for n in ir.nodes if n.op_type == "linear"]
    requants = [n.attrs["requant"] for n in linear if n.attrs["requant"] is not None]
    requants += [n.attrs for n in ir.nodes if n.op_type == "requant"]
    return VerificationResult(
        n_vectors=len(inputs),
        n_mismatch=int(bad.any(axis=1).sum()),
        max_error_lsb=float(err.max()) if err.size else 0.0,
        requant_exact=all(rq["exact"] for rq in requants),
        bias_exact=all(n.attrs.get("bias_exact", True) for n in linear),
        inputs=inputs,
        reference=reference,
        golden=golden,
    )
