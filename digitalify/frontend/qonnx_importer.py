"""
QONNX → IRGraph importer.

Accepts a QONNX model (file path, ``onnx.ModelProto`` or qonnx
``ModelWrapper``) as exported by Brevitas (``export_qonnx``), converted from
QKeras, or built by hand, and lowers it to a chain of streaming hardware
stages (see ``docs/dataflow_design.md``).

The model is first normalised with ``qonnx.util.cleanup.cleanup_model``
(shape inference, constant folding with Quant nodes preserved, unique names,
batch size 1).  The graph is then visited in topological order from the
single input to the single output; a chain of nodes that fuses into one
stage stops where a tensor feeds several nodes (a branch):

    input ─► Quant                                  network input quantiser
    MatMul | Gemm (Quant(W))                        ┐
    Conv (Quant(W)) → [pad] → [swg] →               ┘ → linear, fused with
        [Add | Sub | Mul | Div by constants | BatchNormalization]...
        [Relu] [Quant]
    MaxPool        → [pad] → swg → pool(max)
    AveragePool    →         swg → pool(sum)        (scale / window)
    GlobalAveragePool → global_pool                 (scale / H·W)
    Pad (constant 0)  → pad
    Slice of the spatial axes, step 1 → crop
    QuantLSTMCell (Brevitas QuantLSTM)            → lstm (sequence (T, C) in,
                                                    hidden states out)
    Gather of one time step of a sequence         → crop
    MatMul on a sequence (T, C)                   → linear, per time step
    multi-head self-attention (Q·K → Softmax → Quant → ·V, see
        digitalify.frontend.attention)            → linear (QKV projection,
                                                    per-channel requant) + attention
    LayerNormalization → Quant                    → layernorm
    ReduceMean over the time axis                 → global_pool (scale / T)
    Transpose that only moves size-1 axes         → nothing (a reshape)
    Flatten / Reshape of an image → flatten (+ weight column permutation)
    Relu                                            → relu
    [Relu] Quant                                    → requant
    any elementwise chain ending in Quant           → lut (table computed by
                                                      executing the chain)
    Add of two tensors [Relu] [Quant]               → add (scales aligned to a
                                                      common unit, requantised)
    Concat of tensors along the channel axis        → concat

Convolutions and pools may be dilated: the ``swg`` window then spans
``(K - 1) · D + 1`` pixels per axis.

A tensor read by several nodes is broadcast to them; every input of an
``add`` / ``concat`` goes through a ``fifo`` stage (inserted at the end,
depth chosen by the plan, see ``digitalify.ir.dag``) so that the branches
can wait for each other.  So do the input of every linear stage on an image
and of every pad (smoothing and border FIFOs).

Tensors are streams: an image ``(C, H, W)`` (or a sequence ``(C, L)``) is
streamed pixel by pixel as ``(H, W, C)``; anything else is one vector beat.

Integer semantics of a linear stage
-----------------------------------
With per-tensor input scale ``s_x``, per-output-channel weight scale
``s_w[j]``, folded affine factor ``a[j]`` / offset ``b[j]`` (bias, BatchNorm,
Mul / Add by constants) and output scale ``s_y[j]``:

    acc[j]   = Σ_i q_w[j,i]·q_x[i] · 2^F + round(b[j] / (|a[j]|·s_x·s_w[j]) · 2^F)
    q_y[j]   = clip(R(acc[j] · |a[j]|·s_x·s_w[j] / (2^F · s_y[j])))

(negative ``a[j]`` flips the sign of row j of the weights).  Without a
``Quant`` the accumulator itself is the output.

Limitations (``UnsupportedOperatorError`` / ``QONNXImportError``): single
input / output, every branch must reach the output, Add / Concat of tensors
of the same shape (no broadcasting; Concat on channels only), zero-points
0, per-tensor activation scales where activations are mixed (MatMul, Conv),
Slice on the spatial axes with step 1 only, 1-bit bipolar quantisation not
mapped.
"""

from __future__ import annotations

import copy
import math
import os
import warnings
from dataclasses import dataclass, replace
from fractions import Fraction
from math import prod

import numpy as np
import onnx
from onnx import helper

from digitalify.backend.vhdl.naming import vhdl_identifier
from digitalify.exceptions import QONNXImportError, UnsupportedOperatorError
from digitalify.fixedpoint import layernorm_params, softmax_params
from digitalify.frontend import attention as _attention
from digitalify.ir.dag import insert_fifos
from digitalify.ir.graph import IRGraph
from digitalify.ir.node import IRNode
from digitalify.ir.types import IntType
from digitalify.quant import (normalize_rounding, quant_thresholds, requant_multiplier, round_fraction,
                              shift_round, to_fraction)

# Ops that only change the logical shape of a tensor.
_PASSTHROUGH_OPS = {"Flatten", "Reshape", "Identity", "Squeeze", "Unsqueeze"}

# Ops that consume an image stream.
_SPATIAL_OPS = {"Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
                "Pad", "Resize", "Upsample"}

# Recurrent layers: their input is a sequence (T, C).
_RECURRENT_OPS = {"QuantLSTMCell"}

# Ops that make a 2-D input (T, C) a sequence of T vectors.
_SEQUENCE_OPS = _RECURRENT_OPS | {"MatMul", "LayerNormalization", "ReduceMean", _attention.OP_TYPE}

# Unary elementwise ops (optionally with constant operands) a LUT can absorb.
_ELEMENTWISE_OPS = {
    "Relu", "Sigmoid", "Tanh", "Clip", "LeakyRelu", "HardSigmoid", "HardSwish", "Elu", "Selu",
    "Softplus", "Softsign", "Abs", "Neg", "Exp", "Erf", "Gelu", "Mul", "Add", "Sub", "Div",
    "BatchNormalization", "Identity", "Quant",
}

# Bound on accumulator width so the int64 reference model cannot overflow.
_MAX_ACC_BITS = 62

# Add of two tensors: the input scales are aligned to a common unit exactly
# when the integer factors stay below 2**MAX_ALIGN_BITS; otherwise a Quant
# after the Add is required and the factors approximate the scale ratios.
MAX_ALIGN_BITS = 16

# Largest input range (values per channel) turned into a lookup table.
MAX_LUT_ENTRIES = 4096

# Threshold activations: with thresholds="auto", a requantised linear output
# of at most AUTO_THRESHOLD_BITS bits uses 2^bits - 1 comparisons whenever the
# multiplier form would be inexact; thresholds=True uses them up to
# MAX_THRESHOLD_BITS bits.
AUTO_THRESHOLD_BITS = 4
MAX_THRESHOLD_BITS = 8


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_qonnx(model):
    """Return a cleaned-up qonnx ``ModelWrapper`` (batch size 1).

    *model* may be a path, an ``onnx.ModelProto`` or a ``ModelWrapper``;
    the caller's object is never modified.
    """
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.util.cleanup import cleanup_model

    if isinstance(model, ModelWrapper):
        mw = ModelWrapper(copy.deepcopy(model.model))
    elif isinstance(model, onnx.ModelProto):
        mw = ModelWrapper(copy.deepcopy(model))
    elif isinstance(model, (str, os.PathLike)):
        mw = ModelWrapper(str(model))
    else:
        raise TypeError(
            "Expected a path, onnx.ModelProto or qonnx ModelWrapper, "
            f"got {type(model).__name__}"
        )

    # Some exporters (torch.onnx dynamo, used by Brevitas >= 0.12) also list
    # the initializers as graph inputs; they are constants, not inputs.
    consts = {init.name for init in mw.graph.initializer}
    for inp in [i for i in mw.graph.input if i.name in consts]:
        mw.graph.input.remove(inp)

    if len(mw.graph.input) != 1 or len(mw.graph.output) != 1:
        raise QONNXImportError(
            f"Only single-input / single-output models are supported "
            f"(got {len(mw.graph.input)} inputs, {len(mw.graph.output)} outputs)."
        )

    from digitalify.frontend.lstm_cell import register
    register()                     # Brevitas' QuantLSTMCell, which qonnx cannot run by itself
    in_shape = mw.get_tensor_shape(mw.graph.input[0].name)
    needs_batch_fix = not in_shape or in_shape[0] != 1
    return cleanup_model(mw, override_inpsize=1 if needs_batch_fix else None)


# ---------------------------------------------------------------------------
# Quant node helpers
# ---------------------------------------------------------------------------

@dataclass
class _QuantParams:
    scale: np.ndarray          # float32, broadcastable
    bits: int
    signed: bool
    narrow: bool
    rounding: str              # as written in the model (for qonnx rounding fn)
    node_name: str

    @property
    def qmin(self) -> int:
        from qonnx.custom_op.general.quant import min_int
        return int(min_int(self.signed, self.narrow, self.bits))

    @property
    def qmax(self) -> int:
        from qonnx.custom_op.general.quant import max_int
        return int(max_int(self.signed, self.narrow, self.bits))

    @property
    def dtype(self) -> IntType:
        return IntType(self.bits, self.signed)

    def quantize(self, values: np.ndarray) -> np.ndarray:
        """Integer image of *values*, computed exactly like qonnx (float32)."""
        from qonnx.custom_op.general.quant import resolve_rounding_mode
        y = values.astype(np.float32) / self.scale.astype(np.float32)
        y = np.clip(y, self.qmin, self.qmax)
        return resolve_rounding_mode(self.rounding)(y).astype(np.int64)


def _attr(node, name, default):
    for a in node.attribute:
        if a.name == name:
            v = helper.get_attribute_value(a)
            return v.decode() if isinstance(v, bytes) else v
    return default


def _quant_params(mw, node) -> _QuantParams:
    if node.op_type == "BipolarQuant":
        raise UnsupportedOperatorError("BipolarQuant", node.name,
                                       "1-bit bipolar quantisation is not mapped yet.")
    scale = mw.get_initializer(node.input[1])
    zeropt = mw.get_initializer(node.input[2])
    bits = mw.get_initializer(node.input[3])
    if scale is None or zeropt is None or bits is None:
        raise QONNXImportError(
            f"Quant node '{node.name}': scale, zero-point and bit-width must be constants."
        )
    if np.any(zeropt != 0):
        raise QONNXImportError(
            f"Quant node '{node.name}': only zero-point 0 is supported (got {zeropt})."
        )
    if np.size(bits) != 1 or float(bits) != int(bits):
        raise QONNXImportError(f"Quant node '{node.name}': bit-width must be a scalar integer.")
    if np.any(scale <= 0):
        raise QONNXImportError(f"Quant node '{node.name}': scales must be positive.")
    signed = bool(_attr(node, "signed", 1))
    q = _QuantParams(
        scale=np.asarray(scale, dtype=np.float32),
        bits=int(bits),
        signed=signed,
        narrow=bool(_attr(node, "narrow", 0)),
        rounding=str(_attr(node, "rounding_mode", "ROUND")),
        node_name=node.name,
    )
    if q.bits == 1 and q.signed:
        raise UnsupportedOperatorError("Quant", node.name,
                                       "1-bit signed (bipolar) quantisation is not mapped yet.")
    normalize_rounding(q.rounding)   # validates
    return q


def _constant(mw, tensor: str):
    """Return ``(float_values, QuantParams | None)`` for a constant operand.

    The operand is either a plain initializer or a ``Quant`` node applied to an
    initializer (how Brevitas exports quantised weights).  Returns
    ``(None, None)`` if *tensor* is not constant.
    """
    init = mw.get_initializer(tensor)
    if init is not None:
        return np.asarray(init), None
    prod_node = mw.find_producer(tensor)
    if prod_node is not None and prod_node.op_type in ("Quant", "BipolarQuant"):
        src = mw.get_initializer(prod_node.input[0])
        if src is not None:
            return np.asarray(src), _quant_params(mw, prod_node)
    return None, None


def _integer_operand(values: np.ndarray, qp: _QuantParams | None, what: str, node_name: str):
    """Integer values and per-element scale of a constant operand."""
    if qp is not None:
        q = qp.quantize(values)
        scale = np.broadcast_to(qp.scale, values.shape).astype(np.float32)
        return q, scale
    if not np.all(np.mod(values, 1) == 0):
        raise QONNXImportError(
            f"{what} of node '{node_name}' are not quantised: feed them through a "
            "Quant node (or use integer-valued initializers)."
        )
    return values.astype(np.int64), np.ones(values.shape, dtype=np.float32)


def _dequantized(values: np.ndarray, qp: _QuantParams | None) -> np.ndarray:
    """Real value of a (possibly Quant-wrapped) constant, as qonnx computes it."""
    if qp is None:
        return values.astype(np.float32)
    return (qp.quantize(values).astype(np.float32) * qp.scale).astype(np.float32)


def _per_channel(values, n: int, what: str) -> np.ndarray:
    """Flatten a scalar or per-channel constant to a length-*n* vector."""
    v = np.asarray(values).reshape(-1)
    if v.size == 1:
        return np.full(n, v[0], dtype=v.dtype)
    if v.size != n:
        raise QONNXImportError(f"{what}: expected 1 or {n} values, got shape {np.shape(values)}.")
    return v


# ---------------------------------------------------------------------------
# Graph walking state
# ---------------------------------------------------------------------------

@dataclass
class _Tensor:
    """A quantised tensor flowing on the hardware stream."""
    name: str                       # ONNX tensor name
    onnx_shape: tuple[int, ...]     # batch dimension excluded
    stream: tuple[int, int, int]    # (H, W, C)
    spatial: bool                   # ONNX (C, *S) streamed as (H, W, C)
    dtype: IntType
    lo: int                         # tight integer range of the values
    hi: int
    scale: np.ndarray               # float64, one entry per stream channel
    src: str                        # producing IR node name, or "__input__"
    perm: np.ndarray | None = None  # flat tensors: stream element i = ONNX element perm[i]
    layout: str = ""                # "tc": a sequence (T, C), streamed as (1, T, C) in ONNX order

    @property
    def channels(self) -> int:
        return int(self.stream[2])

    @property
    def pixels(self) -> int:
        return int(self.stream[0] * self.stream[1])

    def uniform_scale(self, what: str) -> float:
        if np.any(self.scale != self.scale[0]):
            raise QONNXImportError(
                f"{what}: the input has per-channel scales; this layer mixes channels and "
                "needs a single per-tensor scale (add a Quant node before it)."
            )
        return float(self.scale[0])

    def onnx_channel_scale(self) -> np.ndarray:
        """Scale per ONNX channel (dimension 1) of the tensor."""
        if self.perm is None:
            return self.scale
        out = np.empty_like(self.scale)
        out[self.perm] = self.scale
        return out


def _strip_batch(shape) -> tuple[int, ...]:
    shape = tuple(int(d) for d in (shape or ()))
    if len(shape) > 1 and shape[0] == 1:
        shape = shape[1:]
    return shape


def _hw(spatial_dims) -> tuple[int, int]:
    """(H, W) of the spatial dimensions of a (C, *S) tensor (1-D → H = 1)."""
    return (1, int(spatial_dims[0])) if len(spatial_dims) == 1 else (int(spatial_dims[0]), int(spatial_dims[1]))


def _single_consumer(mw, tensor: str):
    """The node reading *tensor*, or None when no node or several do (a
    branch: fusion stops there and the stream is broadcast)."""
    consumers = mw.find_consumers(tensor) or []
    return consumers[0] if len(consumers) == 1 else None


def _ints(node, name, default):
    v = _attr(node, name, None)
    return [int(x) for x in v] if v is not None else list(default)


class _Builder:
    """Walks the ONNX graph and appends IR nodes."""

    def __init__(self, mw, ir: IRGraph, max_mult_bits: int, max_bias_frac_bits: int,
                 thresholds="auto"):
        per_node = thresholds if isinstance(thresholds, dict) else {}
        for v in per_node.values() if isinstance(thresholds, dict) else [thresholds]:
            if v not in ("auto", True, False):
                raise ValueError(f"thresholds must be 'auto', True or False (or a dict of them per "
                                 f"linear stage), got {v!r}")
        self.thresholds = "auto" if isinstance(thresholds, dict) else thresholds
        self.thresholds_of = dict(per_node)
        self.mw = mw
        self.ir = ir
        self.max_mult_bits = max_mult_bits
        self.max_bias_frac_bits = max_bias_frac_bits
        self.counters: dict[str, int] = {}
        self.extra: dict[str, _Tensor] = {}       # further outputs of the last node (an LSTM's last state)

    # ---- helpers ------------------------------------------------------

    def new_name(self, op: str) -> str:
        idx = self.counters.get(op, 0)
        self.counters[op] = idx + 1
        return f"{op}_{idx}"

    def add(self, op: str, x, out_stream, out_dtype: IntType, attrs: dict,
            onnx_node: str | None = None) -> str:
        """Append a stage reading tensor *x* (a list of tensors for a join)."""
        xs = list(x) if isinstance(x, (list, tuple)) else [x]
        name = self.new_name(op)
        if onnx_node:
            attrs = {**attrs, "onnx_node": onnx_node}
        if len(xs) > 1:
            attrs = {**attrs, "input_dtypes": [t.dtype for t in xs],
                     "input_shapes": [tuple(int(d) for d in t.stream) for t in xs]}
        self.ir.add_node(IRNode(
            name=name, op_type=op, input_names=[t.src for t in xs],
            input_shape=tuple(int(d) for d in xs[0].stream), output_shape=tuple(int(d) for d in out_stream),
            input_dtype=xs[0].dtype, output_dtype=out_dtype, attrs=attrs,
        ))
        return name

    def shape_of(self, tensor: str) -> tuple[int, ...]:
        return _strip_batch(self.mw.get_tensor_shape(tensor))

    # ---- spatial geometry ------------------------------------------------

    def _window(self, node, x: _Tensor, kernel, strides, pads, pad_value: int, onnx_node: str):
        """[pad] → [swg] for a kernel; returns the window tensor and (Ho, Wo)."""
        if not x.spatial:
            raise UnsupportedOperatorError(node.op_type, node.name, "Expected an image / sequence input.")
        nd = len(x.onnx_shape) - 1
        if len(kernel) != nd:
            raise UnsupportedOperatorError(node.op_type, node.name, f"Kernel {kernel} for {nd}-D data.")
        dil = _ints(node, "dilations", [1] * nd)
        if any(d < 1 for d in dil):
            raise UnsupportedOperatorError(node.op_type, node.name, f"Dilations {dil}.")
        if str(_attr(node, "auto_pad", "NOTSET")) not in ("NOTSET", ""):
            raise UnsupportedOperatorError(node.op_type, node.name, "auto_pad is not supported; use pads.")
        if nd == 1:
            kernel, strides, dil = [1, kernel[0]], [1, strides[0]], [1, dil[0]]
            pads = [0, pads[0], 0, pads[1]]               # (top, left, bottom, right)
        else:
            pads = [pads[0], pads[1], pads[2], pads[3]]   # ONNX: begin_h, begin_w, end_h, end_w
        kh, kw = kernel
        sh, sw = strides
        dh, dw = (d if k > 1 else 1 for d, k in zip(dil, kernel))
        eh, ew = (kh - 1) * dh + 1, (kw - 1) * dw + 1     # extent of the dilated kernel
        t, l, b, r = pads
        h, w, c = x.stream

        if any(pads):
            hp, wp = h + t + b, w + l + r
            src = self.add("pad", x, (hp, wp, c), x.dtype,
                           {"pads": (t, l, b, r), "value": int(pad_value)}, onnx_node)
            x = replace(x, stream=(hp, wp, c), src=src,
                        lo=min(x.lo, pad_value), hi=max(x.hi, pad_value))
            h, w = hp, wp
        if eh > h or ew > w:
            raise QONNXImportError(f"Node '{node.name}': kernel {kernel} (dilation {dil}) larger than "
                                   f"the input {(h, w)}.")
        ho, wo = (h - eh) // sh + 1, (w - ew) // sw + 1
        if (kh, kw, sh, sw) != (1, 1, 1, 1):
            attrs = {"kernel": (kh, kw), "stride": (sh, sw)}
            if (dh, dw) != (1, 1):
                attrs["dilation"] = (dh, dw)
            src = self.add("swg", x, (ho, wo, kh * kw * c), x.dtype, attrs, onnx_node)
            x = replace(x, stream=(ho, wo, kh * kw * c), src=src,
                        scale=np.tile(x.scale, kh * kw))
        return x, (ho, wo), (kh, kw)

    # ---- linear (MatMul / Gemm / Conv) ---------------------------------------

    def linear(self, node, x: _Tensor) -> _Tensor:
        mw = self.mw
        bias_f = None
        if node.op_type == "MatMul":
            if node.input[0] != x.name:
                raise UnsupportedOperatorError("MatMul", node.name, "Only activation @ weights is supported.")
            wf, wq = _constant(mw, node.input[1])
            if wf is None or wf.ndim != 2:
                raise UnsupportedOperatorError("MatMul", node.name, "Weights must be a constant 2-D matrix.")
            q_w, s_w = _integer_operand(wf, wq, "Weights", node.name)
            q_w, s_w = q_w.T, s_w.T                                   # → (out, in)
        else:  # Gemm
            if node.input[0] != x.name or _attr(node, "transA", 0):
                raise UnsupportedOperatorError("Gemm", node.name, "Only A=activation, transA=0 is supported.")
            if float(_attr(node, "alpha", 1.0)) != 1.0:
                raise UnsupportedOperatorError("Gemm", node.name, "alpha != 1 is not supported.")
            wf, wq = _constant(mw, node.input[1])
            if wf is None or wf.ndim != 2:
                raise UnsupportedOperatorError("Gemm", node.name, "B must be a constant 2-D matrix.")
            q_w, s_w = _integer_operand(wf, wq, "Weights", node.name)
            if not _attr(node, "transB", 0):
                q_w, s_w = q_w.T, s_w.T
            if len(node.input) > 2 and node.input[2]:
                cf, cq = _constant(mw, node.input[2])
                if cf is None:
                    raise UnsupportedOperatorError("Gemm", node.name, "C (bias) must be constant.")
                if float(_attr(node, "beta", 1.0)) != 1.0:
                    raise UnsupportedOperatorError("Gemm", node.name, "beta != 1 is not supported.")
                bias_f = _dequantized(cf, cq)

        out_hw = (1, 1)
        if x.pixels != 1:
            if x.layout != "tc":
                raise UnsupportedOperatorError(node.op_type, node.name,
                                               "MatMul / Gemm on an image: flatten it first.")
            out_hw = tuple(int(d) for d in x.stream[:2])         # every time step of a sequence
        out_f, in_f = q_w.shape
        if in_f != x.channels:
            raise QONNXImportError(
                f"Node '{node.name}': weight matrix expects {in_f} inputs, the stream carries {x.channels}."
            )
        if x.perm is not None:                     # hardware flattens in HWC order
            q_w, s_w = q_w[:, x.perm], s_w[:, x.perm]
        s_w_out = s_w[:, 0]
        if np.any(s_w != s_w_out[:, None]):
            raise QONNXImportError(
                f"Node '{node.name}': weight scales must be per-tensor or per output channel."
            )
        return self._linear_tail(node, x, q_w, s_w_out, bias_f, out_hw, node.output[0])

    def conv(self, node, x: _Tensor) -> _Tensor:
        mw = self.mw
        wf, wq = _constant(mw, node.input[1])
        if wf is None or wf.ndim not in (3, 4):
            raise UnsupportedOperatorError("Conv", node.name, "Weights must be a constant 3-D / 4-D tensor.")
        q_w, s_w = _integer_operand(wf, wq, "Weights", node.name)
        c_out, c_in_g = q_w.shape[:2]
        if q_w.ndim == 3:                                 # 1-D conv → kernel (1, k)
            q_w, s_w = q_w[:, :, None, :], s_w[:, :, None, :]
        kh, kw = q_w.shape[2:]
        groups = int(_attr(node, "group", 1))
        c_in = x.channels
        if c_in_g * groups != c_in or c_out % groups:
            raise QONNXImportError(f"Node '{node.name}': {groups} groups do not match the channels.")
        s_w_out = s_w.reshape(c_out, -1)[:, 0]
        if np.any(s_w.reshape(c_out, -1) != s_w_out[:, None]):
            raise QONNXImportError(f"Node '{node.name}': weight scales must be per output channel.")
        bias_f = None
        if len(node.input) > 2 and node.input[2]:
            bf, bq = _constant(mw, node.input[2])
            if bf is None:
                raise UnsupportedOperatorError("Conv", node.name, "The bias must be constant.")
            bias_f = _dequantized(bf, bq)

        nd = len(x.onnx_shape) - 1
        kernel = [int(k) for k in wf.shape[2:]]
        strides = _ints(node, "strides", [1] * nd)
        pads = _ints(node, "pads", [0] * (2 * nd))
        win, (ho, wo), _ = self._window(node, x, kernel, strides, pads, 0, node.name)

        # Weight matrix in window order (kh, kw, c); groups → block-sparse.
        w_full = np.zeros((c_out, kh, kw, c_in), dtype=np.int64)
        co_g = c_out // groups
        for o in range(c_out):
            g = o // co_g
            w_full[o, :, :, g * c_in_g:(g + 1) * c_in_g] = q_w[o].transpose(1, 2, 0)
        return self._linear_tail(node, win, w_full.reshape(c_out, -1), s_w_out, bias_f, (ho, wo),
                                 node.output[0])

    def conv_transpose(self, node, x: _Tensor) -> _Tensor:
        """ConvTranspose.  With kernel = stride and no padding every output
        pixel comes from one input pixel: a linear stage on the input pixels
        computes the whole SH x SW block (rows ``(dy, dx, o)``), then
        ``upsample`` (shuffle) spreads it.  Otherwise: ``upsample`` (zeros:
        zero insertion), pad ``K - 1 - P`` and a stride-1 convolution with
        the flipped kernel."""
        mw, op = self.mw, "ConvTranspose"
        if not x.spatial:
            raise UnsupportedOperatorError(op, node.name, "Expected an image / sequence input.")
        wf, wq = _constant(mw, node.input[1])
        if wf is None or wf.ndim not in (3, 4):
            raise UnsupportedOperatorError(op, node.name, "Weights must be a constant 3-D / 4-D tensor.")
        if int(_attr(node, "group", 1)) != 1:
            raise UnsupportedOperatorError(op, node.name, "Grouped transposed convolutions are not supported.")
        if _attr(node, "output_shape", None) is not None:
            raise UnsupportedOperatorError(op, node.name, "output_shape is not supported; use pads and "
                                           "output_padding.")
        if str(_attr(node, "auto_pad", "NOTSET")) not in ("NOTSET", ""):
            raise UnsupportedOperatorError(op, node.name, "auto_pad is not supported; use pads.")
        nd = wf.ndim - 2
        if any(d != 1 for d in _ints(node, "dilations", [1] * nd)):
            raise UnsupportedOperatorError(op, node.name, "Dilated transposed convolutions are not supported.")
        q_w, s_w = _integer_operand(wf, wq, "Weights", node.name)
        axes = (1, 0, *range(2, wf.ndim))                 # ONNX (in, out, k...) → (out, in, k...)
        q_w, s_w = q_w.transpose(axes), s_w.transpose(axes)
        c_out, c_in = q_w.shape[:2]
        if c_in != x.channels:
            raise QONNXImportError(f"Node '{node.name}': the weights expect {c_in} input channels, the "
                                   f"stream carries {x.channels}.")
        s_w_out = s_w.reshape(c_out, -1)[:, 0]
        if np.any(s_w.reshape(c_out, -1) != s_w_out[:, None]):
            raise QONNXImportError(f"Node '{node.name}': weight scales must be per output channel.")
        bias_f = None
        if len(node.input) > 2 and node.input[2]:
            bf, bq = _constant(mw, node.input[2])
            if bf is None:
                raise UnsupportedOperatorError(op, node.name, "The bias must be constant.")
            bias_f = _dequantized(bf, bq)

        kernel = [int(k) for k in wf.shape[2:]]
        strides = _ints(node, "strides", [1] * nd)
        pads = _ints(node, "pads", [0] * (2 * nd))
        opad = _ints(node, "output_padding", [0] * nd)
        q4 = q_w if nd == 2 else q_w[:, :, None, :]
        sh, sw = strides if nd == 2 else (1, strides[0])
        h, w, _ = x.stream
        if kernel == strides and not any(pads) and not any(opad):
            w_mat = q4.transpose(2, 3, 0, 1).reshape(sh * sw * c_out, c_in)
            y = self._linear_tail(node, x, w_mat, np.tile(s_w_out, sh * sw), bias_f, (h, w),
                                  node.output[0], rep=sh * sw)
            out = (h * sh, w * sw, c_out)
            src = self.add("upsample", y, out, y.dtype, {"scale": (sh, sw), "mode": "shuffle"}, node.name)
            return replace(y, stream=out, src=src, scale=y.scale[:c_out], spatial=True)

        cpads = ([k - 1 - p for k, p in zip(kernel, pads[:nd])]
                 + [k - 1 - p + o - (s - 1) for k, p, o, s in zip(kernel, pads[nd:], opad, strides)])
        if min(cpads) < 0:
            raise UnsupportedOperatorError(op, node.name, f"pads {pads} (output_padding {opad}) with kernel "
                                           f"{kernel} and stride {strides}: the equivalent convolution "
                                           "would need a negative padding.")
        if (sh, sw) != (1, 1):
            z = (h * sh, w * sw, c_in)
            src = self.add("upsample", x, z, x.dtype, {"scale": (sh, sw), "mode": "zeros"}, node.name)
            x = replace(x, stream=z, src=src, lo=min(x.lo, 0), hi=max(x.hi, 0))
        win, (ho, wo), _ = self._window(node, x, kernel, [1] * nd, cpads, 0, node.name)
        w_full = q4[:, :, ::-1, ::-1].transpose(0, 2, 3, 1).reshape(c_out, -1)   # window order (kh, kw, c)
        return self._linear_tail(node, win, w_full, s_w_out, bias_f, (ho, wo), node.output[0])

    def resize(self, node, x: _Tensor) -> _Tensor:
        """Resize / Upsample, nearest neighbour by integer factors → ``upsample``."""
        op = node.op_type
        if not x.spatial:
            raise UnsupportedOperatorError(op, node.name, "Expected an image / sequence input.")
        mode = str(_attr(node, "mode", "nearest"))
        if mode != "nearest":
            raise UnsupportedOperatorError(op, node.name, f"mode '{mode}': only nearest-neighbour "
                                           "resizing is supported.")
        dims_in = (1,) + tuple(x.onnx_shape)
        dims_out = (1,) + self.shape_of(node.output[0])
        if len(dims_in) != len(dims_out) or any(o % i for i, o in zip(dims_in, dims_out)):
            raise UnsupportedOperatorError(op, node.name, f"{dims_in} → {dims_out}: only integer "
                                           "scale factors are supported.")
        factors = [o // i for i, o in zip(dims_in, dims_out)]
        if factors[:2] != [1, 1]:
            raise UnsupportedOperatorError(op, node.name, "Only the spatial axes can be resized.")
        ctm = str(_attr(node, "coordinate_transformation_mode",
                        "half_pixel" if op == "Resize" else "asymmetric"))
        nm = str(_attr(node, "nearest_mode", "round_prefer_floor" if op == "Resize" else "floor"))
        for n, f in zip(dims_in[2:], factors[2:]):
            idx = _nearest_index(n, f, ctm, nm)
            if idx is None or not np.array_equal(idx, np.arange(n * f) // f):
                raise UnsupportedOperatorError(op, node.name, f"coordinate_transformation_mode '{ctm}' with "
                                               f"nearest_mode '{nm}' does not repeat every pixel {f} times.")
        sh, sw = (1, factors[2]) if len(factors) == 3 else (factors[2], factors[3])
        y = replace(x, name=node.output[0], onnx_shape=self.shape_of(node.output[0]))
        if (sh, sw) == (1, 1):
            return y
        out = (x.stream[0] * sh, x.stream[1] * sw, x.channels)
        src = self.add("upsample", x, out, x.dtype, {"scale": (sh, sw), "mode": "nearest"}, node.name)
        return replace(y, stream=out, src=src)

    # ---- recurrent layers ---------------------------------------------------------

    def lstm(self, node, x: _Tensor) -> _Tensor:
        """Brevitas' ``QuantLSTMCell`` (one layer, one direction) → ``lstm``.

        Every gate is a monotone function of its integer accumulator
        ``S = Σ w·[x, h]``: ``act(Q_acc(u·S + b))`` quantised again, so it is
        computed exactly by thresholds on ``S``: those of the accumulator
        quantiser, kept where the activation table steps up.  The cell update
        multiplies codes and requantises the products (factors checked
        exhaustively over the reachable products); ``tanh(c)`` is a table
        over the cell-state codes."""
        from digitalify.frontend.lstm_cell import ACTIVATION, GATES, _attr as lattr, quant_specs

        mw, op = self.mw, "QuantLSTMCell"
        if x.layout != "tc":
            raise UnsupportedOperatorError(op, node.name, "Expected a sequence (time, channels) input.")
        if not int(lattr(node, "batch_first", 1)):
            raise UnsupportedOperatorError(op, node.name, "Only batch_first=True is supported.")
        if int(lattr(node, "reverse_input", 0)):
            raise UnsupportedOperatorError(op, node.name, "Reverse (bidirectional) layers are not supported: "
                                           "they need the whole sequence before the first step.")
        cifg = bool(int(lattr(node, "cifg", 0)))

        def value_of(t):
            return None if not t else _constant(mw, t)[0]

        for t in node.input[1:3]:
            if t and (value_of(t) is None or np.any(_dequantized(*_constant(mw, t)) != 0)):
                raise UnsupportedOperatorError(op, node.name, "The initial hidden and cell states must be 0.")
        q = quant_specs(node, value_of)
        if len(node.output) > 2 and node.output[2] and mw.find_consumers(node.output[2]):
            raise UnsupportedOperatorError(op, node.name, "The last cell state output is not supported.")

        s_x = to_fraction(x.uniform_scale(f"Node '{node.name}'"))
        _, t_len, c_in = x.stream
        out_q = q["output"]
        h_lo, h_hi = out_q.qmin, out_q.qmax
        gates = [g for g in GATES if not (cifg and g == "forget")]
        act_of = {"input": "input_sigmoid", "forget": "forget_sigmoid", "cell": "cell_tanh",
                  "output": "output_sigmoid"}

        rows, thr_rows, bases, s_bounds, w_rows = [], [], [], [], []
        hidden = None
        for g in gates:
            k = GATES.index(g)
            wi_f, wi_q = _constant(mw, node.input[3 + k])
            wh_f, wh_q = _constant(mw, node.input[7 + k])
            if wi_f is None or wh_f is None:
                raise UnsupportedOperatorError(op, node.name, "The weights must be constant.")
            qwi, swi = _integer_operand(np.asarray(wi_f), wi_q, "Weights", node.name)
            qwh, swh = _integer_operand(np.asarray(wh_f), wh_q, "Weights", node.name)
            hidden = qwh.shape[0]
            if qwi.shape != (hidden, c_in) or qwh.shape != (hidden, hidden):
                raise QONNXImportError(f"Node '{node.name}': weight shapes {qwi.shape}, {qwh.shape} do not "
                                       f"match {c_in} inputs and the hidden size.")
            bf, bq = _constant(mw, node.input[11 + k]) if node.input[11 + k] else (None, None)
            bias = _dequantized(bf, bq).reshape(-1) if bf is not None else np.zeros(hidden)
            acc_q, act_q = q[f"{g}_acc"], q[act_of[g]]
            codes = np.arange(acc_q.qmin, acc_q.qmax + 1)
            table = act_q.codes(ACTIVATION[g](codes.astype(np.float32) * np.float32(acc_q.scale)))
            for j in range(hidden):
                # common unit of the x and h columns of this row
                a = s_x * to_fraction(swi.reshape(hidden, -1)[j, 0])
                b = to_fraction(out_q.scale) * to_fraction(swh.reshape(hidden, -1)[j, 0])
                if np.any(swi.reshape(hidden, -1)[j] != swi.reshape(hidden, -1)[j, 0]):
                    raise QONNXImportError(f"Node '{node.name}': weight scales must be per output channel.")
                den = math.lcm(a.denominator, b.denominator)
                na, nb = a.numerator * (den // a.denominator), b.numerator * (den // b.denominator)
                gcd = math.gcd(na, nb)
                ka, kb = na // gcd, nb // gcd
                if max(ka, kb).bit_length() > MAX_ALIGN_BITS:
                    raise QONNXImportError(f"Node '{node.name}': the input and hidden-state scales have no "
                                           "small common unit.")
                unit = Fraction(gcd, den)
                w = np.concatenate([qwi[j] * ka, qwh[j] * kb]).astype(np.int64)
                lo_z = np.concatenate([np.full(c_in, x.lo), np.full(hidden, h_lo)])
                hi_z = np.concatenate([np.full(c_in, x.hi), np.full(hidden, h_hi)])
                s_lo = int(np.minimum(w * lo_z, w * hi_z).sum())
                s_hi = int(np.maximum(w * lo_z, w * hi_z).sum())
                t_acc = quant_thresholds(unit, Fraction(float(bias[j])), to_fraction(acc_q.scale),
                                         normalize_rounding(acc_q.rounding), acc_q.qmin, acc_q.qmax)
                # gate code >= m once the accumulator code reaches the first code whose table value is >= m
                thr, base = [], int(table[0])
                for m in range(int(table[0]) + 1, int(table[-1]) + 1):
                    first = int(np.argmax(table >= m))          # index into codes; > 0 here
                    thr.append(t_acc[first - 1])
                base += sum(1 for v in thr if v <= s_lo)
                thr_rows.append([v for v in thr if s_lo < v <= s_hi])
                bases.append(base)
                s_bounds.append((s_lo, s_hi))
                w_rows.append(w)
                rows.append({"unit": unit, "bias": Fraction(float(bias[j])), "acc": acc_q, "t_acc": t_acc,
                             "table": table, "s": (s_lo, s_hi)})
        if max(max(abs(lo), abs(hi)) for lo, hi in s_bounds) >= 1 << 24:
            warnings.warn(f"QuantLSTMCell '{node.name}': the gate sums need more than the 24 bits of a float32 "
                          "mantissa (the input and the hidden state have very different scales); the float32 "
                          "model may round them, so its results may differ from the exact hardware.",
                          stacklevel=2)
        n_thr = max(1, max(len(r) for r in thr_rows))
        thresholds = np.array([r + [s_bounds[i][1] + 1] * (n_thr - len(r)) for i, r in enumerate(thr_rows)],
                              dtype=np.int64)
        weight = np.array(w_rows, dtype=np.int64)
        s_min = min(min(b[0] for b in s_bounds), int(thresholds.min()))
        s_max = max(max(b[1] for b in s_bounds), int(thresholds.max()))
        w_dtype = IntType.for_range(min(int(weight.min()), 0), max(int(weight.max()), 0), signed=True)
        g_lo = min(q[act_of[g]].qmin for g in gates)
        g_hi = max(q[act_of[g]].qmax for g in gates)

        # ---- cell update ------------------------------------------------------------
        cs = q["cell_state"]
        i_q, g_q, o_q = q["input_sigmoid"], q["cell_tanh"], q["output_sigmoid"]
        if cifg:
            q_one = int(i_q.codes(np.ones(1, dtype=np.float32))[0])
            f_q, f_lo, f_hi = i_q, q_one - i_q.qmax, q_one - i_q.qmin
        else:
            q_one = 0
            f_q = q["forget_sigmoid"]
            f_lo, f_hi = f_q.qmin, f_q.qmax
        ht = q["hidden_state_tanh"]

        def product_requant(what, a_rng, b_rng, ratio, spec):
            p = [a * b for a in a_rng for b in b_rng]
            p_lo, p_hi = min(p), max(p)
            mode = normalize_rounding(spec.rounding)
            # products within 2^-20 of a rounding boundary: float32 decides those by its own rounding
            num, den = ratio.numerator, ratio.denominator
            near = [v for v in range(p_lo, p_hi + 1) if v and abs((2 * v * num) % (2 * den) - den) * (1 << 20) < 2 * den]
            if near:
                warnings.warn(f"QuantLSTMCell '{node.name}': {len(near)} products of the {what} step lie within "
                              f"2^-20 of half an LSB (e.g. {near[0]}); the float32 model (Brevitas, QONNX) "
                              "rounds them by its own arithmetic, so its results may differ from the exact "
                              "hardware there, and the recurrence carries the difference on.  Give the cell "
                              "state the same scale as the tanh outputs to avoid it.", stacklevel=2)
            # the narrowest factor that rounds every reachable product as the exact ratio does:
            # both are monotone in the product, so they agree where their thresholds agree
            want = _clamped(quant_thresholds(ratio, Fraction(0), Fraction(1), mode, spec.qmin, spec.qmax),
                            p_lo, p_hi)
            for bits in range(2, 49):
                m, n, _ = requant_multiplier(ratio, bits)
                got = quant_thresholds(Fraction(m, 1 << n), Fraction(0), Fraction(1), mode, spec.qmin, spec.qmax)
                if _clamped(got, p_lo, p_hi) == want:
                    return {"multiplier": int(m), "shift": int(n), "rounding": mode,
                            "clip_min": spec.qmin, "clip_max": spec.qmax}
            raise QONNXImportError(f"Node '{node.name}': the {what} product cannot be requantised exactly "
                                   "with a fixed-point factor.")

        s_c = to_fraction(cs.scale)
        rq_fc = product_requant("forget x cell", (f_lo, f_hi), (cs.qmin, cs.qmax),
                                to_fraction(f_q.scale) * s_c / s_c, cs)
        rq_ig = product_requant("input x cell gate", (i_q.qmin, i_q.qmax), (g_q.qmin, g_q.qmax),
                                to_fraction(i_q.scale) * to_fraction(g_q.scale) / s_c, cs)
        rq_h = product_requant("output x tanh(cell)", (o_q.qmin, o_q.qmax), (ht.qmin, ht.qmax),
                               to_fraction(o_q.scale) * to_fraction(ht.scale) / to_fraction(out_q.scale), out_q)
        c_codes = np.arange(cs.qmin, cs.qmax + 1)
        tanh_table = ht.codes(ACTIVATION["cell"](c_codes.astype(np.float32) * np.float32(cs.scale)))

        out_dtype = IntType.for_range(out_q.qmin, out_q.qmax)
        attrs = {
            "hidden": hidden, "gates": gates, "cifg": cifg, "q_one": q_one,
            "weight": weight, "weight_dtype": w_dtype,
            "sum_dtype": IntType.for_range(s_min, s_max, signed=True),
            "gate_mode": "thresholds",
            "thresholds": thresholds, "threshold_base": np.array(bases, dtype=np.int64),
            "gate_dtype": IntType.for_range(g_lo, g_hi),
            "cell_dtype": IntType.for_range(cs.qmin, cs.qmax),
            "tanh_dtype": IntType.for_range(ht.qmin, ht.qmax),
            "rq_fc": rq_fc, "rq_ig": rq_ig, "rq_h": rq_h,
            "tanh_table": tanh_table.astype(np.int64), "cell_lo": cs.qmin,
        }
        requant = self._lstm_requant(rows, weight, hidden, gates)
        if requant is not None:
            attrs.update(requant)
            attrs["gate_mode"] = "requant"
            del attrs["thresholds"], attrs["threshold_base"]
        out_stream = (1, t_len, hidden)
        src = self.add("lstm", x, out_stream, out_dtype, attrs, node.name)
        y = _Tensor(node.output[0], self.shape_of(node.output[0]), out_stream, True, out_dtype,
                    out_q.qmin, out_q.qmax, np.full(hidden, float(np.float32(out_q.scale))), src, layout="tc")
        if len(node.output) > 1 and node.output[1] and mw.find_consumers(node.output[1]):
            # the last hidden state: the last step of the sequence
            src_h = self.add("crop", y, (1, 1, hidden), out_dtype, {"begin": (0, t_len - 1)}, node.name)
            self.extra[node.output[1]] = replace(y, name=node.output[1], onnx_shape=self.shape_of(node.output[1]),
                                                 stream=(1, 1, hidden), spatial=False, src=src_h, layout="")
        return y

    def _lstm_requant(self, rows, weight, hidden, gates):
        """The cheaper form of the gates: the accumulator requantised to its
        code (a fixed-point factor per row, as in a ``linear`` stage), then a
        table per gate.  Used only when it is exact: the code is a monotone
        function of ``S`` both ways, so they agree on every reachable ``S``
        exactly when their thresholds agree there.  None otherwise."""
        acc = rows[0]["acc"]
        if any((r["acc"].qmin, r["acc"].qmax, r["acc"].rounding) != (acc.qmin, acc.qmax, acc.rounding)
               for r in rows):
            return None
        mode = normalize_rounding(acc.rounding)
        frac = 0
        for r in rows:
            v = r["bias"] / r["unit"]
            f = 0
            while f < self.max_bias_frac_bits and (v * (1 << f)).denominator != 1:
                f += 1
            frac = max(frac, f)
        mults, shifts, biases = [], [], []
        start = 2
        for r in rows:
            s_lo, s_hi = r["s"]
            want = _clamped(r["t_acc"], s_lo, s_hi)
            b_int = round(r["bias"] / r["unit"] * (1 << frac))
            ratio = r["unit"] / (to_fraction(acc.scale) * (1 << frac))
            # the narrowest exact factor (rows of a gate need similar widths: start near the last one)
            for bits in list(range(max(2, start - 4), 49)) + list(range(2, max(2, start - 4))):
                m, n, _ = requant_multiplier(ratio, bits)
                got = quant_thresholds(Fraction(m << frac, 1 << n), Fraction(b_int * m, 1 << n), Fraction(1),
                                       mode, acc.qmin, acc.qmax)
                if _clamped(got, s_lo, s_hi) == want:
                    start = bits
                    break
            else:
                return None
            mults.append(m)
            shifts.append(n)
            biases.append(b_int)
        bias = np.array(biases, dtype=np.int64)
        s_lo = np.array([r["s"][0] for r in rows], dtype=np.int64)
        s_hi = np.array([r["s"][1] for r in rows], dtype=np.int64)
        a_lo, a_hi = int(((s_lo << frac) + bias).min()), int(((s_hi << frac) + bias).max())
        tables = np.array([rows[k * hidden]["table"] for k in range(len(gates))], dtype=np.int64)
        return {
            "requant": {"multiplier": np.array(mults, dtype=np.int64), "shift": np.array(shifts, dtype=np.int64),
                        "rounding": mode, "clip_min": acc.qmin, "clip_max": acc.qmax, "exact": True},
            "bias": bias, "bias_frac_bits": frac,
            "acc_dtype": IntType.for_range(min(a_lo, 0), max(a_hi, 0), signed=True),
            "code_dtype": IntType.for_range(acc.qmin, acc.qmax), "acc_lo": acc.qmin, "gate_tables": tables,
        }

    def transpose(self, node, x: _Tensor) -> _Tensor:
        """A Transpose that keeps the element order (it only moves axes of
        size 1, e.g. Brevitas' (1, T, C) → (T, 1, C)) is a reshape."""
        shape = [int(d) for d in self.mw.get_tensor_shape(node.input[0])]
        perm = _attr(node, "perm", None)
        perm = list(perm) if perm is not None else list(range(len(shape)))[::-1]
        moved = [a for a in perm if shape[a] > 1]
        if moved != sorted(moved):
            raise UnsupportedOperatorError("Transpose", node.name, "Only a Transpose that moves axes of size 1 "
                                           "(no reordering of the data) is supported.")
        return replace(x, name=node.output[0], onnx_shape=self.shape_of(node.output[0]))

    def attention(self, node, x: _Tensor) -> _Tensor:
        """Multi-head self-attention (see ``digitalify.frontend.attention``)."""
        if x.layout != "tc":
            raise UnsupportedOperatorError(node.op_type, node.name, "Attention needs a sequence (T, C).")
        heads, dh = int(_attr(node, "heads", 1)), int(_attr(node, "head_dim", 1))
        idx = {k: np.asarray(_attr(node, f"{k}_index", []), dtype=np.int64) for k in "qkv"}
        out_index = np.asarray(_attr(node, "out_index", []), dtype=np.int64)
        _, t_len, _ = x.stream
        scale = {}
        for k in "qkv":
            v = x.scale[idx[k]]
            if np.any(v != v[0]):
                raise QONNXImportError(f"Node '{node.name}': {k.upper()} must have a per-tensor scale.")
            scale[k] = to_fraction(float(v[0]))
        qp = _quant_params(self.mw, node)                 # inputs 1..3: the softmax quantiser
        qp = replace(qp, signed=bool(_attr(node, "p_signed", 0)), narrow=bool(_attr(node, "p_narrow", 0)),
                     rounding=str(_attr(node, "p_rounding_mode", "ROUND")))
        if np.size(qp.scale) != 1:
            raise QONNXImportError(f"Node '{node.name}': the softmax quantiser must be per tensor.")
        p_scale = to_fraction(float(qp.scale.reshape(-1)[0]))
        prods = [x.lo * x.lo, x.lo * x.hi, x.hi * x.hi]
        s_lo, s_hi = dh * min(prods), dh * max(prods)
        p_min, p_max = max(qp.qmin, 0), qp.qmax
        attrs = softmax_params(scale["q"] * scale["k"], s_hi - s_lo, t_len, p_scale)
        # Σ_j codes <= 1/p_scale + T (each code exceeds its real value by < 1)
        p_sum = min(t_len * p_max, int(1 / p_scale) + t_len + 1)
        lo, hi = p_sum * min(x.lo, 0), p_sum * max(x.hi, 0)
        out_dtype = IntType.for_range(lo, hi)
        attrs.update({
            "heads": heads, "head_dim": dh, "tokens": t_len,
            "q_index": idx["q"], "k_index": idx["k"], "v_index": idx["v"], "out_index": out_index,
            "score_dtype": IntType.for_range(s_lo, s_hi),
            "p_min": p_min, "p_max": p_max, "p_dtype": IntType.for_range(p_min, p_max),
            "p_rounding": normalize_rounding(qp.rounding),
        })
        d = heads * dh
        src = self.add("attention", x, (1, t_len, d), out_dtype, attrs, node.name)
        out_scale = np.full(d, float(p_scale * scale["v"]), dtype=np.float64)
        return _Tensor(node.output[0], self.shape_of(node.output[0]), (1, t_len, d), True, out_dtype,
                       lo, hi, out_scale, src, layout="tc")

    def layernorm(self, node, x: _Tensor) -> _Tensor:
        """LayerNormalization over the channels, followed by a Quant."""
        mw = self.mw
        rank = len(mw.get_tensor_shape(node.input[0]))
        if int(_attr(node, "axis", -1)) not in (-1, rank - 1):
            raise UnsupportedOperatorError(node.op_type, node.name, "Only normalisation over the last axis "
                                           "is supported.")
        if x.layout != "tc" and x.pixels != 1:
            raise UnsupportedOperatorError(node.op_type, node.name, "LayerNormalization of an image is not "
                                           "mapped (only of a sequence (T, C) or of a vector).")
        nxt = _single_consumer(mw, node.output[0])
        if nxt is None or nxt.op_type != "Quant" or nxt.input[0] != node.output[0]:
            raise UnsupportedOperatorError(node.op_type, node.name, "LayerNormalization must be followed by a "
                                           "Quant node (e.g. a Brevitas QuantIdentity).")
        n = x.channels
        if x.perm is not None:
            raise UnsupportedOperatorError(node.op_type, node.name, "LayerNormalization of a flattened image.")
        consts = []
        for k, default in ((1, 1.0), (2, 0.0)):
            v = _constant(mw, node.input[k])[0] if len(node.input) > k and node.input[k] else np.float32(default)
            if v is None:
                raise UnsupportedOperatorError(node.op_type, node.name, "Scale and bias must be constants.")
            consts.append(_per_channel(np.asarray(v, dtype=np.float32), n, f"LayerNormalization '{node.name}'"))
        gamma, beta = consts
        qp = _quant_params(mw, nxt)
        s_y = _per_channel(qp.scale, n, f"Scale of Quant node '{nxt.name}'")
        eps = to_fraction(float(np.float32(_attr(node, "epsilon", 1e-5))))
        s_x = to_fraction(x.uniform_scale(f"Node '{node.name}'"))
        a = [to_fraction(float(gamma[i])) / to_fraction(float(s_y[i])) for i in range(n)]
        b = [to_fraction(float(beta[i])) / to_fraction(float(s_y[i])) for i in range(n)]
        attrs = layernorm_params(eps, s_x, n, x.lo, x.hi, a, b)
        attrs.update({"rounding": normalize_rounding(qp.rounding), "q_min": qp.qmin, "q_max": qp.qmax})
        src = self.add("layernorm", x, x.stream, qp.dtype, attrs, node.name)
        return _Tensor(nxt.output[0], self.shape_of(nxt.output[0]), x.stream, x.spatial, qp.dtype,
                       qp.qmin, qp.qmax, s_y.astype(np.float64), src, layout=x.layout)

    def reduce_mean(self, node, x: _Tensor) -> _Tensor:
        """ReduceMean over the time axis of a sequence → global_pool."""
        rank = len(self.mw.get_tensor_shape(node.input[0]))
        axes = _attr(node, "axes", None)
        if axes is None and len(node.input) > 1 and node.input[1]:
            axes = [int(v) for v in np.asarray(self.mw.get_initializer(node.input[1])).reshape(-1)]
        axes = sorted(int(a) % rank for a in (axes or []))
        if x.layout != "tc" or axes != [rank - 2]:
            raise UnsupportedOperatorError(node.op_type, node.name, "Only the mean over the time axis of a "
                                           "sequence (T, C) is mapped.")
        y = self.global_pool(node, x)
        return replace(y, spatial=False, layout="")

    def gather(self, node, x: _Tensor) -> _Tensor:
        """Gather of one time step of a sequence (e.g. the last one) → ``crop``."""
        if x.layout != "tc":
            raise UnsupportedOperatorError("Gather", node.name, "Only gathering a time step of a sequence "
                                           "is supported.")
        axis = int(_attr(node, "axis", 0))
        axis = axis + 3 if axis < 0 else axis
        idx = self.mw.get_initializer(node.input[1])
        if axis != 1 or idx is None or np.size(idx) != 1:
            raise UnsupportedOperatorError("Gather", node.name, "Only one constant index on the time axis "
                                           "is supported.")
        _, t_len, c = x.stream
        t = int(np.asarray(idx).reshape(-1)[0]) % t_len
        src = self.add("crop", x, (1, 1, c), x.dtype, {"begin": (0, t)}, node.name)
        return replace(x, name=node.output[0], onnx_shape=self.shape_of(node.output[0]), stream=(1, 1, c),
                       spatial=False, src=src, layout="")

    def _linear_tail(self, node, x: _Tensor, q_w, s_w_out, bias_f, out_hw, cur: str,
                     rep: int = 1) -> _Tensor:
        """Fuse [Add|Sub|Mul|Div const | BatchNorm]... [Relu] [Quant] after a MatMul / Conv.

        *rep* > 1: the rows are *rep* groups of the ONNX output channels (a
        transposed convolution computes every pixel of an upsampling block at
        once), so per-channel constants are repeated *rep* times."""
        mw = self.mw
        out_f = q_w.shape[0]

        def chan(values, what):
            v = np.asarray(values).reshape(-1)
            if rep > 1 and v.size * rep == out_f:
                return np.tile(v, rep)
            return _per_channel(v, out_f, what)
        q_w, s_x = self._input_unit(node, x, q_w)

        # ---- affine chain: real = a · (s_x·s_w·Σwx) + b ----------------------
        a = [Fraction(1)] * out_f
        b = [Fraction(0)] * out_f
        if bias_f is not None:
            bv = chan(bias_f, f"Bias of node '{node.name}'")
            b = [Fraction(float(v)) for v in bv]
        nxt = _single_consumer(mw, cur)
        while nxt is not None:
            op = nxt.op_type
            if op in ("Add", "Sub", "Mul", "Div") and cur in nxt.input[:2]:
                other = nxt.input[1] if nxt.input[0] == cur else nxt.input[0]
                cf, cq = _constant(mw, other)
                if cf is None or (op in ("Sub", "Div") and nxt.input[0] != cur):
                    break
                c = [Fraction(float(v)) for v in chan(_dequantized(cf, cq),
                                                              f"Constant of node '{nxt.name}'")]
                if op == "Add":
                    b = [bj + cj for bj, cj in zip(b, c)]
                elif op == "Sub":
                    b = [bj - cj for bj, cj in zip(b, c)]
                elif op == "Mul":
                    a = [aj * cj for aj, cj in zip(a, c)]
                    b = [bj * cj for bj, cj in zip(b, c)]
                else:
                    if any(cj == 0 for cj in c):
                        raise QONNXImportError(f"Node '{nxt.name}': division by zero.")
                    a = [aj / cj for aj, cj in zip(a, c)]
                    b = [bj / cj for bj, cj in zip(b, c)]
            elif op == "BatchNormalization" and nxt.input[0] == cur:
                vals = [_constant(mw, t)[0] for t in nxt.input[1:5]]
                if any(v is None for v in vals):
                    raise UnsupportedOperatorError(op, nxt.name, "BatchNorm parameters must be constant.")
                gamma, beta, mean, var = (np.asarray(v, dtype=np.float32).reshape(-1) for v in vals)
                eps = np.float32(_attr(nxt, "epsilon", 1e-5))
                k = (gamma / np.sqrt(var + eps)).astype(np.float32)
                off = chan((beta - mean * k).astype(np.float32), f"BatchNorm '{nxt.name}'")
                k = chan(k, f"BatchNorm '{nxt.name}'")
                a = [aj * Fraction(float(kj)) for aj, kj in zip(a, k)]
                b = [bj * Fraction(float(kj)) + Fraction(float(oj)) for bj, kj, oj in zip(b, k, off)]
            else:
                break
            cur, nxt = nxt.output[0], _single_consumer(mw, nxt.output[0])

        q_w = q_w.astype(np.int64).copy()
        acc_unit = []
        for j in range(out_f):
            if a[j] == 0:
                raise QONNXImportError(f"Node '{node.name}': channel {j} is scaled by zero.")
            if a[j] < 0:
                q_w[j] = -q_w[j]
            acc_unit.append(abs(a[j]) * s_x * to_fraction(s_w_out[j]))

        relu = False
        if nxt is not None and nxt.op_type == "Relu":
            relu = True
            cur, nxt = nxt.output[0], _single_consumer(mw, nxt.output[0])

        unit = list(acc_unit)        # real value of one Σ w·x step, per channel

        # ---- bias in accumulator units ---------------------------------------
        # A bias that is not an integer multiple of the accumulator scale gets F
        # fractional bits:  acc = (Σ w·x) · 2^F + round(b / unit · 2^F)
        bias = np.zeros(out_f, dtype=np.int64)
        frac_bits = 0
        bias_exact = True
        if any(bj != 0 for bj in b):
            v = [b[j] / acc_unit[j] for j in range(out_f)]
            while frac_bits < self.max_bias_frac_bits and any((vj * (1 << frac_bits)).denominator != 1 for vj in v):
                frac_bits += 1
            scaled = [vj * (1 << frac_bits) for vj in v]
            bias_exact = all(s.denominator == 1 for s in scaled)
            bias[:] = [round(s) for s in scaled]
        acc_unit = [u / (1 << frac_bits) for u in acc_unit]

        # ---- accumulator range ------------------------------------------------
        in_f = q_w.shape[1]
        w_dtype = IntType.for_range(min(int(q_w.min()), 0), max(int(q_w.max()), 0), signed=True)
        if x.dtype.bits + 1 + w_dtype.bits + int(in_f).bit_length() + frac_bits > _MAX_ACC_BITS:
            raise QONNXImportError(f"Node '{node.name}': accumulator would exceed {_MAX_ACC_BITS} bits.")
        t_lo, t_hi = q_w * x.lo, q_w * x.hi
        acc_hi = (np.maximum(t_lo, t_hi).sum(axis=1) << frac_bits) + bias
        acc_lo = (np.minimum(t_lo, t_hi).sum(axis=1) << frac_bits) + bias
        lo, hi = int(acc_lo.min()), int(acc_hi.max())
        # Partial sums stay inside [s_lo, s_hi] because every input range contains 0.
        s_lo = int(np.minimum(t_lo, t_hi).sum(axis=1).min())
        s_hi = int(np.maximum(t_lo, t_hi).sum(axis=1).max())
        sum_bits = max(IntType.for_range(s_lo, s_hi, signed=True).bits,
                       x.dtype.bits + 1 + w_dtype.bits)              # product never truncated
        acc_bits = max(IntType.for_range(lo, hi, signed=True).bits, sum_bits + frac_bits)
        if acc_bits > _MAX_ACC_BITS:
            raise QONNXImportError(f"Node '{node.name}': accumulator would exceed {_MAX_ACC_BITS} bits.")
        acc_dtype = IntType(acc_bits, True)
        if relu:
            lo, hi = max(lo, 0), max(hi, 0)

        # ---- optional output Quant (requantisation) -----------------------------
        requant = None
        if nxt is not None and nxt.op_type in ("Quant", "BipolarQuant") and nxt.input[0] == cur:
            qp = _quant_params(mw, nxt)
            s_y = chan(qp.scale, f"Scale of Quant node '{nxt.name}'")
            requant = self._requant_params(qp, [acc_unit[j] / to_fraction(s_y[j]) for j in range(out_f)])
            out_dtype = qp.dtype
            lo = max(qp.qmin, 0) if relu else qp.qmin
            hi = qp.qmax
            out_scale = s_y.astype(np.float64)
            cur = nxt.output[0]
            if self._use_thresholds(qp, requant["exact"] and bias_exact,
                                    f"linear_{self.counters.get('linear', 0)}"):
                s_los = np.minimum(t_lo, t_hi).sum(axis=1)
                s_his = np.maximum(t_lo, t_hi).sum(axis=1)
                thr, base = self._thresholds(unit, b, [to_fraction(v) for v in s_y],
                                             requant["rounding"], lo, hi, s_los, s_his)
                t_min = min([int(s_los.min())] + [int(v) for v in thr.reshape(-1)])
                t_max = max([int(s_his.max())] + [int(v) for v in thr.reshape(-1)])
                acc_bits = max(IntType.for_range(t_min, t_max, signed=True).bits, sum_bits)
                src = self.add("linear", x, (*out_hw, out_f), out_dtype, {
                    "weight": q_w,
                    "bias": np.zeros(out_f, dtype=np.int64),
                    "bias_exact": True,
                    "bias_frac_bits": 0,
                    "weight_dtype": w_dtype,
                    "sum_dtype": IntType(sum_bits, True),
                    "acc_dtype": IntType(acc_bits, True),
                    "relu": False,
                    "requant": None,
                    "thresholds": thr,
                    "threshold_base": base,
                    "rounding": requant["rounding"],
                }, node.name)
                return _Tensor(cur, self.shape_of(cur), (*out_hw, out_f), x.spatial or out_hw != (1, 1),
                               out_dtype, lo, hi, out_scale, src, layout=x.layout)
        else:
            out_dtype = IntType.for_range(lo, hi)
            out_scale = np.array([float(u) for u in acc_unit])

        out_stream = (*out_hw, out_f)
        src = self.add("linear", x, out_stream, out_dtype, {
            "weight": q_w,
            "bias": bias,
            "bias_exact": bias_exact,
            "bias_frac_bits": frac_bits,
            "weight_dtype": w_dtype,
            "sum_dtype": IntType(sum_bits, True),
            "acc_dtype": acc_dtype,
            "relu": relu,
            "requant": requant,
        }, node.name)
        return _Tensor(cur, self.shape_of(cur), out_stream, x.spatial or out_hw != (1, 1),
                       out_dtype, lo, hi, out_scale, src, layout=x.layout)

    @staticmethod
    def _input_unit(node, x: _Tensor, q_w):
        """Per-tensor scale of the input of a linear stage.  Per-channel input
        scales (e.g. after a Concat of differently quantised tensors) that are
        small integer multiples of a common step are folded into the weight
        columns; returns ``(weights, step)``."""
        if np.all(x.scale == x.scale[0]):
            return q_w, to_fraction(float(x.scale[0]))
        fr = [to_fraction(v) for v in x.scale]
        den = math.lcm(*(v.denominator for v in fr))
        nums = [v.numerator * (den // v.denominator) for v in fr]
        g = math.gcd(*nums)
        m = np.array([n // g for n in nums], dtype=np.int64)
        if int(m.max()).bit_length() > MAX_ALIGN_BITS:
            x.uniform_scale(f"Node '{node.name}'")              # raises the usual error
        return np.asarray(q_w, dtype=np.int64) * m[None, :], Fraction(g, den)

    def _use_thresholds(self, qp: _QuantParams, exact: bool, stage: str) -> bool:
        choice = self.thresholds_of.get(stage, self.thresholds)
        if choice is False or qp.bits > MAX_THRESHOLD_BITS:
            return False
        if choice is True:
            return True
        return not exact and qp.bits <= AUTO_THRESHOLD_BITS

    @staticmethod
    def _thresholds(unit, bias, s_y, rounding, out_lo, out_hi, s_los, s_his):
        """Per-channel thresholds on the raw sum S = Σ w·x.

        ``out = base[j] + #{k : S >= T[j][k]}``.  Thresholds that every
        reachable S passes are folded into ``base``; the rows are padded to
        the same length with ``s_hi + 1``, which no reachable S reaches.
        """
        rows, base = [], []
        for j in range(len(unit)):
            t = quant_thresholds(unit[j], bias[j], s_y[j], rounding, out_lo, out_hi)
            s_lo, s_hi = int(s_los[j]), int(s_his[j])
            base.append(out_lo + sum(1 for v in t if v <= s_lo))
            rows.append([v for v in t if s_lo < v <= s_hi])
        n = max(1, max(len(r) for r in rows))
        thr = np.array([r + [int(s_his[j]) + 1] * (n - len(r)) for j, r in enumerate(rows)],
                       dtype=np.int64).reshape(len(rows), n)
        return thr, np.array(base, dtype=np.int64)

    def _requant_params(self, qp: _QuantParams, ratios) -> dict:
        mults, shifts, exact = [], [], True
        for r in ratios:
            m, n, ex = requant_multiplier(r, self.max_mult_bits)
            mults.append(m)
            shifts.append(n)
            exact &= ex
        return {
            "multiplier": np.array(mults, dtype=np.int64),
            "shift": np.array(shifts, dtype=np.int64),
            "rounding": normalize_rounding(qp.rounding),
            "clip_min": qp.qmin,
            "clip_max": qp.qmax,
            "exact": exact,
        }

    # ---- pooling ----------------------------------------------------------------

    def pool(self, node, x: _Tensor) -> _Tensor:
        op = node.op_type
        nd = len(x.onnx_shape) - 1
        kernel = _ints(node, "kernel_shape", [1] * nd)
        strides = _ints(node, "strides", [1] * nd)
        pads = _ints(node, "pads", [0] * (2 * nd))
        if int(_attr(node, "ceil_mode", 0)):
            raise UnsupportedOperatorError(op, node.name, "ceil_mode=1 is not supported.")
        if op == "AveragePool" and any(pads):
            raise UnsupportedOperatorError(op, node.name, "AveragePool with padding is not supported.")
        if op == "MaxPool" and len(node.output) > 1 and node.output[1]:
            raise UnsupportedOperatorError(op, node.name, "The Indices output is not supported.")
        win, (ho, wo), (kh, kw) = self._window(node, x, kernel, strides, pads, x.lo, node.name)
        k = kh * kw
        c = x.channels
        if op == "MaxPool":
            dtype, lo, hi, scale = x.dtype, x.lo, x.hi, x.scale
            mode = "max"
        else:
            lo, hi = x.lo * k, x.hi * k
            dtype = IntType.for_range(lo, hi)
            scale = x.scale / k
            mode = "sum"
        if win.src == x.src:                      # 1x1 window, stride 1: identity
            return replace(x, name=node.output[0], onnx_shape=self.shape_of(node.output[0]),
                           lo=lo, hi=hi, scale=scale, dtype=dtype if mode == "max" else x.dtype)
        src = self.add("pool", win, (ho, wo, c), dtype, {"mode": mode, "window": k}, node.name)
        return _Tensor(node.output[0], self.shape_of(node.output[0]), (ho, wo, c), True,
                       dtype, lo, hi, scale, src)

    def global_pool(self, node, x: _Tensor) -> _Tensor:
        if not x.spatial:
            raise UnsupportedOperatorError(node.op_type, node.name, "Expected an image / sequence input.")
        n = x.pixels
        c = x.channels
        if node.op_type == "GlobalMaxPool":
            raise UnsupportedOperatorError(node.op_type, node.name, "GlobalMaxPool is not mapped yet.")
        lo, hi = x.lo * n, x.hi * n
        dtype = IntType.for_range(lo, hi)
        scale = x.scale / n
        src = self.add("global_pool", x, (1, 1, c), dtype, {"mode": "sum"}, node.name)
        return _Tensor(node.output[0], self.shape_of(node.output[0]), (1, 1, c), True,
                       dtype, lo, hi, scale, src)

    def pad(self, node, x: _Tensor) -> _Tensor:
        mode = str(_attr(node, "mode", "constant"))
        init = self.mw.get_initializer(node.input[1]) if len(node.input) > 1 and node.input[1] else None
        pads = [int(p) for p in (init if init is not None else _attr(node, "pads", []))]
        value = 0.0
        if len(node.input) > 2 and node.input[2]:
            v = self.mw.get_initializer(node.input[2])
            value = float(np.asarray(v).reshape(-1)[0]) if v is not None else None
        if mode != "constant" or value != 0.0:
            raise UnsupportedOperatorError("Pad", node.name, "Only constant zero padding is supported.")
        rank = len(pads) // 2
        begin, end = pads[:rank], pads[rank:]
        nd = len(x.onnx_shape) - 1
        if any(begin[:rank - nd]) or any(end[:rank - nd]):
            raise UnsupportedOperatorError("Pad", node.name, "Only spatial dimensions can be padded.")
        begin, end = begin[rank - nd:], end[rank - nd:]
        if nd == 1:
            t, l, b, r = 0, begin[0], 0, end[0]
        else:
            t, l, b, r = begin[0], begin[1], end[0], end[1]
        h, w, c = x.stream
        out = (h + t + b, w + l + r, c)
        src = self.add("pad", x, out, x.dtype, {"pads": (t, l, b, r), "value": 0}, node.name)
        return replace(x, name=node.output[0], onnx_shape=self.shape_of(node.output[0]), stream=out,
                       src=src, lo=min(x.lo, 0), hi=max(x.hi, 0))

    def slice(self, node, x: _Tensor) -> _Tensor:
        """Slice of the spatial axes (step 1) → ``crop``: e.g. the "chomp"
        that makes a symmetrically padded convolution causal, or the last
        time step of a sequence."""
        if not x.spatial:
            raise UnsupportedOperatorError("Slice", node.name, "Only slicing an image / sequence is supported.")
        rank = len(x.onnx_shape) + 1
        vals = []
        for i in range(1, 5):
            t = node.input[i] if len(node.input) > i and node.input[i] else None
            v = self.mw.get_initializer(t) if t else None
            if t and v is None:
                raise UnsupportedOperatorError("Slice", node.name, "starts / ends / axes / steps must be constant.")
            vals.append(None if v is None else [int(a) for a in np.asarray(v).reshape(-1)])
        starts, ends, axes, steps = vals
        axes = axes if axes is not None else list(range(len(starts)))
        steps = steps if steps is not None else [1] * len(starts)
        dims = (1,) + tuple(x.onnx_shape)
        nd = rank - 2
        h, w, c = x.stream
        begin, size = [0, 0], [h, w]                     # (row, column) kept
        for s, e, a, st in zip(starts, ends, axes, steps):
            a = a + rank if a < 0 else a
            if st != 1:
                raise UnsupportedOperatorError("Slice", node.name, "Only step 1 is supported.")
            lo, hi = slice(s, e).indices(dims[a])[:2]
            if a < 2:
                if (lo, hi) != (0, dims[a]):
                    raise UnsupportedOperatorError("Slice", node.name,
                                                   "Only the spatial axes can be sliced (not batch or channels).")
                continue
            k = (a - 2) + (2 - nd)                       # 1-D: the only axis is the column
            if hi <= lo:
                raise QONNXImportError(f"Slice '{node.name}' is empty.")
            begin[k], size[k] = lo, hi - lo
        out = (size[0], size[1], c)
        if out == tuple(x.stream):
            return replace(x, name=node.output[0], onnx_shape=self.shape_of(node.output[0]))
        src = self.add("crop", x, out, x.dtype, {"begin": tuple(begin)}, node.name)
        return replace(x, name=node.output[0], onnx_shape=self.shape_of(node.output[0]), stream=out, src=src)

    # ---- shape ops --------------------------------------------------------------

    def reshape(self, node, x: _Tensor) -> _Tensor:
        new_shape = self.shape_of(node.output[0])
        if int(prod(new_shape)) != int(prod(x.onnx_shape)):
            raise QONNXImportError(f"Node '{node.name}' ({node.op_type}) changes the number of elements.")
        if x.spatial and new_shape == x.onnx_shape:
            return replace(x, name=node.output[0])
        if x.spatial and x.pixels > 1:
            if len(new_shape) > 1 and new_shape[0] != x.onnx_shape[0]:
                raise UnsupportedOperatorError(node.op_type, node.name,
                                               "Only flattening an image to a vector is supported.")
            if len(new_shape) > 1:
                raise UnsupportedOperatorError(node.op_type, node.name,
                                               f"Reshape of an image to {new_shape} is not supported.")
            # Stream element (h, w, c) is ONNX element c·H·W + h·W + w.
            h, w, c = x.stream
            hh, ww, cc = np.meshgrid(np.arange(h), np.arange(w), np.arange(c), indexing="ij")
            perm = (cc * h * w + hh * w + ww).reshape(-1)
            src = self.add("flatten", x, (1, 1, h * w * c), x.dtype, {}, node.name)
            return _Tensor(node.output[0], new_shape, (1, 1, h * w * c), False, x.dtype, x.lo, x.hi,
                           np.tile(x.scale, h * w), src, perm)
        if len(new_shape) in (2, 3) and int(prod(new_shape[1:])) > 1 and _feeds_spatial(self.mw, node.output[0]):
            # a vector that image ops read: one beat → H·W pixel beats.  Stream
            # pixel p, channel c is ONNX element c·H·W + p of the image.
            c, (h, w) = int(new_shape[0]), _hw(new_shape[1:])
            n = h * w
            where = np.arange(c * n) if x.perm is None else np.argsort(x.perm)
            pp, cc = np.meshgrid(np.arange(n), np.arange(c), indexing="ij")
            order = where[(cc * n + pp).reshape(-1)]
            scale = x.scale[order].reshape(n, c)
            if np.any(scale != scale[0]):
                raise QONNXImportError(f"Node '{node.name}' ({node.op_type}): the vector has scales that "
                                       "differ between the pixels of an image channel; quantise it per "
                                       "tensor (or per image channel) before reshaping.")
            src = self.add("unflatten", x, (h, w, c), x.dtype, {"order": order}, node.name)
            return _Tensor(node.output[0], new_shape, (h, w, c), True, x.dtype, x.lo, x.hi,
                           scale[0].astype(np.float64), src)
        # A vector (or a 1x1 image) stays one beat.
        return replace(x, name=node.output[0], onnx_shape=new_shape, spatial=False)

    # ---- joins ------------------------------------------------------------------

    def _same_layout(self, node, xs: list, what: str, channels: bool = True) -> None:
        a = xs[0]
        for b in xs[1:]:
            same_hw = tuple(a.stream[:2]) == tuple(b.stream[:2])
            if not same_hw or a.spatial != b.spatial or (channels and a.channels != b.channels):
                raise UnsupportedOperatorError(
                    node.op_type, node.name,
                    f"{what} of tensors streamed as {a.stream} and {b.stream}: the inputs must have "
                    "the same shape (no broadcasting).")
            if channels and ((a.perm is None) != (b.perm is None)
                             or (a.perm is not None and not np.array_equal(a.perm, b.perm))):
                raise UnsupportedOperatorError(node.op_type, node.name,
                                               f"{what} of tensors flattened in different orders.")

    def add_tensors(self, node, xs: list) -> _Tensor:
        """Add of K tensors [Relu] [Quant] → one ``add`` stage.

        Per channel, the input scales are written as integer multiples of a
        common step u: ``s_k = mult_k · u``, so ``acc = Σ mult_k · q_k`` is
        exact with scale u; a following Quant requantises it like a linear
        stage.  Unrelated scales (factors of more than ``MAX_ALIGN_BITS``
        bits) need that Quant: the factors then approximate ``s_k / s_y``
        with ``max_mult_bits`` of precision."""
        mw = self.mw
        shapes = {self.shape_of(t) for t in node.input if t}
        if len(shapes) != 1:
            raise UnsupportedOperatorError("Add", node.name,
                                           f"Inputs of shapes {sorted(shapes)}: broadcasting is not supported.")
        self._same_layout(node, xs, "Add")
        c = xs[0].channels
        cur = node.output[0]
        nxt = _single_consumer(mw, cur)
        relu = False
        if nxt is not None and nxt.op_type == "Relu":
            relu, cur = True, nxt.output[0]
            nxt = _single_consumer(mw, cur)
        qp = None
        if nxt is not None and nxt.op_type in ("Quant", "BipolarQuant") and nxt.input[0] == cur:
            qp = _quant_params(mw, nxt)
            cur = nxt.output[0]

        scales = [[to_fraction(v) for v in x.scale] for x in xs]
        mult = np.zeros((len(xs), c), dtype=object)
        unit = []
        for ch in range(c):
            s = [sk[ch] for sk in scales]
            den = math.lcm(*(v.denominator for v in s))
            nums = [v.numerator * (den // v.denominator) for v in s]
            g = math.gcd(*nums)
            unit.append(Fraction(g, den))
            for k, nk in enumerate(nums):
                mult[k, ch] = nk // g
        exact = max(int(m) for m in mult.reshape(-1)).bit_length() <= MAX_ALIGN_BITS
        requant = None
        if qp is not None:
            s_y = _per_channel(qp.scale, self._onnx_channels(xs[0]), f"Scale of Quant node '{nxt.name}'")
            s_y = [to_fraction(v) for v in self._stream_channels(xs[0], s_y)]
            if exact:
                requant = self._requant_params(qp, [unit[ch] / s_y[ch] for ch in range(c)])
            else:
                shifts = []
                for ch in range(c):
                    ratios = [scales[k][ch] / s_y[ch] for k in range(len(xs))]
                    # factors m_k ≈ r_k·2^n: the sum is off by at most Σ|q_k| / 2^(n+1)
                    # output LSBs.  Aim at 2^-40, as far as the accumulator allows (an
                    # input with a wide integer range, e.g. a raw accumulator, needs
                    # many fractional bits).
                    mags = [max(abs(x.lo), abs(x.hi), 1) for x in xs]
                    n_ = sum(mags).bit_length() + 40
                    while n_ > 0 and sum(max(1, round(r * (1 << n_))) * m
                                         for r, m in zip(ratios, mags)) >= 1 << (_MAX_ACC_BITS - 2):
                        n_ -= 1
                    shifts.append(n_)
                    for k, r in enumerate(ratios):
                        mult[k, ch] = max(1, round(r * (1 << n_)))
                requant = {"multiplier": np.ones(c, dtype=np.int64), "shift": np.array(shifts, dtype=np.int64),
                           "rounding": normalize_rounding(qp.rounding), "clip_min": qp.qmin,
                           "clip_max": qp.qmax, "exact": False}
        elif not exact:
            raise QONNXImportError(
                f"Add '{node.name}': the input scales have no small common unit "
                f"(e.g. {[float(sk[0]) for sk in scales]}); quantise the sum with a Quant node after "
                "the Add, or give both inputs the same quantiser.")
        mult = mult.astype(np.int64)

        # accumulator: every term and partial sum must fit
        lo = hi = 0
        t_lo = np.zeros(c, dtype=np.int64)
        t_hi = np.zeros(c, dtype=np.int64)
        for k, x in enumerate(xs):
            t_lo = t_lo + mult[k] * x.lo
            t_hi = t_hi + mult[k] * x.hi
            lo = min(lo, int((mult[k] * x.lo).min()), int(t_lo.min()))
            hi = max(hi, int((mult[k] * x.hi).max()), int(t_hi.max()))
        if IntType.for_range(lo, hi, signed=True).bits > _MAX_ACC_BITS:
            raise QONNXImportError(f"Add '{node.name}': accumulator would exceed {_MAX_ACC_BITS} bits.")
        acc_dtype = IntType.for_range(lo, hi, signed=True)
        a_lo, a_hi = int(t_lo.min()), int(t_hi.max())
        if relu:
            a_lo, a_hi = max(a_lo, 0), max(a_hi, 0)
        if requant is not None:
            out_dtype = qp.dtype
            o_lo, o_hi = (max(qp.qmin, 0) if relu else qp.qmin), qp.qmax
            out_scale = np.array([float(v) for v in s_y])
        else:
            out_dtype = IntType.for_range(a_lo, a_hi)
            o_lo, o_hi = a_lo, a_hi
            out_scale = np.array([float(u) for u in unit])
        src = self.add("add", xs, xs[0].stream, out_dtype,
                       {"mult": mult, "acc_dtype": acc_dtype, "relu": relu, "requant": requant}, node.name)
        return replace(xs[0], name=cur, onnx_shape=self.shape_of(cur), dtype=out_dtype, lo=o_lo, hi=o_hi,
                       scale=out_scale, src=src)

    def concat(self, node, xs: list) -> _Tensor:
        """Concat along the channel axis → one ``concat`` stage."""
        rank = len(self.shape_of(node.input[0])) + 1
        axis = int(_attr(node, "axis", 1))
        axis = axis + rank if axis < 0 else axis
        if axis != 1:
            raise UnsupportedOperatorError("Concat", node.name,
                                           f"Concat on axis {axis}: only the channel axis (1) is supported.")
        self._same_layout(node, xs, "Concat", channels=False)
        h, w = xs[0].stream[:2]
        ch = sum(x.channels for x in xs)
        lo, hi = min(x.lo for x in xs), max(x.hi for x in xs)
        dtype = IntType.for_range(lo, hi)
        perm = None
        if any(x.perm is not None for x in xs):
            parts, off = [], 0
            for x in xs:
                parts.append((x.perm if x.perm is not None else np.arange(x.channels)) + off)
                off += x.channels
            perm = np.concatenate(parts)
        src = self.add("concat", xs, (h, w, ch), dtype, {}, node.name)
        out = node.output[0]
        return _Tensor(out, self.shape_of(out), (h, w, ch), xs[0].spatial, dtype, lo, hi,
                       np.concatenate([x.scale for x in xs]), src, perm)

    # ---- elementwise chains ----------------------------------------------------

    def elementwise(self, node, x: _Tensor) -> _Tensor:
        """A chain of elementwise ops: relu, requant or lut."""
        mw = self.mw
        chain = [node]
        cur = node.output[0]
        while chain[-1].op_type not in ("Quant", "BipolarQuant"):
            nxt = _single_consumer(mw, cur)
            if nxt is None or nxt.op_type not in _ELEMENTWISE_OPS or not self._unary(nxt, cur):
                break
            chain.append(nxt)
            cur = nxt.output[0]
        ops = [n.op_type for n in chain]

        if ops == ["Relu"]:
            src = self.add("relu", x, x.stream, x.dtype, {}, node.name)
            return replace(x, name=cur, onnx_shape=self.shape_of(cur), src=src,
                           lo=max(x.lo, 0), hi=max(x.hi, 0))
        if ops[-1] not in ("Quant", "BipolarQuant"):
            raise UnsupportedOperatorError(
                ops[-1], chain[-1].name,
                f"The elementwise chain {ops} must end with a Quant node to be mapped "
                "(it becomes a lookup table).")
        qp = _quant_params(mw, chain[-1])
        c = x.channels
        s_y = self._stream_channels(x, _per_channel(qp.scale, self._onnx_channels(x),
                                                    f"Scale of Quant node '{chain[-1].name}'"))
        if ops in (["Quant"], ["Relu", "Quant"]):
            relu = ops[0] == "Relu"
            ratios = [to_fraction(x.scale[i]) / to_fraction(s_y[i]) for i in range(c)]
            if (not relu and all(r == 1 for r in ratios) and qp.qmin <= x.lo and x.hi <= qp.qmax
                    and qp.dtype.bits >= x.dtype.bits):
                # the same scale and a range that holds every input value: nothing changes
                return replace(x, name=cur, onnx_shape=self.shape_of(cur))
            attrs = self._requant_params(qp, ratios)
            attrs["relu"] = relu
            src = self.add("requant", x, x.stream, qp.dtype, attrs, chain[-1].name)
            lo_out = max(qp.qmin, 0) if relu else qp.qmin
        else:
            tables, table_of = self._lut_tables(chain, x, qp)
            src = self.add("lut", x, x.stream, qp.dtype,
                           {"tables": tables, "table_of": table_of, "in_lo": x.lo}, chain[0].name)
            lo_out = int(tables[np.unique(table_of)].min())
        return replace(x, name=cur, onnx_shape=self.shape_of(cur), src=src, dtype=qp.dtype,
                       lo=lo_out, hi=qp.qmax, scale=s_y.astype(np.float64))

    def _unary(self, node, cur: str) -> bool:
        """True if *node* uses *cur* as its only non-constant input."""
        if node.op_type in ("Quant", "BipolarQuant"):
            return node.input[0] == cur
        for t in node.input:
            if t and t != cur and _constant(self.mw, t)[0] is None:
                return False
        return cur in node.input

    @staticmethod
    def _onnx_channels(x: _Tensor) -> int:
        """Size of the axis per-channel constants refer to: C of an image,
        every element of a vector."""
        if x.layout == "tc":
            return int(x.onnx_shape[-1])
        return int(x.onnx_shape[0]) if x.spatial else int(prod(x.onnx_shape))

    @staticmethod
    def _stream_channels(x: _Tensor, per_onnx: np.ndarray) -> np.ndarray:
        """Per-ONNX-channel values → per-stream-channel values."""
        v = np.asarray(per_onnx)
        return v[x.perm] if x.perm is not None else v

    def _lut_tables(self, chain, x: _Tensor, qp: _QuantParams):
        """Run the chain with qonnx on every input value of every channel."""
        from qonnx.core.modelwrapper import ModelWrapper
        from qonnx.core.onnx_exec import execute_onnx
        from qonnx.transformation.infer_shapes import InferShapes

        n_vals = x.hi - x.lo + 1
        if n_vals > MAX_LUT_ENTRIES:
            raise UnsupportedOperatorError(
                chain[0].op_type, chain[0].name,
                f"Input range of {n_vals} values is too large for a lookup table "
                f"(max {MAX_LUT_ENTRIES}); quantise the input of this activation to fewer bits.")
        c_onnx = self._onnx_channels(x)
        scale_onnx = x.scale if x.spatial else x.onnx_channel_scale()
        q = np.arange(x.lo, x.hi + 1, dtype=np.float64)
        vals = (q[:, None] * scale_onnx[None, :]).astype(np.float32)          # (values, C)
        if x.spatial:
            vals = vals.reshape(n_vals, c_onnx, *([1] * (len(x.onnx_shape) - 1)))
        else:
            vals = vals.reshape(n_vals, *x.onnx_shape)

        inits, names = [], set()
        for n in chain:
            for t in n.input:
                if t and t not in names and self.mw.get_initializer(t) is not None:
                    inits.append(onnx.numpy_helper.from_array(self.mw.get_initializer(t), t))
                    names.add(t)
                elif t and t not in names and t != chain[0].input[0]:
                    prod_node = self.mw.find_producer(t)      # Quant-wrapped constant
                    if prod_node is not None and prod_node not in chain:
                        raise UnsupportedOperatorError(n.op_type, n.name, "Non-constant operand in the chain.")
        out = chain[-1].output[0]
        graph = helper.make_graph(
            [copy.deepcopy(n) for n in chain], "lut_eval",
            [helper.make_tensor_value_info(chain[0].input[0], onnx.TensorProto.FLOAT, list(vals.shape))],
            [helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT, None)],
            initializer=inits,
        )
        model = helper.make_model(graph, opset_imports=list(self.mw.model.opset_import))
        model.ir_version = self.mw.model.ir_version
        sub = ModelWrapper(model).transform(InferShapes())
        y = np.asarray(execute_onnx(sub, {chain[0].input[0]: vals})[out], dtype=np.float64)
        y = y.reshape(n_vals, c_onnx)
        s_y_onnx = _per_channel(qp.scale, c_onnx, "Quant scale").astype(np.float64)
        table_onnx = np.rint(y / s_y_onnx[None, :]).astype(np.int64)          # (values, C)
        if x.perm is not None:
            table_onnx = table_onnx[:, x.perm]
        tables, table_of, seen = [], [], {}
        for ch in range(x.channels):
            key = table_onnx[:, ch].tobytes()
            if key not in seen:
                seen[key] = len(tables)
                tables.append(table_onnx[:, ch].copy())
            table_of.append(seen[key])
        return np.array(tables, dtype=np.int64), np.array(table_of, dtype=np.int64)


# ---------------------------------------------------------------------------
# Network input
# ---------------------------------------------------------------------------

def _feeds_spatial(mw, tensor: str) -> bool:
    """True if *tensor* reaches an image op, through elementwise ops and joins."""
    todo, seen = [tensor], set()
    while todo:
        t = todo.pop()
        for n in mw.find_consumers(t) or []:
            if n.op_type in _SPATIAL_OPS:
                return True
            if (n.op_type in _ELEMENTWISE_OPS or n.op_type in ("Concat", "Identity")) \
                    and n.name not in seen:
                seen.add(n.name)
                todo.extend(n.output[:1])
    return False


def _clamped(thresholds, lo: int, hi: int) -> list[int]:
    """Thresholds as seen by integers in ``[lo, hi]``."""
    return [min(max(int(v), lo), hi + 1) for v in thresholds]


def _feeds_sequence(mw, tensor: str) -> bool:
    """True if *tensor* reaches a layer that reads a sequence (T, C): a
    recurrent layer, a MatMul, attention, LayerNormalization, a mean over
    time, through elementwise ops and Transposes."""
    todo, seen = [tensor], set()
    while todo:
        t = todo.pop()
        for n in mw.find_consumers(t) or []:
            if n.op_type in _SEQUENCE_OPS:
                return True
            if (n.op_type in _ELEMENTWISE_OPS or n.op_type == "Transpose") and n.name not in seen:
                seen.add(n.name)
                todo.extend(n.output[:1])
    return False


def _nearest_index(n: int, factor: int, ctm: str, nearest_mode: str):
    """Input index of every output position of a nearest-neighbour Resize
    by *factor* along an axis of *n* pixels (ONNX formulas); None for an
    unknown mode."""
    out = n * factor
    x = np.arange(out, dtype=np.float64)
    if ctm in ("half_pixel", "pytorch_half_pixel"):
        v = (x + 0.5) / factor - 0.5 if (out > 1 or ctm == "half_pixel") else np.zeros(out)
    elif ctm == "asymmetric":
        v = x / factor
    elif ctm == "tf_half_pixel_for_nn":
        v = (x + 0.5) / factor
    elif ctm == "align_corners":
        v = x * (n - 1) / (out - 1) if out > 1 else np.zeros(out)
    else:
        return None
    tie = v - np.floor(v) == 0.5
    if nearest_mode == "floor":
        i = np.floor(v)
    elif nearest_mode == "ceil":
        i = np.ceil(v)
    elif nearest_mode == "round_prefer_floor":
        i = np.where(tie, np.floor(v), np.floor(v + 0.5))
    elif nearest_mode == "round_prefer_ceil":
        i = np.where(tie, np.ceil(v), np.floor(v + 0.5))
    else:
        return None
    return np.clip(i, 0, n - 1).astype(np.int64)


def _network_input(mw) -> _Tensor:
    """Quantised view of the graph input."""
    in_name = mw.graph.input[0].name
    shape = _strip_batch(mw.get_tensor_shape(in_name))
    first = _single_consumer(mw, in_name)

    def make(name, dtype, lo, hi, scale):
        if len(shape) == 2 and _feeds_sequence(mw, name):          # a sequence (T, C)
            stream = (1, int(shape[0]), int(shape[1]))
            return _Tensor(name, shape, stream, True, dtype, lo, hi,
                           np.full(stream[2], scale, dtype=np.float64), "__input__", layout="tc")
        spatial = len(shape) in (2, 3) and _feeds_spatial(mw, name)
        if spatial:
            h, w = _hw(shape[1:])
            stream = (h, w, int(shape[0]))
        else:
            stream = (1, 1, int(prod(shape)))
        return _Tensor(name, shape, stream, spatial, dtype, lo, hi,
                       np.full(stream[2], scale, dtype=np.float64), "__input__")

    if first is not None and first.op_type in ("Quant", "BipolarQuant") and first.input[0] == in_name:
        qp = _quant_params(mw, first)
        if np.size(qp.scale) != 1:
            raise QONNXImportError(
                f"Input Quant '{first.name}': only a per-tensor input scale is supported."
            )
        return make(first.output[0], qp.dtype, qp.qmin, qp.qmax, float(qp.scale.reshape(-1)[0]))

    # FINN-style: input annotated with an integer DataType and no Quant node.
    dt = mw.get_tensor_datatype(in_name)
    if dt is not None and dt.is_integer() and dt.bitwidth() > 1:
        it = IntType(int(dt.bitwidth()), bool(dt.signed()))
        return make(in_name, it, int(dt.min()), int(dt.max()), 1.0)

    raise QONNXImportError(
        "The network input must be quantised: the first node should be a Quant node "
        "(e.g. Brevitas QuantIdentity) or the input must carry an integer QONNX DataType."
    )


def _input_rounding(mw) -> str:
    first = _single_consumer(mw, mw.graph.input[0].name)
    if first is not None and first.op_type == "Quant":
        return normalize_rounding(str(_attr(first, "rounding_mode", "ROUND")))
    return "ROUND"


# ---------------------------------------------------------------------------
# Main importer
# ---------------------------------------------------------------------------

def from_qonnx(
    model,
    name: str | None = None,
    max_mult_bits: int = 32,
    max_bias_frac_bits: int = 16,
    thresholds="auto",
) -> IRGraph:
    """
    Convert a QONNX model into an ``IRGraph``.

    Parameters
    ----------
    model : str | os.PathLike | onnx.ModelProto | qonnx ModelWrapper
        The quantised network.
    name : str, optional
        Prefix for the generated VHDL entities.  Defaults to the ONNX graph
        name, sanitised into a VHDL identifier.
    max_mult_bits : int
        Precision of the fixed-point requantisation multiplier used when a
        scale ratio is not a power of two (default 32).
    max_bias_frac_bits : int
        Maximum fractional accumulator bits used to represent a bias that is
        not an integer multiple of the accumulator scale (e.g. a float bias
        or a folded BatchNorm).  0 rounds such biases to the nearest integer.
    thresholds : "auto" | bool
        Implement the bias + [ReLU] + Quant after a linear / conv layer as
        per-channel integer thresholds on the accumulator (``2^bits - 1``
        comparisons, like FINN's MultiThreshold) instead of a fixed-point
        multiplier.  Thresholds are exact for any scale and bias (folded
        BatchNorm included).  ``"auto"`` (default) uses them when the
        multiplier form would be approximate and the output has at most
        ``AUTO_THRESHOLD_BITS`` (4) bits; ``True`` whenever the output has at
        most ``MAX_THRESHOLD_BITS`` (8) bits; ``False`` never.  A dict
        ``{linear_stage_name: "auto" | bool}`` chooses per stage (missing
        stages: ``"auto"``); this is how a :class:`~digitalify.Plan` sets it.

    Raises
    ------
    UnsupportedOperatorError
        For operators / patterns without a hardware mapping.
    QONNXImportError
        For quantisation schemes that cannot be expressed in integer hardware.
    """
    mw = load_qonnx(model)
    _attention.rewrite_attention(mw)
    out_name = mw.graph.output[0].name
    in_name = mw.graph.input[0].name
    x = _network_input(mw)

    ir = IRGraph(
        name=vhdl_identifier(name or mw.graph.name or "network"),
        input_shape=x.onnx_shape,
        input_stream=x.stream,
        input_dtype=x.dtype,
        input_range=(x.lo, x.hi),
        input_scale=float(x.scale[0]),
        input_rounding=_input_rounding(mw),
        input_layout=x.layout,
    )
    b = _Builder(mw, ir, max_mult_bits, max_bias_frac_bits, thresholds)

    # Visit the nodes in topological order; a builder method may fuse a chain
    # of single-consumer nodes after the one it is given.
    avail = {x.name: x}
    done = set()
    if x.name != in_name:
        done.add(mw.find_producer(x.name).name)          # the input Quant
    for node in mw.graph.node:
        if node.name in done:
            continue
        dynamic = [t for t in node.input if t and (t in avail or _constant(mw, t)[0] is None)]
        if not dynamic:
            continue                                   # weight quantiser or other constant
        missing = [t for t in dynamic if t not in avail]
        if missing:
            raise QONNXImportError(f"Node '{node.name}' ({node.op_type}) reads {missing}, which no "
                                   "mapped stage produces.")
        xs = [avail[t] for t in dynamic]
        op = node.op_type
        if len(xs) > 1:
            if op == "Add":
                y = b.add_tensors(node, xs)
            elif op == "Concat":
                y = b.concat(node, xs)
            else:
                raise UnsupportedOperatorError(op, node.name, f"{op} of {len(xs)} tensors is not mapped "
                                               "(only Add and Concat join branches).")
        elif op in _PASSTHROUGH_OPS:
            y = b.reshape(node, xs[0])
        elif op in ("MatMul", "Gemm"):
            y = b.linear(node, xs[0])
        elif op == "Conv":
            y = b.conv(node, xs[0])
        elif op == "ConvTranspose":
            y = b.conv_transpose(node, xs[0])
        elif op in ("Resize", "Upsample"):
            y = b.resize(node, xs[0])
        elif op == "QuantLSTMCell":
            y = b.lstm(node, xs[0])
        elif op == "Gather":
            y = b.gather(node, xs[0])
        elif op == "Transpose":
            y = b.transpose(node, xs[0])
        elif op == _attention.OP_TYPE:
            y = b.attention(node, xs[0])
        elif op == "LayerNormalization":
            y = b.layernorm(node, xs[0])
        elif op == "ReduceMean":
            y = b.reduce_mean(node, xs[0])
        elif op in ("MaxPool", "AveragePool"):
            y = b.pool(node, xs[0])
        elif op in ("GlobalAveragePool", "GlobalMaxPool"):
            y = b.global_pool(node, xs[0])
        elif op == "Pad":
            y = b.pad(node, xs[0])
        elif op == "Slice":
            y = b.slice(node, xs[0])
        elif op == "Concat":
            y = replace(xs[0], name=node.output[0], onnx_shape=b.shape_of(node.output[0]))
        elif op in _ELEMENTWISE_OPS:
            y = b.elementwise(node, xs[0])
        else:
            raise UnsupportedOperatorError(op, node.name)
        # mark the fused chain: single consumers from this node's output to y
        done.add(node.name)
        t = node.output[0]
        while t != y.name:
            nxt = _single_consumer(mw, t)
            if nxt is None:
                break
            done.add(nxt.name)
            t = nxt.output[0]
        avail[y.name] = y
        avail.update(b.extra)
        b.extra = {}

    if out_name not in avail:
        raise QONNXImportError(f"The graph output '{out_name}' is not produced by the mapped stages.")
    x = avail[out_name]
    if not ir.nodes:
        raise QONNXImportError("The model contains no computation to map to hardware.")
    dead = [n.name for n in ir.nodes if n.name != x.src and not ir.consumers(n.name)]
    if dead or x.src != ir.nodes[-1].name:
        raise QONNXImportError(f"Stage(s) {dead} do not reach the graph output: every branch must "
                               "end in the output.")

    ir.output_shape = x.onnx_shape
    ir.output_stream = x.stream
    ir.output_layout = x.layout
    ir.output_dtype = x.dtype
    ir.output_scale = np.tile(np.asarray(x.scale, dtype=np.float64), x.pixels)
    insert_fifos(ir)
    return ir
