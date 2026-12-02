"""
Build small QONNX MLPs with ``onnx.helper`` — no PyTorch / Brevitas needed.

The graphs follow the structure Brevitas emits with ``export_qonnx``:

    global_in ─ Quant ─ MatMul(Quant(W)) ─ Add(b) ─ Relu ─ Quant ─ MatMul ... ─ global_out

Useful for tests, examples and for trying the flow before a real model exists.

>>> from digitalify.testing.qonnx_builder import make_mlp
>>> model = make_mlp([16, 8, 4], weight_bits=4, act_bits=6)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

QONNX_DOMAIN = "qonnx.custom_op.general"


def _per_layer(v, n: int) -> list:
    if isinstance(v, Sequence) and not isinstance(v, str):
        if len(v) != n:
            raise ValueError(f"expected {n} values, got {len(v)}")
        return list(v)
    return [v] * n


def make_mlp(
    layer_sizes: Sequence[int],
    *,
    input_bits: int = 8,
    input_signed: bool = True,
    weight_bits: int | Sequence[int] = 8,
    act_bits: int | Sequence[int] = 8,
    output_bits: int = 8,
    output_quant: bool = True,
    relu: bool = True,
    bias: bool = True,
    quantized_bias: bool = True,
    per_channel: bool = False,
    pow2_scales: bool = True,
    use_gemm: bool = False,
    rounding_mode: str = "ROUND",
    input_shape: Sequence[int] | None = None,
    seed: int = 0,
    name: str = "mlp",
) -> onnx.ModelProto:
    """
    Build a quantised multi-layer perceptron as a QONNX ``ModelProto``.

    Parameters
    ----------
    layer_sizes : [in, hidden..., out]
    input_bits, input_signed : input quantiser.
    weight_bits : per-model or per-layer weight bit-width (signed, narrow range).
    act_bits : per-model or per-hidden-layer activation bit-width.  Hidden
        activations are unsigned when ``relu`` is True.
    output_bits, output_quant : quantiser on the final layer (signed); with
        ``output_quant=False`` the last layer outputs its raw accumulator.
    relu : ReLU after every hidden layer.
    bias, quantized_bias : add a bias; when ``quantized_bias`` it is an exact
        multiple of ``s_in * s_w`` (Brevitas ``Int32Bias`` style).
    per_channel : per-output-channel weight scales.
    pow2_scales : power-of-two scales (bit-exact hardware) vs arbitrary floats.
    use_gemm : emit ``Gemm`` (transB=1, bias as C) instead of ``MatMul``+``Add``.
    rounding_mode : rounding mode of the activation / output Quant nodes.
    input_shape : optional multi-dimensional input shape (batch excluded) whose
        product equals ``layer_sizes[0]``; a ``Flatten`` node is inserted.
    """
    rng = np.random.default_rng(seed)
    n_layers = len(layer_sizes) - 1
    w_bits = _per_layer(weight_bits, n_layers)
    a_bits = _per_layer(act_bits, max(n_layers - 1, 1))

    nodes, inits = [], []

    def const(name, value, dtype=np.float32):
        inits.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def scale_value(shape=()):
        if pow2_scales:
            v = 2.0 ** -rng.integers(2, 7, size=shape)
        else:
            v = rng.uniform(0.01, 0.2, size=shape)
        return np.asarray(v, dtype=np.float32)

    def quant(inp, out, scale, bits, signed, narrow, rounding="ROUND"):
        tag = out
        nodes.append(helper.make_node(
            "Quant",
            [inp, const(f"{tag}_scale", scale), const(f"{tag}_zeropt", 0.0),
             const(f"{tag}_bitwidth", float(bits))],
            [out], domain=QONNX_DOMAIN, name=f"Quant_{tag}",
            signed=int(signed), narrow=int(narrow), rounding_mode=rounding,
        ))
        return out

    in_dims = list(input_shape) if input_shape is not None else [layer_sizes[0]]
    if int(np.prod(in_dims)) != layer_sizes[0]:
        raise ValueError("input_shape does not match layer_sizes[0]")

    x = "global_in"
    s_x = scale_value()
    x = quant(x, "inp_q", s_x, input_bits, input_signed, False)
    if input_shape is not None and len(in_dims) > 1:
        nodes.append(helper.make_node("Flatten", [x], ["inp_flat"], axis=1, name="Flatten_0"))
        x = "inp_flat"

    for li in range(n_layers):
        fin, fout = layer_sizes[li], layer_sizes[li + 1]
        last = li == n_layers - 1

        # Weights: float values, quantised by a Quant node (signed, narrow).
        s_w = scale_value((1, fout) if per_channel else ())
        w = rng.normal(0.0, 0.5, size=(fin, fout)).astype(np.float32) * (2 ** (w_bits[li] - 2)) * s_w
        if use_gemm:   # Gemm with transB=1 takes B as (out, in)
            wq = quant(const(f"W{li}", w.T), f"W{li}_q", s_w.T if per_channel else s_w,
                       w_bits[li], True, True)
        else:
            wq = quant(const(f"W{li}", w), f"W{li}_q", s_w, w_bits[li], True, True)

        b_name = None
        if bias:
            acc_scale = (s_x * s_w).reshape(-1)
            if quantized_bias:
                b = rng.integers(-64, 64, size=fout) * acc_scale
            else:
                b = rng.normal(0.0, 1.0, size=fout) * 16 * acc_scale
            b_name = const(f"b{li}", b.astype(np.float32))

        y = f"mm{li}"
        if use_gemm:
            ins = [x, wq] + ([b_name] if b_name else [])
            nodes.append(helper.make_node("Gemm", ins, [y], transB=1, name=f"Gemm_{li}"))
        else:
            nodes.append(helper.make_node("MatMul", [x, wq], [y], name=f"MatMul_{li}"))
            if b_name:
                nodes.append(helper.make_node("Add", [y, b_name], [f"add{li}"], name=f"Add_{li}"))
                y = f"add{li}"

        if not last:
            if relu:
                nodes.append(helper.make_node("Relu", [y], [f"relu{li}"], name=f"Relu_{li}"))
                y = f"relu{li}"
            s_a = scale_value()
            x = quant(y, f"act{li}_q", s_a, a_bits[li], not relu, False, rounding_mode)
            s_x = s_a
        else:
            if output_quant:
                quant(y, "global_out", scale_value(), output_bits, True, False, rounding_mode)
            else:
                nodes.append(helper.make_node("Identity", [y], ["global_out"], name="Identity_out"))

    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("global_in", TensorProto.FLOAT, [1, *in_dims])],
        [helper.make_tensor_value_info("global_out", TensorProto.FLOAT, [1, layer_sizes[-1]])],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13), helper.make_opsetid(QONNX_DOMAIN, 1)],
        producer_name="digitalify.testing.qonnx_builder",
    )
    model.ir_version = 8
    return model


def make_cnn(
    input_shape: Sequence[int],
    layers: Sequence[dict],
    *,
    input_bits: int = 8,
    input_signed: bool = True,
    weight_bits: int = 4,
    act_bits: int = 6,
    seed: int = 0,
    name: str = "cnn",
) -> onnx.ModelProto:
    """
    Build a quantised network over an image ``(C, H, W)`` or a sequence
    ``(C, L)`` as a QONNX ``ModelProto`` (NCHW, as Brevitas exports it).

    Each entry of *layers* is a dict with a ``type`` key:

    * ``conv``: ``out``, ``kernel`` (3), ``stride`` (1), ``pad`` (0, or
      ``(begin, end)``), ``dilation`` (1), ``causal`` (False: pad
      ``(kernel - 1) · dilation`` at the beginning only), ``groups`` (1),
      ``bias`` (True), ``bn`` (False: BatchNormalization after the conv),
      ``relu`` (True), ``bits`` (output Quant bits; ``None`` = no Quant).
    * ``slice``: ``start`` (0), ``end``: Slice of the last axis (e.g. the
      "chomp" of a TCN, ``end=-n``, or its last time step, ``start=-1``).
    * ``convt``: ConvTranspose: ``out``, ``kernel`` (2), ``stride`` (= kernel),
      ``pad`` (0), ``output_padding`` (0), ``bias``, ``bn``, ``relu``, ``bits``
      as for ``conv``.
    * ``upsample``: Resize, nearest neighbour by ``scale`` (2); ``ctm`` and
      ``nearest_mode`` (default "asymmetric" / "floor", as PyTorch exports).
    * ``unflatten``: Reshape of a vector to ``shape`` (e.g. ``(C, H, W)``).
    * ``lstm``: a Brevitas ``QuantLSTMCell`` on a sequence ``(T, C)`` (the
      input shape is then ``(T, C)``, batch first): ``hidden``, ``cifg``
      (False), ``quant`` (``{quantiser: (scale, bits, signed)}`` overriding
      the defaults: 8 bits, sigmoids at 1/255, the rest powers of two).
    * ``last``: Gather of the last time step of a sequence.
    * ``attention``: Brevitas-style multi-head self-attention on a sequence
      ``(T, D)`` (batch first): ``heads`` (2), QKV projection (MatMul + Add),
      Slice / Reshape / Transpose into heads, Q divided by sqrt(D / heads),
      Quant of Q, K, V (``qkv_scale``, 2^-5, 8 bits), Softmax, Quant at 1/255
      (8 bits unsigned), the weighted sum of V, Quant (``out_scale``, 2^-5)
      and the output projection (no Quant, like Brevitas' default; ``bits``
      adds one).  The input must come out of a Quant.
    * ``layernorm``: LayerNormalization over the last axis (``eps`` 1e-5,
      random gamma / beta) followed by a Quant (``bits``, ``scale`` 2^-5).
    * ``mean_tokens``: ReduceMean over the time axis of a sequence.
    * ``linear``: ``out``, ``bias``, ``relu``, ``bits`` - on a flat tensor,
      or on every time step of a sequence ``(T, C)``.
    * ``maxpool`` / ``avgpool``: ``kernel`` (2), ``stride`` (= kernel), ``pad`` (0).
    * ``gap``: GlobalAveragePool.
    * ``flatten``: Flatten (axis 1).
    * ``act``: ``fn`` (ONNX op, e.g. "Sigmoid", "Tanh", "LeakyRelu"), ``bits``,
      ``signed`` (True): activation followed by a Quant.
    * ``quant``: ``bits``, ``signed``, ``scale``: a standalone Quant.
    * ``block``: two branches from the same tensor joined again: ``body``
      (list of layers), ``shortcut`` (list of layers; empty = identity),
      ``merge`` ("add" or "concat"), then ``relu`` and a Quant of ``bits``
      bits (``scale``: its scale; defaults: ReLU and ``act_bits`` after an
      add, nothing after a concat).  A residual block, or an inception-like
      module with ``merge="concat"``; blocks nest.

    Scales are powers of two unless BatchNorm or average pooling make the
    arithmetic non-dyadic.
    """
    rng = np.random.default_rng(seed)
    nodes, inits = [], []
    counter = [0]

    def const(name, value):
        inits.append(numpy_helper.from_array(np.asarray(value, dtype=np.float32), name))
        return name

    def uid(prefix):
        counter[0] += 1
        return f"{prefix}{counter[0]}"

    def pow2(lo=2, hi=6):
        return np.float32(2.0 ** -int(rng.integers(lo, hi + 1)))

    def quant(inp, scale, bits, signed, narrow=False, out=None):
        out = out or uid("q")
        nodes.append(helper.make_node(
            "Quant", [inp, const(f"{out}_s", scale), const(f"{out}_z", 0.0),
                      const(f"{out}_b", float(bits))],
            [out], domain=QONNX_DOMAIN, name=f"Quant_{out}",
            signed=int(signed), narrow=int(narrow), rounding_mode="ROUND"))
        act_scale[out] = np.float32(scale)
        return out

    def lstm(spec, x, shape):
        """A Brevitas-style ``QuantLSTMCell`` on a sequence ``(T, C)``."""
        from digitalify.frontend.lstm_cell import DOMAIN, GATES, QUANTIZERS
        t_len, c_in = shape
        hid = spec["hidden"]
        cifg = bool(spec.get("cifg", False))
        q_specs = {   # (scale, bits, signed)
            "output": (2.0 ** -7, 8, True), "cell_state": (2.0 ** -7, 8, True),
            "input_acc": (2.0 ** -5, 8, True), "forget_acc": (2.0 ** -5, 8, True),
            "cell_acc": (2.0 ** -5, 8, True), "output_acc": (2.0 ** -5, 8, True),
            "input_sigmoid": (1 / 255, 8, False), "forget_sigmoid": (1 / 255, 8, False),
            "cell_tanh": (2.0 ** -7, 8, True), "output_sigmoid": (1 / 255, 8, False),
            "hidden_state_tanh": (2.0 ** -7, 8, True)}
        q_specs.update(spec.get("quant", {}))
        # Brevitas quantises the input with the layer's io quantiser, the
        # output's: x and h share a scale
        s_out, b_out, sg_out = q_specs["output"]
        x = quant(x, np.float32(s_out), b_out, sg_out)
        ins = [x]
        zero = const(uid("h0"), np.zeros((1, hid)))
        ins += [zero, zero]
        w_in, w_hid, biases = [], [], []
        for g in GATES:
            s_w = pow2(5, 7)
            for cols, store in ((c_in, w_in), (hid, w_hid)):
                w = rng.integers(-(2 ** (weight_bits - 1)) + 1, 2 ** (weight_bits - 1), size=(hid, cols)) * s_w
                store.append(quant(const(uid("W"), w), s_w, weight_bits, True, narrow=True))
            biases.append(const(uid("b"), rng.integers(-64, 64, size=hid) * s_w * 2.0 ** -3))
        ins += w_in + w_hid + biases
        attrs = {"batch_first": 1, "reverse_input": 0, "cifg": int(cifg)}
        for name in QUANTIZERS:
            scale, bits, signed = q_specs[name]
            ins += [const(uid("qs"), np.float32(scale)), const(uid("qz"), 0.0), const(uid("qb"), float(bits))]
            attrs[f"{name}_signed"] = int(signed)
            attrs[f"{name}_narrow"] = 0
            attrs[f"{name}_rounding_mode"] = "ROUND"
        y = uid("lstm")
        nodes.append(helper.make_node("QuantLSTMCell", ins, [y, uid("h_last"), uid("c_last")], domain=DOMAIN,
                                      name=f"QuantLSTMCell_{y}", **attrs))
        act_scale[y] = np.float32(q_specs["output"][0])
        return y, [t_len, hid]

    act_scale = {}           # scale of every Quant output
    opset = [13]

    def int_const(value):
        name = uid("i")
        inits.append(numpy_helper.from_array(np.asarray(value, dtype=np.int64), name))
        return name

    def node(op, ins, prefix, **attrs):
        y = uid(prefix)
        nodes.append(helper.make_node(op, ins, [y], name=f"{op}_{y}", **attrs))
        return y

    def attention(spec, x, shape):
        """Multi-head self-attention as Brevitas exports it (batch first)."""
        t_len, d = shape
        heads = spec.get("heads", 2)
        dh = d // heads
        if dh * heads != d:
            raise ValueError("attention: the width must be a multiple of the heads")
        if x not in act_scale:
            raise ValueError("attention: the input must be the output of a Quant")
        s_in = act_scale[x]
        s_qkv = np.float32(spec.get("qkv_scale", 2.0 ** -5))
        s_w = pow2(5, 7)
        w = rng.integers(-(2 ** (weight_bits - 1)) + 1, 2 ** (weight_bits - 1), size=(d, 3 * d)) * s_w
        z = node("MatMul", [x, quant(const(uid("W"), w), s_w, weight_bits, True, narrow=True)], "mm")
        z = node("Add", [z, const(uid("b"), rng.integers(-256, 256, size=3 * d) * s_w * s_in)], "add")
        parts = []
        for k, perm in enumerate(((0, 2, 1, 3), (0, 2, 3, 1), (0, 2, 1, 3))):     # q, k^T, v
            y = node("Slice", [z, int_const([k * d]), int_const([(k + 1) * d]), int_const([-1])], "slice")
            y = node("Reshape", [y, int_const([1, t_len, heads, dh])], "reshape")
            y = node("Transpose", [y], "tr", perm=list(perm))
            if k == 0:
                y = node("Div", [y, const(uid("sqrt"), np.float32(np.sqrt(dh)))], "div")
            parts.append(quant(y, s_qkv, 8, True))
        sc = node("MatMul", parts[:2], "scores")
        p = node("Softmax", [sc], "softmax", axis=-1)
        p = quant(p, np.float32(1 / 255), 8, False)
        o = node("MatMul", [p, parts[2]], "ctx")
        o = node("Transpose", [o], "tr", perm=[0, 2, 1, 3])
        o = node("Reshape", [o, int_const([1, t_len, d])], "reshape")
        s_o = np.float32(spec.get("out_scale", 2.0 ** -5))
        o = quant(o, s_o, 8, True)
        s_w = pow2(5, 7)
        w = rng.integers(-(2 ** (weight_bits - 1)) + 1, 2 ** (weight_bits - 1), size=(d, d)) * s_w
        y = node("MatMul", [o, quant(const(uid("W"), w), s_w, weight_bits, True, narrow=True)], "mm")
        y = node("Add", [y, const(uid("b"), rng.integers(-256, 256, size=d) * s_w * s_o)], "add")
        if spec.get("bits") is not None:
            y = quant(y, pow2(2, 4), spec["bits"], True)
        return y, shape

    def apply(spec, x, shape, out_name=None):
        """Append one layer; returns the new tensor name and shape."""
        kind = spec["type"]
        if kind == "conv":
            c_in, nd = shape[0], len(shape) - 1
            c_out, groups = spec["out"], spec.get("groups", 1)
            k, st, pd = spec.get("kernel", 3), spec.get("stride", 1), spec.get("pad", 0)
            dil = spec.get("dilation", 1)
            if spec.get("causal"):
                pd = ((k - 1) * dil, 0)
            pb, pe = pd if isinstance(pd, (tuple, list)) else (pd, pd)
            s_w = pow2(3, 6)
            w = rng.integers(-(2 ** (weight_bits - 1)) + 1, 2 ** (weight_bits - 1),
                             size=(c_out, c_in // groups, *([k] * nd))) * s_w
            wq = quant(const(uid("W"), w), s_w, weight_bits, True, narrow=True)
            ins = [x, wq]
            if spec.get("bias", True):
                ins.append(const(uid("b"), rng.integers(-32, 32, size=c_out) * s_w * 2.0 ** -3))
            y = uid("conv")
            nodes.append(helper.make_node(
                "Conv", ins, [y], name=f"Conv_{y}", kernel_shape=[k] * nd, strides=[st] * nd,
                pads=[pb] * nd + [pe] * nd, group=groups, dilations=[dil] * nd))
            shape = [c_out] + [(d + pb + pe - (k - 1) * dil - 1) // st + 1 for d in shape[1:]]
            x = y
            if spec.get("bn"):
                bn = [const(uid("bn"), v) for v in (
                    rng.uniform(0.5, 1.5, c_out), rng.uniform(-0.5, 0.5, c_out),
                    rng.uniform(-0.5, 0.5, c_out), rng.uniform(0.5, 2.0, c_out))]
                y = uid("bn")
                nodes.append(helper.make_node("BatchNormalization", [x, *bn], [y], name=f"BN_{y}",
                                              epsilon=1e-5))
                x = y
        elif kind == "convt":
            c_in, nd = shape[0], len(shape) - 1
            c_out = spec["out"]
            k, st = spec.get("kernel", 2), spec.get("stride", spec.get("kernel", 2))
            pd, op_ = spec.get("pad", 0), spec.get("output_padding", 0)
            s_w = pow2(3, 6)
            w = rng.integers(-(2 ** (weight_bits - 1)) + 1, 2 ** (weight_bits - 1),
                             size=(c_in, c_out, *([k] * nd))) * s_w
            wq = quant(const(uid("W"), w), s_w, weight_bits, True, narrow=True)
            ins = [x, wq]
            if spec.get("bias", True):
                ins.append(const(uid("b"), rng.integers(-32, 32, size=c_out) * s_w * 2.0 ** -3))
            y = uid("convt")
            nodes.append(helper.make_node(
                "ConvTranspose", ins, [y], name=f"ConvT_{y}", kernel_shape=[k] * nd, strides=[st] * nd,
                pads=[pd] * (2 * nd), output_padding=[op_] * nd))
            shape = [c_out] + [(d - 1) * st - 2 * pd + k + op_ for d in shape[1:]]
            x = y
            if spec.get("bn"):
                bn = [const(uid("bn"), v) for v in (
                    rng.uniform(0.5, 1.5, c_out), rng.uniform(-0.5, 0.5, c_out),
                    rng.uniform(-0.5, 0.5, c_out), rng.uniform(0.5, 2.0, c_out))]
                y = uid("bn")
                nodes.append(helper.make_node("BatchNormalization", [x, *bn], [y], name=f"BN_{y}",
                                              epsilon=1e-5))
                x = y
        elif kind == "lstm":
            return lstm(spec, x, shape)
        elif kind == "attention":
            return attention(spec, x, shape)
        elif kind == "layernorm":
            opset[0] = max(opset[0], 17)
            d = shape[-1]
            y = node("LayerNormalization", [x, const(uid("gamma"), rng.uniform(0.5, 1.5, d)),
                                            const(uid("beta"), rng.uniform(-0.5, 0.5, d))],
                     "ln", axis=-1, epsilon=float(spec.get("eps", 1e-5)))
            return quant(y, np.float32(spec.get("scale", 2.0 ** -5)), spec.get("bits", act_bits), True,
                         out=out_name), shape
        elif kind == "mean_tokens":
            return node("ReduceMean", [x], "mean", axes=[1], keepdims=0), shape[1:]
        elif kind == "last":
            y = uid("gather")
            idx = uid("idx")
            inits.append(numpy_helper.from_array(np.array(-1, dtype=np.int64), idx))
            nodes.append(helper.make_node("Gather", [x, idx], [y], axis=1, name=f"Gather_{y}"))
            return y, shape[1:]
        elif kind == "upsample":
            s = spec.get("scale", 2)
            nd = len(shape) - 1
            y = uid("up")
            scales = uid("scales")
            inits.append(numpy_helper.from_array(np.array([1.0, 1.0] + [float(s)] * nd, dtype=np.float32),
                                                 scales))
            nodes.append(helper.make_node(
                "Resize", [x, "", scales], [y], name=f"Resize_{y}", mode="nearest",
                coordinate_transformation_mode=spec.get("ctm", "asymmetric"),
                nearest_mode=spec.get("nearest_mode", "floor")))
            return y, [shape[0]] + [d * s for d in shape[1:]]
        elif kind == "unflatten":
            new = list(spec["shape"])
            y = uid("reshape")
            sh = uid("shape")
            inits.append(numpy_helper.from_array(np.array([1] + new, dtype=np.int64), sh))
            nodes.append(helper.make_node("Reshape", [x, sh], [y], name=f"Reshape_{y}"))
            return y, new
        elif kind == "linear":
            fin = shape[-1] if len(shape) == 2 else int(np.prod(shape))      # per time step on a sequence
            fout = spec["out"]
            s_w = pow2(3, 6)
            w = rng.integers(-(2 ** (weight_bits - 1)) + 1, 2 ** (weight_bits - 1), size=(fin, fout)) * s_w
            wq = quant(const(uid("W"), w), s_w, weight_bits, True, narrow=True)
            y = uid("mm")
            nodes.append(helper.make_node("MatMul", [x, wq], [y], name=f"MatMul_{y}"))
            x = y
            if spec.get("bias", True):
                y = uid("add")
                nodes.append(helper.make_node(
                    "Add", [x, const(uid("b"), rng.integers(-32, 32, size=fout) * s_w * 2.0 ** -3)],
                    [y], name=f"Add_{y}"))
                x = y
            shape = shape[:-1] + [fout] if len(shape) == 2 else [fout]
        elif kind in ("maxpool", "avgpool"):
            nd = len(shape) - 1
            k = spec.get("kernel", 2)
            st = spec.get("stride", k)
            pd = spec.get("pad", 0)
            y = uid("pool")
            nodes.append(helper.make_node(
                "MaxPool" if kind == "maxpool" else "AveragePool", [x], [y], name=f"Pool_{y}",
                kernel_shape=[k] * nd, strides=[st] * nd, pads=[pd] * (2 * nd)))
            shape = [shape[0]] + [(d + 2 * pd - k) // st + 1 for d in shape[1:]]
            return y, shape
        elif kind == "slice":
            n = shape[-1]
            start, end = spec.get("start", 0), spec.get("end", n)
            y = uid("slice")
            idx = []
            for tag, v in (("st", start), ("en", end), ("ax", len(shape))):
                idx.append(uid(tag))
                inits.append(numpy_helper.from_array(np.array([v], dtype=np.int64), idx[-1]))
            nodes.append(helper.make_node("Slice", [x, *idx], [y], name=f"Slice_{y}"))
            lo, hi = slice(start, end).indices(n)[:2]
            return y, shape[:-1] + [hi - lo]
        elif kind == "gap":
            y = uid("gap")
            nodes.append(helper.make_node("GlobalAveragePool", [x], [y], name=f"GAP_{y}"))
            return y, [shape[0]] + [1] * (len(shape) - 1)
        elif kind == "flatten":
            y = uid("flat")
            nodes.append(helper.make_node("Flatten", [x], [y], axis=1, name=f"Flatten_{y}"))
            return y, [int(np.prod(shape))]
        elif kind == "act":
            y = uid("act")
            attrs = {"alpha": 0.125} if spec["fn"] == "LeakyRelu" else {}
            nodes.append(helper.make_node(spec["fn"], [x], [y], name=f"Act_{y}", **attrs))
            return quant(y, pow2(2, 5), spec.get("bits", act_bits), spec.get("signed", True), out=out_name), shape
        elif kind == "quant":
            return quant(x, np.float32(spec.get("scale", pow2(1, 4))), spec.get("bits", act_bits),
                         spec.get("signed", True), out=out_name), shape
        elif kind == "block":
            b, b_shape = x, shape
            for sub in spec["body"]:
                b, b_shape = apply(sub, b, b_shape)
            sc, sc_shape = x, shape
            for sub in spec.get("shortcut", []):
                sc, sc_shape = apply(sub, sc, sc_shape)
            merge = spec.get("merge", "add")
            y = uid(merge)
            if merge == "add":
                if b_shape != sc_shape:
                    raise ValueError(f"block: body {b_shape} and shortcut {sc_shape} differ")
                nodes.append(helper.make_node("Add", [b, sc], [y], name=f"Add_{y}"))
                shape = b_shape
            elif merge == "concat":
                nodes.append(helper.make_node("Concat", [b, sc], [y], axis=1, name=f"Concat_{y}"))
                shape = [b_shape[0] + sc_shape[0]] + b_shape[1:]
            else:
                raise ValueError(f"unknown merge {merge!r}")
            x = y
            relu = spec.get("relu", merge == "add")
            bits = spec.get("bits", act_bits if merge == "add" else None)
            if relu:
                y = uid("relu")
                nodes.append(helper.make_node("Relu", [x], [y], name=f"Relu_{y}"))
                x = y
            if bits is not None:
                x = quant(x, np.float32(spec.get("scale", pow2(1, 4))), bits, not relu, out=out_name)
            return x, shape
        else:
            raise ValueError(f"unknown layer type {kind!r}")

        # conv / linear: [ReLU] [Quant]
        relu = spec.get("relu", True)
        if relu:
            y = uid("relu")
            nodes.append(helper.make_node("Relu", [x], [y], name=f"Relu_{y}"))
            x = y
        bits = spec.get("bits", act_bits)
        if bits is not None:
            x = quant(x, pow2(1, 4), bits, not relu, out=out_name)
        return x, shape

    shape = list(input_shape)              # (C, *spatial)
    x = quant("global_in", pow2(), input_bits, input_signed)
    for li, spec in enumerate(layers):
        x, shape = apply(spec, x, shape, "global_out" if li == len(layers) - 1 else None)
    if x != "global_out":
        nodes.append(helper.make_node("Identity", [x], ["global_out"], name="Identity_out"))

    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("global_in", TensorProto.FLOAT, [1, *input_shape])],
        [helper.make_tensor_value_info("global_out", TensorProto.FLOAT, [1, *shape])],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset[0]), helper.make_opsetid(QONNX_DOMAIN, 1)],
        producer_name="digitalify.testing.qonnx_builder",
    )
    model.ir_version = 8
    return model
