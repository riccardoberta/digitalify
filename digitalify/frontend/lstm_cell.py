"""
``QuantLSTMCell``: the node Brevitas exports for a ``QuantLSTM`` layer.

Brevitas (``export_qonnx``) writes a ``brevitas.nn.QuantLSTM`` as one node
of the ``qonnx.custom_op.general`` domain per layer and direction, with the
quantised weights and biases as inputs and the parameters of its eleven
internal quantisers as inputs (scale, zero-point, bit width) and attributes
(signedness, narrow range, rounding).  qonnx itself has no implementation of
that node; :func:`register` adds one, so that qonnx can infer shapes and run
the model (``digitalify.verify``).  :func:`lstm_forward` mirrors Brevitas'
``_QuantLSTMCell`` in float32:

    i = Q_isig(sigmoid(Q_iacc(W_ii x + W_hi h + b_i)))
    f = Q_fsig(sigmoid(Q_facc(W_if x + W_hf h + b_f)))   (CIFG: f = Q_isig(1) - i)
    g = Q_ctanh(tanh(Q_cacc(W_ic x + W_hc h + b_c)))
    o = Q_osig(sigmoid(Q_oacc(W_io x + W_ho h + b_o)))
    c = Q_c(Q_c(f c) + Q_c(i g))
    h = Q_out(o Q_htanh(tanh(c)))

Inputs of the node: ``x``, ``h0``, ``c0``, the input weights ``W_ii, W_if,
W_ic, W_io``, the hidden weights ``W_hi, W_hf, W_hc, W_ho``, the biases
``b_i, b_f, b_c, b_o``, then (scale, zero-point, bit width) of every
quantiser in :data:`QUANTIZERS` order.  Outputs: the hidden states of every
step ``(N, T, H)`` (batch first), the last hidden state and the last cell
state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from onnx import helper

#: The internal quantisers, in the order of their inputs.
QUANTIZERS = ("output", "cell_state", "input_acc", "forget_acc", "cell_acc", "output_acc",
              "input_sigmoid", "forget_sigmoid", "cell_tanh", "output_sigmoid", "hidden_state_tanh")

#: Gates in the order of the weight inputs.
GATES = ("input", "forget", "cell", "output")

#: Index of the first quantiser parameter among the node inputs.
FIRST_QUANT_INPUT = 15

DOMAIN = "qonnx.custom_op.general"


@dataclass(frozen=True)
class QuantSpec:
    """One internal quantiser: ``q = clip(R(x / scale), qmin, qmax)``."""
    scale: float
    bits: int
    signed: bool
    narrow: bool
    rounding: str

    @property
    def qmin(self) -> int:
        if not self.signed:
            return 0
        return -(1 << (self.bits - 1)) + (1 if self.narrow else 0)

    @property
    def qmax(self) -> int:
        return (1 << (self.bits - 1)) - 1 if self.signed else (1 << self.bits) - 1 - (1 if self.narrow else 0)

    def codes(self, x: np.ndarray) -> np.ndarray:
        """Integer codes of float32 values, as Brevitas' IntQuant computes them."""
        from digitalify.quant import round_array
        x = np.asarray(x, dtype=np.float32) / np.float32(self.scale)
        return np.clip(round_array(x, self.rounding), self.qmin, self.qmax).astype(np.int64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Quantised float32 values."""
        return (self.codes(x).astype(np.float32) * np.float32(self.scale)).astype(np.float32)


def _attr(node, name, default):
    for a in node.attribute:
        if a.name == name:
            v = helper.get_attribute_value(a)
            return v.decode() if isinstance(v, bytes) else v
    return default


def quant_specs(node, value_of) -> dict[str, QuantSpec]:
    """The eleven quantisers of a ``QuantLSTMCell`` node; ``value_of(name)``
    returns the constant value of a tensor (or None)."""
    specs = {}
    for k, name in enumerate(QUANTIZERS):
        s, z, b = (value_of(node.input[FIRST_QUANT_INPUT + 3 * k + j]) for j in range(3))
        if s is None or z is None or b is None:
            raise ValueError(f"QuantLSTMCell '{node.name}': the {name} quantiser parameters must be constant.")
        if np.size(s) != 1 or np.any(np.asarray(z) != 0):
            raise ValueError(f"QuantLSTMCell '{node.name}': the {name} quantiser must be per tensor with "
                             "zero-point 0.")
        narrow = _attr(node, f"{name}_narrow", _attr(node, f"{name}_narrow_range", 0))
        specs[name] = QuantSpec(float(np.asarray(s).reshape(-1)[0]), int(np.asarray(b).reshape(-1)[0]),
                                bool(_attr(node, f"{name}_signed", 1)), bool(narrow),
                                str(_attr(node, f"{name}_rounding_mode", "ROUND")).upper())
    return specs


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float32)
    return (np.float32(1) / (np.float32(1) + np.exp(-x))).astype(np.float32)


def _tanh(x):
    return np.tanh(np.asarray(x, dtype=np.float32)).astype(np.float32)


ACTIVATION = {"input": _sigmoid, "forget": _sigmoid, "cell": _tanh, "output": _sigmoid}


def lstm_forward(x, h0, c0, w_in, w_hid, bias, q: dict[str, QuantSpec], *, batch_first=True,
                 reverse=False, cifg=False):
    """Float32 model of Brevitas' quantised LSTM layer.

    *w_in*, *w_hid*, *bias*: dicts gate -> array (``(H, C)``, ``(H, H)``,
    ``(H,)``), already quantised.  Returns ``(y, h_last, c_last)``."""
    x = np.asarray(x, dtype=np.float32)
    if not batch_first:
        x = np.swapaxes(x, 0, 1)
    n, t_len, _ = x.shape
    h = np.broadcast_to(np.asarray(h0, dtype=np.float32), (n, w_hid["input"].shape[0])).copy()
    c = np.broadcast_to(np.asarray(c0, dtype=np.float32), h.shape).copy()
    steps = range(t_len - 1, -1, -1) if reverse else range(t_len)
    ys = []
    for t in steps:
        xt = x[:, t, :]
        gate = {}
        for g in GATES:
            if g == "forget" and cifg:
                continue
            acc = (xt @ w_in[g].T.astype(np.float32) + h @ w_hid[g].T.astype(np.float32)
                   + np.asarray(bias[g], dtype=np.float32)).astype(np.float32)
            acc_q = q[f"{g}_acc"](acc)
            act_q = q[{"input": "input_sigmoid", "forget": "forget_sigmoid", "cell": "cell_tanh",
                       "output": "output_sigmoid"}[g]]
            gate[g] = act_q(ACTIVATION[g](acc_q))
        if cifg:
            gate["forget"] = (q["input_sigmoid"](np.ones_like(gate["input"])) - gate["input"]).astype(np.float32)
        fc = q["cell_state"](gate["forget"] * c)
        ig = q["cell_state"](gate["input"] * gate["cell"])
        c = q["cell_state"]((fc + ig).astype(np.float32))
        h = q["output"](gate["output"] * q["hidden_state_tanh"](_tanh(c)))
        ys.append(h)
    if reverse:
        ys = ys[::-1]
    y = np.stack(ys, axis=1)
    if not batch_first:
        y = np.swapaxes(y, 0, 1)
    return y, h, c


def node_operands(node, value_of):
    """``(w_in, w_hid, bias)`` dicts gate -> float array of a node."""
    w_in = {g: value_of(node.input[3 + k]) for k, g in enumerate(GATES)}
    w_hid = {g: value_of(node.input[7 + k]) for k, g in enumerate(GATES)}
    bias = {g: value_of(node.input[11 + k]) for k, g in enumerate(GATES)}
    return w_in, w_hid, bias


def output_shapes(model, node):
    """Shapes of the three outputs from the input and hidden weight shapes."""
    x_shape = list(_known_shape(model, node.input[0]))
    h = _weight_shape(model, node.input[7])[0]
    batch_first = bool(_attr(node, "batch_first", 1))
    n = x_shape[0] if batch_first else x_shape[1]
    t = x_shape[1] if batch_first else x_shape[0]
    seq = [n, t, h] if batch_first else [t, n, h]
    return seq, [n, h], [n, h]


def _known_shape(model, tensor):
    """Shape of *tensor*, through the shape-preserving nodes before it
    (quantisers, elementwise activations, another LSTM) when shape inference
    has not reached it yet."""
    shape = model.get_tensor_shape(tensor)
    if shape:
        return shape
    prod = model.find_producer(tensor)
    if prod is None:
        raise ValueError(f"Cannot find the shape of '{tensor}', the input of a QuantLSTMCell.")
    if prod.op_type == "QuantLSTMCell":
        return output_shapes(model, prod)[list(prod.output).index(tensor)]
    return _known_shape(model, prod.input[0])


def _weight_shape(model, tensor):
    init = model.get_initializer(tensor)
    if init is not None:
        return init.shape
    prod = model.find_producer(tensor)
    if prod is not None:
        init = model.get_initializer(prod.input[0])
        if init is not None:
            return init.shape
    return model.get_tensor_shape(tensor)


def register() -> None:
    """Add :class:`QuantLSTMCell` to qonnx's ``qonnx.custom_op.general`` domain."""
    from qonnx.custom_op.base import CustomOp
    from qonnx.custom_op.registry import add_op_to_domain

    class QuantLSTMCell(CustomOp):
        """qonnx implementation of Brevitas' exported quantised LSTM layer."""

        def get_nodeattr_types(self):
            attrs = {"batch_first": ("i", False, 1), "reverse_input": ("i", False, 0), "cifg": ("i", False, 0)}
            for name in QUANTIZERS:
                attrs[f"{name}_signed"] = ("i", False, 1)
                attrs[f"{name}_narrow"] = ("i", False, 0)
                attrs[f"{name}_narrow_range"] = ("i", False, 0)
                attrs[f"{name}_rounding_mode"] = ("s", False, "ROUND")
            return attrs

        def make_shape_compatible_op(self, model):
            # ONNX shape inference skips a node of an unknown domain and keeps
            # the shapes set here.
            for out, shape in zip(self.onnx_node.output, output_shapes(model, self.onnx_node)):
                if out:
                    model.set_tensor_shape(out, shape)
            node = helper.make_node("QuantLSTMCell", list(self.onnx_node.input), list(self.onnx_node.output),
                                    domain=DOMAIN)          # no ONNX schema: inference skips it
            return node

        def infer_node_datatype(self, model):
            from qonnx.core.datatype import DataType
            for out in self.onnx_node.output:
                if out:
                    model.set_tensor_datatype(out, DataType["FLOAT32"])

        def execute_node(self, context, graph):
            node = self.onnx_node

            def value_of(name):
                return None if not name else np.asarray(context[name])

            q = quant_specs(node, value_of)
            w_in, w_hid, bias = node_operands(node, value_of)
            y, h, c = lstm_forward(value_of(node.input[0]), value_of(node.input[1]), value_of(node.input[2]),
                                   w_in, w_hid, bias, q,
                                   batch_first=bool(_attr(node, "batch_first", 1)),
                                   reverse=bool(_attr(node, "reverse_input", 0)),
                                   cifg=bool(_attr(node, "cifg", 0)))
            for out, v in zip(node.output, (y, h, c)):
                if out:
                    context[out] = v.astype(np.float32)

        def verify_node(self):
            return []

    add_op_to_domain(DOMAIN, QuantLSTMCell)
