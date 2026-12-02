"""
Bit-exact integer reference model of the generated hardware.

Every stage works on integer tensors of shape ``(n, H, W, C)`` (stream shape
per sample) and is the specification its VHDL must match:

  linear       acc[j] = (Σ_i W[j,i]·x[i]) · 2^F + bias[j]      per beat
               acc = max(acc, 0) if relu;  out = requant(acc) or acc
               or, with thresholds:  out = base[j] + #{k : acc[j] >= T[j][k]}
  relu         max(0, x)
  pad          border of constant ``value``
  swg          one window beat per output position, elements in (kh, kw, c) order
  pool         per-channel max / sum over a window beat
  global_pool  per-channel sum over all beats
  flatten      (H, W, C) → (1, 1, H·W·C), HWC order
  unflatten    (1, 1, N) → (H, W, C): element (p, c) = x[order[p·C + c]]
  lstm         per time step: gate codes by thresholds on Σ w·[x, h], then
               c = clip(rq(f·c) + rq(i·g)), h = rq(o·tanh_table[c])
  attention    per head h and query token i: S[j] = Σ_c q[i,c]·k[j,c],
               P = softmax_codes(S), out[i,c] = Σ_j P[j]·v[j,c]
               (digitalify.fixedpoint)
  layernorm    per beat: layernorm_codes(x) (digitalify.fixedpoint)
  upsample     each pixel → SH x SW block: copies (nearest), the pixel then
               zeros (zeros), or slices dy·SW + dx of the beat (shuffle)
  lut          out = table[table_of[c]][x - in_lo]
  requant      out = clip(shift_round(x·m[c], n[c], R), lo, hi)
  add          acc[c] = Σ_k mult[k][c]·x_k[c];  relu?;  requant(acc) or acc
  concat       input beats side by side (channel axis)
  fifo         identity (buffering only)

``generate_test_vectors`` produces stimulus for the VHDL testbench, and
``digitalify.verify`` compares this model against the QONNX execution of the
original model, closing the loop  QONNX ⇔ reference ⇔ VHDL.
"""

from __future__ import annotations

import numpy as np

from digitalify.fixedpoint import layernorm_codes, softmax_codes
from digitalify.ir.graph import IRGraph
from digitalify.ir.node import IRNode
from digitalify.quant import shift_round


def _requant(acc: np.ndarray, rq: dict) -> np.ndarray:
    """Per-channel requantisation of an ``(..., C)`` integer array."""
    mode = rq["rounding"]
    fn = np.frompyfunc(lambda a, m, n: shift_round(int(a) * int(m), int(n), mode), 3, 1)
    q = fn(acc, rq["multiplier"], rq["shift"]).astype(np.int64)
    return np.clip(q, rq["clip_min"], rq["clip_max"])


def _linear(x: np.ndarray, node: IRNode) -> np.ndarray:
    a = node.attrs
    acc = ((x @ a["weight"].T) << a.get("bias_frac_bits", 0)) + a["bias"]
    thr = a.get("thresholds")
    if thr is not None:
        return a["threshold_base"] + (acc[..., None] >= thr).sum(axis=-1)
    if a.get("relu"):
        acc = np.maximum(acc, 0)
    rq = a.get("requant")
    return acc if rq is None else _requant(acc, rq)


def _pad(x: np.ndarray, node: IRNode) -> np.ndarray:
    t, l, b, r = node.attrs["pads"]
    return np.pad(x, ((0, 0), (t, b), (l, r), (0, 0)), constant_values=node.attrs["value"])


def _crop(x: np.ndarray, node: IRNode) -> np.ndarray:
    y0, x0 = node.attrs["begin"]
    ho, wo, _ = node.output_shape
    return x[:, y0:y0 + ho, x0:x0 + wo, :]


def _swg(x: np.ndarray, node: IRNode) -> np.ndarray:
    kh, kw = node.attrs["kernel"]
    sh, sw = node.attrs["stride"]
    dh, dw = node.attrs.get("dilation", (1, 1))
    ho, wo, _ = node.output_shape
    out = np.empty((x.shape[0], ho, wo, kh * kw * x.shape[3]), dtype=np.int64)
    for oy in range(ho):
        for ox in range(wo):
            win = x[:, oy * sh: oy * sh + (kh - 1) * dh + 1: dh,
                    ox * sw: ox * sw + (kw - 1) * dw + 1: dw, :]           # (n, kh, kw, C)
            out[:, oy, ox, :] = win.reshape(x.shape[0], -1)
    return out


def _upsample(x: np.ndarray, node: IRNode) -> np.ndarray:
    sh, sw = node.attrs["scale"]
    n, h, w, c = x.shape
    mode = node.attrs["mode"]
    if mode == "nearest":
        return np.repeat(np.repeat(x, sh, axis=1), sw, axis=2)
    if mode == "zeros":
        out = np.zeros((n, h * sh, w * sw, c), dtype=np.int64)
        out[:, ::sh, ::sw, :] = x
        return out
    co = c // (sh * sw)                                  # shuffle: slice dy · SW + dx
    return x.reshape(n, h, w, sh, sw, co).transpose(0, 1, 3, 2, 4, 5).reshape(n, h * sh, w * sw, co)


def _unflatten(x: np.ndarray, node: IRNode) -> np.ndarray:
    return x.reshape(x.shape[0], -1)[:, np.asarray(node.attrs["order"])]


def _rq(p: np.ndarray, rq: dict) -> np.ndarray:
    """clip(R(p · m / 2^n)) of an integer array."""
    fn = np.frompyfunc(lambda v: shift_round(int(v) * rq["multiplier"], rq["shift"], rq["rounding"]), 1, 1)
    return np.clip(fn(p).astype(np.int64), rq["clip_min"], rq["clip_max"])


def lstm_step(xt: np.ndarray, h: np.ndarray, c: np.ndarray, a: dict):
    """One step of the ``lstm`` stage on integer codes: ``(h, c)`` after
    input beat *xt* (all arrays ``(n, ...)``)."""
    hid = a["hidden"]
    z = np.concatenate([xt, h], axis=-1)
    s = z @ a["weight"].T
    if a.get("gate_mode") == "requant":
        q = _requant((s << a["bias_frac_bits"]) + a["bias"], a["requant"]) - a["acc_lo"]
        tables = np.asarray(a["gate_tables"])
        gate = {g: tables[k][q[..., k * hid:(k + 1) * hid]] for k, g in enumerate(a["gates"])}
    else:
        codes = a["threshold_base"] + (s[..., None] >= a["thresholds"]).sum(axis=-1)
        gate = {g: codes[..., k * hid:(k + 1) * hid] for k, g in enumerate(a["gates"])}
    if a["cifg"]:
        gate["forget"] = a["q_one"] - gate["input"]
    fc = _rq(gate["forget"] * c, a["rq_fc"])
    ig = _rq(gate["input"] * gate["cell"], a["rq_ig"])
    c = np.clip(fc + ig, a["rq_fc"]["clip_min"], a["rq_fc"]["clip_max"])
    ht = np.asarray(a["tanh_table"])[c - a["cell_lo"]]
    h = _rq(gate["output"] * ht, a["rq_h"])
    return h, c


def _lstm(x: np.ndarray, node: IRNode) -> np.ndarray:
    n, _, t_len, _ = x.shape
    hid = node.attrs["hidden"]
    h = np.zeros((n, hid), dtype=np.int64)
    c = np.zeros((n, hid), dtype=np.int64)
    out = np.empty((n, 1, t_len, hid), dtype=np.int64)
    for t in range(t_len):
        h, c = lstm_step(x[:, 0, t, :], h, c, node.attrs)
        out[:, 0, t, :] = h
    return out


def attention_scores(z: np.ndarray, a: dict):
    """Q·K scores (n, H, T, T) and V (n, H, T, dh) of beats *z* (n, T, F)."""
    n, t_len, _ = z.shape
    heads, dh = a["heads"], a["head_dim"]
    q, k, v = (z[:, :, np.asarray(a[f"{c}_index"])].reshape(n, t_len, heads, dh).transpose(0, 2, 1, 3)
               for c in "qkv")
    return np.einsum("nhic,nhjc->nhij", q, k), v


def _attention(x: np.ndarray, node: IRNode) -> np.ndarray:
    a = node.attrs
    z = x[:, 0]                                            # (n, T, F)
    s, v = attention_scores(z, a)
    p = softmax_codes(s, a)
    o = np.einsum("nhij,nhjc->nhic", p, v)                 # (n, H, T, dh)
    n, heads, t_len, dh = o.shape
    o = o.transpose(0, 2, 1, 3).reshape(n, t_len, heads * dh)[:, :, np.asarray(a["out_index"])]
    return o[:, None]


def _pool(x: np.ndarray, node: IRNode) -> np.ndarray:
    c = node.out_features
    win = x.reshape(*x.shape[:3], -1, c)               # (n, H, W, KH·KW, C)
    return win.max(axis=3) if node.attrs["mode"] == "max" else win.sum(axis=3)


def _lut(x: np.ndarray, node: IRNode) -> np.ndarray:
    a = node.attrs
    idx = x - a["in_lo"]
    tables = np.asarray(a["tables"])
    table_of = np.asarray(a["table_of"])
    return tables[table_of[None, None, None, :], idx]


def _requant_node(x: np.ndarray, node: IRNode) -> np.ndarray:
    rq = node.attrs
    if rq.get("relu"):
        x = np.maximum(x, 0)
    return _requant(x, rq)


def _add(xs: list[np.ndarray], node: IRNode) -> np.ndarray:
    a = node.attrs
    mult = np.asarray(a["mult"], dtype=np.int64)
    acc = sum(x * mult[k] for k, x in enumerate(xs))
    if a.get("relu"):
        acc = np.maximum(acc, 0)
    rq = a.get("requant")
    return acc if rq is None else _requant(acc, rq)


#: Stages with several inputs: fn(list of inputs, node).
_JOINS = {
    "add": _add,
    "concat": lambda xs, node: np.concatenate(xs, axis=-1),
}

_STAGES = {
    "linear": _linear,
    "relu": lambda x, node: np.maximum(x, 0),
    "pad": _pad,
    "swg": _swg,
    "crop": _crop,
    "pool": _pool,
    "global_pool": lambda x, node: x.sum(axis=(1, 2), keepdims=True),
    "flatten": lambda x, node: x.reshape(x.shape[0], 1, 1, -1),
    "unflatten": _unflatten,
    "upsample": _upsample,
    "lstm": _lstm,
    "attention": _attention,
    "layernorm": lambda x, node: layernorm_codes(x, node.attrs),
    "lut": _lut,
    "requant": _requant_node,
    "fifo": lambda x, node: x,
}


def run_reference(ir: IRGraph, inputs: np.ndarray) -> np.ndarray:
    """
    Run the integer reference model.

    Parameters
    ----------
    ir : IRGraph
    inputs : np.ndarray
        Integer inputs in stream order, shape ``(n_vectors, H·W·C)`` (or any
        shape with ``n_vectors`` first and ``H·W·C`` elements per sample).

    Returns
    -------
    np.ndarray
        int64 outputs in stream order, shape ``(n_vectors, H·W·C)``.
    """
    x = np.asarray(inputs, dtype=np.int64).reshape(len(inputs), *ir.input_stream)
    values = {"__input__": x}
    for node in ir.nodes:
        if node.op_type in _JOINS:
            y = _JOINS[node.op_type]([values[s] for s in node.input_names], node)
        else:
            fn = _STAGES.get(node.op_type)
            if fn is None:
                raise ValueError(
                    f"No reference implementation for op_type '{node.op_type}'. "
                    "Add one in digitalify/testing/reference.py."
                )
            y = fn(values[node.input_names[0]], node)
        values[node.name] = np.asarray(y, dtype=np.int64).reshape(len(x), *node.output_shape)
    return values[ir.nodes[-1].name].reshape(len(x), -1)


def generate_test_vectors(
    ir: IRGraph,
    n_vectors: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Integer input tensors and the reference outputs, in stream order.

    The first vectors are edge cases (all zeros, all max, all min); the rest
    are uniformly random over the input range.

    Returns
    -------
    (inputs, outputs) : int64 arrays of shape ``(n, in_size)`` and
    ``(n, out_size)``.
    """
    lo, hi = ir.input_range
    n_in = ir.in_size
    rng = np.random.default_rng(seed)
    edge = np.array([
        np.full(n_in, min(max(0, lo), hi)),
        np.full(n_in, hi),
        np.full(n_in, lo),
    ], dtype=np.int64)
    rand = rng.integers(lo, hi + 1, size=(max(0, n_vectors - len(edge)), n_in), dtype=np.int64)
    inputs = np.concatenate([edge, rand])[:n_vectors]
    return inputs, run_reference(ir, inputs)
