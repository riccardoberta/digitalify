"""
Multi-head self-attention: recognition of the exported subgraph.

Brevitas' ``QuantMultiheadAttention`` (and any equivalent hand-built graph)
exports attention as plain ONNX around a ``Softmax``::

    Z = x·W_in + b                                   one projection: (.., T, 3D)
    Q = Quant(Div(Transpose(Reshape(Slice(Z)))))      per head, scaled by 1/sqrt(dh)
    K = Quant(Transpose(Reshape(Slice(Z))))           transposed for Q·K
    V = Quant(Transpose(Reshape(Slice(Z))))
    P = Quant(Softmax(Q · K))                        per head (H, T, T)
    O = Transpose / Reshape(P · V)                   heads merged back: (.., T, D)

:func:`rewrite_attention` replaces it with ::

    Z → Mul(per-feature factor) → Quant(per-feature scale) → MultiHeadAttention → O

so that the projection, its bias, the 1/sqrt(dh) and the Q, K, V quantisers
fuse into one ``linear`` stage with a per-channel requantisation, and the rest
becomes one ``attention`` stage.  The layout operations are not matched by
shape: they are executed on a tensor of indices, which tells, for every head
and every element of Q, K, V and O, which token and which feature of Z (or of
the heads' output) it is.  Any Slice / Reshape / Transpose / Squeeze /
Unsqueeze arrangement that is a valid per-token multi-head attention is
accepted.

The ``MultiHeadAttention`` node (domain ``digitalify``) has one input, the
quantised projection ``(.., T, F)``, the softmax quantiser as three constant
inputs (scale, zero point, bit width) and attributes:

    heads, head_dim         H and dh
    q_index, k_index, v_index   feature of Z for element (h, c), flattened h·dh + c
    out_index               output feature f ← head output (h, c) = out_index[f]
    p_signed, p_narrow, p_rounding_mode   softmax quantiser

It exists only inside the importer: the model given to ``verify`` and the
QONNX golden keep the original nodes.
"""

from __future__ import annotations

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from digitalify.exceptions import UnsupportedOperatorError

DOMAIN = "digitalify"
OP_TYPE = "MultiHeadAttention"

# Ops that only move elements around.
_LAYOUT = {"Transpose", "Reshape", "Slice", "Squeeze", "Unsqueeze", "Identity", "Flatten"}


def _const(mw, name):
    if not name:
        return None
    v = mw.get_initializer(name)
    return None if v is None else np.asarray(v)


def _attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def _run_layout(mw, node, x: np.ndarray) -> np.ndarray:
    """Apply a layout op to an array of indices (batch dimension included)."""
    op = node.op_type
    if op == "Identity":
        return x
    if op == "Transpose":
        perm = _attr(node, "perm")
        return np.transpose(x, perm if perm is not None else None)
    if op == "Reshape":
        shape = [int(v) for v in _const(mw, node.input[1])]
        shape = [x.shape[i] if v == 0 and not _attr(node, "allowzero", 0) else v for i, v in enumerate(shape)]
        return x.reshape(shape)
    if op == "Flatten":
        axis = _attr(node, "axis", 1)
        return x.reshape(int(np.prod(x.shape[:axis])), -1)
    if op in ("Squeeze", "Unsqueeze"):
        axes = _attr(node, "axes")
        if axes is None and len(node.input) > 1 and node.input[1]:
            axes = [int(v) for v in _const(mw, node.input[1])]
        if op == "Squeeze":
            return np.squeeze(x, axis=tuple(axes)) if axes is not None else np.squeeze(x)
        for a in sorted(a % (x.ndim + len(axes)) for a in axes):
            x = np.expand_dims(x, a)
        return x
    if op == "Slice":
        starts = _const(mw, node.input[1])
        ends = _const(mw, node.input[2])
        axes = _const(mw, node.input[3]) if len(node.input) > 3 else None
        steps = _const(mw, node.input[4]) if len(node.input) > 4 else None
        axes = list(range(len(starts))) if axes is None else [int(a) % x.ndim for a in axes]
        idx = [slice(None)] * x.ndim
        for k, a in enumerate(axes):
            idx[a] = slice(int(starts[k]), int(ends[k]), 1 if steps is None else int(steps[k]))
        return x[tuple(idx)]
    raise AssertionError(op)


def _single_consumer(mw, tensor):
    c = mw.find_consumers(tensor) or []
    return c[0] if len(c) == 1 else None


def _chain_back(mw, tensor, what, where):
    """Walk from *tensor* up through layout ops, Div / Mul by scalar
    constants and exactly one Quant; returns (root, nodes top-down, quant node,
    factor applied before the Quant)."""
    nodes = []
    quant = None
    factor = 1.0
    t = tensor
    while True:
        prod = mw.find_producer(t)
        if prod is None:
            break
        op = prod.op_type
        if op in _LAYOUT:
            pass
        elif op == "Quant" and quant is None:
            quant = prod
        elif op in ("Div", "Mul") and quant is not None:
            c = [_const(mw, i) for i in prod.input[:2]]
            k = 1 if c[1] is not None else 0 if (c[0] is not None and op == "Mul") else None
            if k is None or c[k].size != 1:
                break
            v = float(c[k].reshape(-1)[0])
            factor = factor / v if op == "Div" else factor * v
        else:
            break
        nodes.append(prod)
        t = prod.input[0] if not (op == "Mul" and _const(mw, prod.input[0]) is not None) else prod.input[1]
        if (mw.find_consumers(t) or []) and len(mw.find_consumers(t)) > 1:
            break                                   # the projection, shared by Q, K and V
    if quant is None:
        raise UnsupportedOperatorError("Softmax", where, f"The {what} operand of the attention is not "
                                       "quantised (a Quant node is needed between the projection and "
                                       "the MatMul).")
    return t, nodes[::-1], quant, factor


def _layout_map(mw, root_shape, nodes):
    """Indices of *root* (flat) for every element after the layout ops in *nodes*."""
    idx = np.arange(int(np.prod(root_shape))).reshape(root_shape)
    for n in nodes:
        if n.op_type in _LAYOUT:
            idx = _run_layout(mw, n, idx)
    return idx


def _quant_spec(mw, node):
    s, z, b = (_const(mw, t) for t in node.input[1:4])
    if s is None or z is None or b is None:
        raise UnsupportedOperatorError("Quant", node.name, "Attention quantisers need constant parameters.")
    if s.size != 1 or np.any(z != 0):
        raise UnsupportedOperatorError("Quant", node.name, "Attention quantisers must be per tensor, with "
                                       "zero point 0.")
    return (float(s.reshape(-1)[0]), float(b.reshape(-1)[0]), int(_attr(node, "signed", 1)),
            int(_attr(node, "narrow", 0)), _attr(node, "rounding_mode", "ROUND"))


def _heads(idx, n_feat, t_len, rows_axis, where, what):
    """Per-head feature map of a (H..., A, B) index array whose token axis is
    *rows_axis* (-2 or -1): returns (H, dh) features."""
    x = idx.reshape(-1, *idx.shape[-2:])                    # (H, A, B)
    if rows_axis == -1:
        x = np.swapaxes(x, 1, 2)                            # (H, T, dh)
    tok, feat = x // n_feat, x % n_feat
    if x.shape[1] != t_len or np.any(tok != np.arange(t_len)[None, :, None]) \
            or np.any(feat != feat[:, :1, :]):
        raise UnsupportedOperatorError("Softmax", where, f"The {what} operand is not a per-token "
                                       "arrangement of the projection's features.")
    return feat[:, 0, :]


def rewrite_attention(mw) -> int:
    """Replace every multi-head attention subgraph of *mw* (in place) by the
    canonical form described in the module docstring; returns how many."""
    count = 0
    for sm in [n for n in mw.graph.node if n.op_type == "Softmax"]:
        _rewrite_one(mw, sm, count)
        count += 1
    if count:
        if not any(o.domain == DOMAIN for o in mw.model.opset_import):
            mw.model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    return count


def _rewrite_one(mw, sm, k):
    where = sm.name
    qk = mw.find_producer(sm.input[0])
    if qk is None or qk.op_type != "MatMul" or any(_const(mw, t) is not None for t in qk.input):
        what = "an Add (attention mask)" if qk is not None and qk.op_type == "Add" else \
            (qk.op_type if qk is not None else "the graph input")
        raise UnsupportedOperatorError("Softmax", where, f"Softmax of {what} is not mapped: only the "
                                       "attention scores Q·K of multi-head attention (no mask).")
    rank = len(mw.get_tensor_shape(sm.input[0]))
    if _attr(sm, "axis", -1) not in (-1, rank - 1):
        raise UnsupportedOperatorError("Softmax", where, "Softmax must be over the last axis (the keys).")
    pq = _single_consumer(mw, sm.output[0])
    if pq is None or pq.op_type != "Quant":
        raise UnsupportedOperatorError("Softmax", where, "The softmax output must be quantised (a Quant "
                                       "node right after it).")
    pv = _single_consumer(mw, pq.output[0])
    if pv is None or pv.op_type != "MatMul" or pv.input[0] != pq.output[0]:
        raise UnsupportedOperatorError("Softmax", where, "The quantised softmax must multiply V (P · V).")

    roots, chains, quants, factors = [], [], [], []
    for tensor, what in ((qk.input[0], "Q"), (qk.input[1], "K"), (pv.input[1], "V")):
        r, nodes, q, f = _chain_back(mw, tensor, what, where)
        roots.append(r)
        chains.append(nodes)
        quants.append(q)
        factors.append(f)
    if len(set(roots)) != 1:
        raise UnsupportedOperatorError("Softmax", where, "Q, K and V must come from one projection of the "
                                       "same sequence (self-attention).")
    z = roots[0]
    z_shape = [int(d) for d in mw.get_tensor_shape(z)]
    n_feat = z_shape[-1]
    t_len = int(np.prod(z_shape[:-1]))
    if sorted(c.op_type for c in mw.find_consumers(z)) != sorted(ch[0].op_type for ch in chains) \
            or len(mw.find_consumers(z)) != 3:
        raise UnsupportedOperatorError("Softmax", where, "The projection feeds other nodes besides Q, K, V.")
    for ch in chains:
        for n in ch[:-1]:
            if len(mw.find_consumers(n.output[0]) or []) != 1:
                raise UnsupportedOperatorError("Softmax", where, "Q, K and V are read by other nodes.")

    specs = [_quant_spec(mw, q) for q in quants]
    if len({s[1:] for s in specs}) != 1:
        raise UnsupportedOperatorError("Softmax", where, "Q, K and V must be quantised with the same bit "
                                       "width, signedness, narrow range and rounding.")
    q_f = _heads(_layout_map(mw, z_shape, chains[0]), n_feat, t_len, -2, where, "Q")
    k_f = _heads(_layout_map(mw, z_shape, chains[1]), n_feat, t_len, -1, where, "K")
    v_f = _heads(_layout_map(mw, z_shape, chains[2]), n_feat, t_len, -2, where, "V")
    if not (q_f.shape == k_f.shape and q_f.shape[0] == v_f.shape[0]):
        raise UnsupportedOperatorError("Softmax", where, "Q, K and V have different heads.")
    used = np.concatenate([q_f.reshape(-1), k_f.reshape(-1), v_f.reshape(-1)])
    if len(np.unique(used)) != used.size or used.size != n_feat:
        raise UnsupportedOperatorError("Softmax", where, "Q, K and V must be disjoint slices that cover "
                                       "the whole projection.")
    heads, dh = v_f.shape
    if q_f.shape[1] != dh:
        raise UnsupportedOperatorError("Softmax", where, "Q / K and V head widths differ.")

    # output: P·V (H.., T, dh) through layout ops to a token-major (.., T, D) tensor
    o_shape = [int(d) for d in mw.get_tensor_shape(pv.output[0])]
    if int(np.prod(o_shape)) != heads * t_len * dh:
        raise UnsupportedOperatorError("Softmax", where, "Unexpected shape of P · V.")
    out_nodes = []
    t = pv.output[0]
    while True:
        nxt = _single_consumer(mw, t)
        if nxt is None or nxt.op_type not in _LAYOUT or nxt.input[0] != t:
            break
        out_nodes.append(nxt)
        t = nxt.output[0]
    y = t
    y_shape = [int(d) for d in mw.get_tensor_shape(y)]
    idx = _layout_map(mw, o_shape, out_nodes).reshape(-1, y_shape[-1])        # (T, D) → flat of (H, T, dh)
    hh, rem = idx // (t_len * dh), idx % (t_len * dh)
    tok, cc = rem // dh, rem % dh
    if idx.shape[0] != t_len or np.any(tok != np.arange(t_len)[:, None]) or np.any(hh != hh[:1]) \
            or np.any(cc != cc[:1]):
        raise UnsupportedOperatorError("Softmax", where, "The heads' output is not merged back per token.")
    out_index = (hh[0] * dh + cc[0]).astype(np.int64)
    if sorted(out_index.tolist()) != list(range(heads * dh)):
        raise UnsupportedOperatorError("Softmax", where, "The heads' output is not merged back per token.")

    p_scale, p_bits, p_signed, p_narrow, p_round = _quant_spec(mw, pq)

    # ---- new nodes --------------------------------------------------------
    factor = np.ones(n_feat, dtype=np.float32)
    scale = np.zeros(n_feat, dtype=np.float32)
    for feats, f, s in zip((q_f, k_f, v_f), factors, specs):
        factor[feats.reshape(-1)] = f
        scale[feats.reshape(-1)] = s[0]
    s0, bits, signed, narrow, rounding = specs[0]
    tag = f"attn{k}"

    def init(name, value, dtype=np.float32):
        mw.graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    new = []
    cur = z
    if np.any(factor != 1):
        new.append(helper.make_node("Mul", [cur, init(f"{tag}_factor", factor)], [f"{tag}_scaled"],
                                    name=f"Mul_{tag}"))
        cur = f"{tag}_scaled"
    new.append(helper.make_node("Quant", [cur, init(f"{tag}_qs", scale), init(f"{tag}_qz", 0.0),
                                          init(f"{tag}_qb", bits)], [f"{tag}_qkv"],
                                domain="qonnx.custom_op.general", name=f"Quant_{tag}",
                                signed=signed, narrow=narrow, rounding_mode=rounding))
    new.append(helper.make_node(
        OP_TYPE, [f"{tag}_qkv", init(f"{tag}_ps", p_scale), init(f"{tag}_pz", 0.0), init(f"{tag}_pb", p_bits)],
        [y], domain=DOMAIN, name=f"{OP_TYPE}_{tag}",
        heads=int(heads), head_dim=int(dh), q_index=[int(v) for v in q_f.reshape(-1)],
        k_index=[int(v) for v in k_f.reshape(-1)], v_index=[int(v) for v in v_f.reshape(-1)],
        out_index=[int(v) for v in out_index], p_signed=p_signed, p_narrow=p_narrow,
        p_rounding_mode=p_round))
    for name in ([f"{tag}_scaled"] if np.any(factor != 1) else []) + [f"{tag}_qkv"]:
        mw.graph.value_info.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, z_shape))

    old = {n.name for ch in chains for n in ch} | {qk.name, sm.name, pq.name, pv.name} | \
        {n.name for n in out_nodes}
    pos = max(i for i, n in enumerate(mw.graph.node) if n.name in old)
    keep = [n for i, n in enumerate(mw.graph.node) if n.name not in old and i < pos]
    rest = [n for i, n in enumerate(mw.graph.node) if n.name not in old and i > pos]
    del mw.graph.node[:]
    mw.graph.node.extend(keep + new + rest)
