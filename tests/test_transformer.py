"""Transformers: multi-head self-attention (Brevitas' QuantMultiheadAttention
and equivalent graphs), LayerNorm, the mean over time; the fixed-point
softmax / layernorm, the integer model and the stages in GHDL."""

import math
import warnings
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest

import digitalify
from digitalify import UnsupportedOperatorError
from digitalify.benchmark import SUITE, _encoder
from digitalify.fixedpoint import TIE_LSB, layernorm_codes, layernorm_params, softmax_codes, softmax_params
from digitalify.ir.flowsim import simulate_flow
from digitalify.planner import _handler_of
from digitalify.testing import make_cnn

HEAD = [dict(type="mean_tokens"), dict(type="linear", out=4, relu=False, bits=8)]
ATT = dict(type="block", body=[dict(type="attention", heads=2)], relu=False, bits=None)

MODELS = {
    "attention": ((8, 16), [ATT, dict(type="layernorm", bits=8)] + HEAD),
    "encoder": ((10, 16), _encoder(16, 2, 32) + HEAD),
    "one_head": ((6, 8), [dict(type="block", body=[dict(type="attention", heads=1)], relu=False, bits=None),
                          dict(type="layernorm", bits=6)] + HEAD),
    "four_heads_seq": ((5, 16), [dict(type="block", body=[dict(type="attention", heads=4)], relu=False,
                                      bits=None), dict(type="layernorm", bits=8)]),
    "two_blocks": ((6, 8), [dict(type="linear", out=16, relu=False, bits=8)] + _encoder(16, 2, 16)
                   + _encoder(16, 4, 16) + HEAD),
}


def model(case, seed=1):
    shape, layers = MODELS[case]
    return make_cnn(shape, layers, weight_bits=8, act_bits=8, seed=seed)


@pytest.mark.parametrize("case", list(MODELS))
def test_matches_qonnx(case):
    assert digitalify.verify(model(case), n_vectors=24).n_mismatch == 0


def test_lowering():
    ir = digitalify.from_qonnx(model("encoder"))
    ops = [n.op_type for n in ir.nodes if n.op_type != "fifo"]
    assert ops == ["linear", "attention", "requant", "linear", "add", "layernorm", "linear", "linear", "add",
                   "layernorm", "global_pool", "linear"]
    assert ir.input_layout == "tc" and ir.input_stream == (1, 10, 16)
    qkv = ir.nodes[[n.op_type for n in ir.nodes].index("linear")]
    assert qkv.output_shape == (1, 10, 48) and qkv.attrs["requant"] is not None      # Q, K, V quantised in it
    att = ir.get_node("attention_0")
    assert (att.attrs["heads"], att.attrs["head_dim"], att.attrs["tokens"]) == (2, 8, 10)
    assert att.output_shape == (1, 10, 16)
    seq = digitalify.from_qonnx(model("four_heads_seq"))
    assert seq.output_layout == "tc" and seq.output_stream == (1, 5, 16)


def test_float64_golden():
    """A uniform softmax row at T = 2 is 1/2 / s_p = 127.4999992 (s_p =
    float32(1/255)): float32 rounds it to 127.5 and then to 128."""
    m = model("attention")
    zero = np.zeros((1, digitalify.from_qonnx(m).in_size), dtype=np.int64)
    assert digitalify.verify(m, inputs=zero, precision="float64").passed


def _exact_softmax(s, sigma, p_scale):
    getcontext().prec = 60
    e = [(Decimal(sigma.numerator) / Decimal(sigma.denominator) * (int(v) - int(max(s)))).exp() for v in s]
    tot = sum(e)
    q = Decimal(p_scale.denominator) / Decimal(p_scale.numerator)
    return [x / tot * q for x in e]


def test_softmax_is_correctly_rounded():
    rng = np.random.default_rng(0)
    for sigma, t_len, p_scale in [(Fraction(1, 1024), 16, Fraction(1, 255)), (Fraction(1, 16384), 7, Fraction(1, 256)),
                                  (Fraction(3, 64), 32, Fraction(1, 127))]:
        d_max = 40_000
        a = softmax_params(sigma, d_max, t_len, p_scale)
        a.update(p_min=0, p_max=int(1 / p_scale), p_rounding="ROUND")
        s = rng.integers(-d_max // 2, d_max // 2, size=(200, t_len))
        s[:20] = s[:20, :1]                                           # uniform rows
        got = softmax_codes(s, a)
        for row, codes in zip(s, got):
            for v, c in zip(_exact_softmax(row, sigma, p_scale), codes):
                if abs(v - int(v) - Decimal("0.5")) < Decimal(float(TIE_LSB)):
                    continue                                         # within the guaranteed distance
                k = int(v.to_integral_value())                       # half to even
                assert c == min(k, a["p_max"]), (row, v, c)


def test_layernorm_is_correctly_rounded():
    rng = np.random.default_rng(1)
    getcontext().prec = 60
    for n, lo, hi, s_x in [(16, -128, 127, Fraction(1, 32)), (5, -3000, 3000, Fraction(3, 7)), (32, 0, 15, Fraction(1))]:
        gamma = rng.uniform(0.5, 2, n)
        beta = rng.uniform(-1, 1, n)
        s_y = Fraction(1, 16)
        a_ = [Fraction(float(g)) / s_y for g in gamma]
        b_ = [Fraction(float(b)) / s_y for b in beta]
        eps = Fraction(float(np.float32(1e-5)))
        a = layernorm_params(eps, s_x, n, lo, hi, a_, b_)
        a.update(rounding="ROUND", q_min=-128, q_max=127)
        x = rng.integers(lo, hi + 1, size=(300, n))
        x[:5] = x[:5, :1]                                             # constant vectors
        got = layernorm_codes(x, a)
        for row, codes in zip(x, got):
            v = [Decimal(int(t)) for t in row]
            mean = sum(v) / n
            var = sum((t - mean) ** 2 for t in v) / n
            den = (var + Decimal(eps.numerator) / Decimal(eps.denominator)
                   / (Decimal(s_x.numerator) / Decimal(s_x.denominator)) ** 2).sqrt()
            for i, c in enumerate(codes):
                y = (v[i] - mean) / den * Decimal(a_[i].numerator) / Decimal(a_[i].denominator) \
                    + Decimal(b_[i].numerator) / Decimal(b_[i].denominator)
                k = min(max(int(y.to_integral_value()), -128), 127)
                assert c == k, (row, i, y, c)


def test_unsupported():
    from onnx import helper
    m = model("attention")
    sm = next(n for n in m.graph.node if n.op_type == "Softmax")
    mask = helper.make_tensor("mask", 1, [8, 8], np.triu(np.full((8, 8), -1e4), 1).reshape(-1).tolist())
    m.graph.initializer.append(mask)
    add = helper.make_node("Add", [sm.input[0], "mask"], ["masked"], name="Add_mask")
    sm.input[0] = "masked"
    i = list(m.graph.node).index(sm)
    m.graph.node.insert(i, add)
    with pytest.raises(UnsupportedOperatorError, match="mask"):
        digitalify.from_qonnx(m)

    m = model("attention")                      # LayerNorm without a Quant after it
    ln = next(n for n in m.graph.node if n.op_type == "LayerNormalization")
    q = next(n for n in m.graph.node if n.input and n.input[0] == ln.output[0])
    for n in m.graph.node:
        n.input[:] = [ln.output[0] if t == q.output[0] else t for t in n.input]
    m.graph.node.remove(q)
    with pytest.raises(UnsupportedOperatorError, match="Quant"):
        digitalify.from_qonnx(m)


@pytest.mark.parametrize("case", ["attention", "four_heads_seq"])
@pytest.mark.parametrize("fps", [None, 2e4])
def test_in_ghdl(ghdl, case, fps):
    m = model(case)
    r = digitalify.simulate(m, plan=digitalify.plan(m, fps=fps), ghdl_path=ghdl, n_vectors=3)
    assert r.passed, r.log[-2000:]


@pytest.mark.parametrize("fps", [None, 5e3])
def test_meets_its_estimate(ghdl, fps):
    m = SUITE["tf_har"].build()
    p = digitalify.plan(m, fps=fps)
    r = digitalify.simulate(m, plan=p, n_vectors=6, backpressure=False, ghdl_path=ghdl)
    assert r.passed
    assert r.interval == p.estimate["clocks_per_inference"]
    ir = digitalify.from_qonnx(m, thresholds=p.thresholds_map())
    depths = {k: v["depth"] for k, v in p.nodes.items() if v["op"] == "fifo"}
    assert simulate_flow(ir, _handler_of(p), depths, n_frames=6).interval == r.interval


def test_brevitas_encoder(tmp_path):
    """Brevitas' QuantMultiheadAttention in a post-norm encoder block (the
    residual sums quantised, as their scales are unrelated)."""
    torch = pytest.importorskip("torch")
    qnn = pytest.importorskip("brevitas.nn")
    from brevitas.export import export_qonnx

    d, t_len = 16, 10

    class Enc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = qnn.QuantIdentity(return_quant_tensor=True)
            self.mha = qnn.QuantMultiheadAttention(d, 2, batch_first=True, return_quant_tensor=False)
            self.r1, self.r2 = qnn.QuantIdentity(), qnn.QuantIdentity()
            self.ln1, self.ln2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
            self.q1 = qnn.QuantIdentity(return_quant_tensor=True)
            self.q2 = qnn.QuantIdentity(return_quant_tensor=True)
            self.fc1 = qnn.QuantLinear(d, 32, bias=True)
            self.act = qnn.QuantReLU(return_quant_tensor=True)
            self.fc2 = qnn.QuantLinear(32, d, bias=True)
            self.head = qnn.QuantLinear(d, 4, bias=True)
            self.out = qnn.QuantIdentity()

        def forward(self, x):
            x = self.inp(x)
            a = self.mha(x, x, x, need_weights=False)[0]
            y = self.q1(self.ln1(self.r1(a + x.value)))
            z = self.q2(self.ln2(self.r2(self.fc2(self.act(self.fc1(y))) + y.value)))
            return self.out(self.head(z.value.mean(dim=1)))

    torch.manual_seed(0)
    m = Enc().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "ln" in name:
                p.add_(torch.randn_like(p) * 0.3)
    x = torch.randn(1, t_len, d)
    path = str(tmp_path / "enc.onnx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        export_qonnx(m, x, export_path=path, dynamo=False)
    ops = [n.op_type for n in digitalify.from_qonnx(path).nodes]
    assert ops.count("attention") == 1 and ops.count("layernorm") == 2
    assert digitalify.verify(path, n_vectors=16).n_mismatch == 0
