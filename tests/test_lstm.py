"""Recurrent networks: Brevitas' QuantLSTM (the QuantLSTMCell node), its
qonnx implementation, the integer model and the lstm stage in GHDL."""

import warnings

import numpy as np
import pytest

import digitalify
from digitalify import UnsupportedOperatorError
from digitalify.benchmark import SUITE
from digitalify.frontend import qonnx_importer
from digitalify.ir.flowsim import simulate_flow
from digitalify.planner import _handler_of
from digitalify.testing import make_cnn

HEAD = [dict(type="last"), dict(type="linear", out=4, relu=False, bits=8)]

MODELS = {
    "single": ((20, 6), [dict(type="lstm", hidden=16)] + HEAD),
    "stacked": ((12, 4), [dict(type="lstm", hidden=8), dict(type="lstm", hidden=8)] + HEAD),
    "cifg_sequence": ((10, 3), [dict(type="lstm", hidden=8, cifg=True)]),
}


def model(case, seed=1):
    shape, layers = MODELS[case]
    return make_cnn(shape, layers, weight_bits=8, act_bits=8, seed=seed)


@pytest.mark.parametrize("case", list(MODELS))
def test_lstm_matches_qonnx(case):
    ir = digitalify.from_qonnx(model(case))
    assert all(n.attrs["gate_mode"] == "requant" for n in ir.nodes if n.op_type == "lstm")
    assert digitalify.verify(model(case), n_vectors=32).n_mismatch == 0


def test_lowering():
    ir = digitalify.from_qonnx(model("stacked"))
    assert [n.op_type for n in ir.nodes] == ["requant", "lstm", "lstm", "crop", "linear"]    # the first Quant changes the scale
    lstm = ir.get_node("lstm_0")
    assert lstm.input_shape == (1, 12, 4) and lstm.output_shape == (1, 12, 8)
    assert lstm.attrs["weight"].shape == (32, 12)                  # 4 gates x 8 units, [x, h]
    assert ir.input_layout == "tc" and ir.input_stream == (1, 12, 4)
    seq = digitalify.from_qonnx(model("cifg_sequence"))
    assert seq.output_layout == "tc" and seq.output_stream == (1, 10, 8)
    assert seq.get_node("lstm_0").attrs["weight"].shape == (24, 11)    # CIFG: no forget gate


def test_threshold_gates(monkeypatch, ghdl):
    """Without an exact fixed-point factor, the gates fall back to thresholds."""
    monkeypatch.setattr(qonnx_importer._Builder, "_lstm_requant", lambda self, *a: None)
    m = model("single")
    ir = digitalify.from_qonnx(m)
    assert ir.get_node("lstm_0").attrs["gate_mode"] == "thresholds"
    assert digitalify.verify(m, n_vectors=16).n_mismatch == 0
    r = digitalify.simulate(m, plan=digitalify.plan(m, fps=1e5), ghdl_path=ghdl, n_vectors=3)
    assert r.passed, r.log[-2000:]


def test_unsupported():
    m = model("single")
    node = next(n for n in m.graph.node if n.op_type == "QuantLSTMCell")
    for a in node.attribute:
        if a.name == "reverse_input":
            a.i = 1
    with pytest.raises(UnsupportedOperatorError, match="Reverse"):
        digitalify.from_qonnx(m)


def test_float_ties_warn():
    """Cell state and tanh at different scales: some products sit on a
    rounding boundary that float32 decides by its own rounding."""
    m = make_cnn((16, 6), [dict(type="lstm", hidden=8, quant={"cell_state": (2.0 ** -5, 8, True)})],
                 weight_bits=8, seed=1)
    with pytest.warns(UserWarning, match="half an LSB"):
        digitalify.from_qonnx(m)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        digitalify.from_qonnx(model("single"))


@pytest.mark.parametrize("case", list(MODELS))
@pytest.mark.parametrize("fps", [None, 5e4])
def test_lstm_in_ghdl(ghdl, case, fps):
    m = model(case)
    r = digitalify.simulate(m, plan=digitalify.plan(m, fps=fps), ghdl_path=ghdl, n_vectors=4)
    assert r.passed, r.log[-2000:]


@pytest.mark.parametrize("fps", [None, 2e4, 5e3])
def test_lstm_meets_its_estimate(ghdl, fps):
    m = SUITE["lstm_har"].build()
    p = digitalify.plan(m, fps=fps)
    n = 3
    r = digitalify.simulate(m, plan=p, n_vectors=n, backpressure=False, ghdl_path=ghdl)
    assert r.passed
    assert r.interval == p.estimate["clocks_per_inference"]
    ir = digitalify.from_qonnx(m, thresholds=p.thresholds_map())
    depths = {k: v["depth"] for k, v in p.nodes.items() if v["op"] == "fifo"}
    assert simulate_flow(ir, _handler_of(p), depths).interval == r.interval


def test_brevitas_quant_lstm(tmp_path):
    """The qonnx implementation of QuantLSTMCell reproduces Brevitas, and the
    integer model reproduces it."""
    torch = pytest.importorskip("torch")
    qnn = pytest.importorskip("brevitas.nn")
    from brevitas.export import export_qonnx
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.util.cleanup import cleanup_model
    import qonnx.core.onnx_exec as oxe

    from digitalify.frontend.lstm_cell import register
    register()

    class M(torch.nn.Module):
        def __init__(self, layers, cifg):
            super().__init__()
            self.inp = qnn.QuantIdentity(return_quant_tensor=True)
            self.rnn = qnn.QuantLSTM(input_size=5, hidden_size=8, num_layers=layers, batch_first=True,
                                     coupled_input_forget_gates=cifg, return_quant_tensor=False)

        def forward(self, x):
            return self.rnn(self.inp(x))[0][:, -1, :]

    for k, (layers, cifg) in enumerate([(1, False), (2, False), (1, True)]):
        torch.manual_seed(k)
        m = M(layers, cifg).eval()
        with torch.no_grad():
            for p in m.rnn.parameters():
                p.mul_(3.0)
        x = torch.randn(1, 12, 5) * 1.5
        with torch.no_grad():
            ref = m(x).numpy()
        path = str(tmp_path / f"lstm{k}.onnx")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            export_qonnx(m, x, export_path=path, dynamo=False)
        mw = cleanup_model(ModelWrapper(path))
        got = oxe.execute_onnx(mw, {mw.graph.input[0].name: x.numpy()})[mw.graph.output[0].name]
        assert np.array_equal(got, ref)
        assert digitalify.verify(path, n_vectors=16).n_mismatch == 0
