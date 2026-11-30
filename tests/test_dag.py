"""Branching networks: Add / Concat joins, broadcast, branch FIFOs."""

import copy

import numpy as np
import pytest

import digitalify
from digitalify.exceptions import QONNXImportError, UnsupportedOperatorError
from digitalify.ir.dag import fifo_depths, network_need, stage_need
from digitalify.planner import Plan
from digitalify.testing import make_cnn

HEAD = [dict(type="gap"), dict(type="flatten"), dict(type="linear", out=5, relu=False, bits=8)]


def resnet_small(seed=3):
    """conv, a residual block (two 3x3 convs + identity), an inception-like
    concat (3x3 conv | 1x1 conv), global pooling, linear."""
    return make_cnn((4, 8, 8), [
        dict(type="conv", out=8, kernel=3, pad=1),
        dict(type="block", body=[dict(type="conv", out=8, kernel=3, pad=1),
                                 dict(type="conv", out=8, kernel=3, pad=1, relu=False, bits=5)]),
        dict(type="block", body=[dict(type="conv", out=8, kernel=3, pad=1)],
             shortcut=[dict(type="conv", out=4, kernel=1)], merge="concat"),
        *HEAD], weight_bits=4, act_bits=4, name="res_small", seed=seed)


def resnet_down(seed=5):
    """A downsampling residual block (stride-2 body, 1x1 stride-2 shortcut),
    with a block directly on the network input and a nested block."""
    inner = dict(type="block", body=[dict(type="conv", out=8, kernel=3, pad=1, relu=False, bits=4)])
    return make_cnn((4, 8, 8), [
        dict(type="block", body=[dict(type="conv", out=4, kernel=3, pad=1, relu=False, bits=6)],
             bits=6),
        dict(type="block", body=[dict(type="conv", out=8, kernel=3, stride=2, pad=1), inner],
             shortcut=[dict(type="conv", out=8, kernel=1, stride=2, relu=False, bits=5)]),
        *HEAD], weight_bits=4, act_bits=4, name="res_down", seed=seed)


def res_mlp(seed=7):
    """Residual MLP: one beat per inference."""
    return make_cnn((16,), [
        dict(type="linear", out=16),
        dict(type="block", body=[dict(type="linear", out=32), dict(type="linear", out=16, relu=False, bits=5)]),
        dict(type="linear", out=5, relu=False, bits=8)], weight_bits=4, act_bits=4, name="res_mlp", seed=seed)


# ---------------------------------------------------------------------------
# Import and reference
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("build", [resnet_small, resnet_down, res_mlp])
def test_reference_matches_qonnx(build):
    r = digitalify.verify(build(), n_vectors=24)
    assert r.passed, r.summary()
    assert r.max_error_lsb == 0


def test_import_structure():
    ir = digitalify.from_qonnx(resnet_small())
    add = next(n for n in ir.nodes if n.op_type == "add")
    concat = next(n for n in ir.nodes if n.op_type == "concat")
    assert [ir.get_node(s).op_type for s in add.input_names] == ["fifo", "fifo"]
    assert add.attrs["relu"] and add.attrs["requant"] is not None
    assert (np.asarray(add.attrs["mult"]) > 0).all()
    assert concat.out_features == sum(s[2] for s in concat.input_shapes)
    # the block input is broadcast to the body and the shortcut
    src = ir.get_node(ir.get_node(add.input_names[1]).input_names[0])
    assert len(ir.consumers(src.name)) == 2
    assert not ir.is_chain
    ir.validate()


def test_input_fork_and_downsampling():
    ir = digitalify.from_qonnx(resnet_down())
    assert len(ir.consumers("__input__")) == 2
    assert sum(n.op_type == "add" for n in ir.nodes) == 3


def test_concat_with_per_channel_scales_feeds_a_linear():
    """Branches quantised with different scales: the next layer folds the
    scale ratios into its weights."""
    m = make_cnn((4, 6, 6), [
        dict(type="block", body=[dict(type="conv", out=4, kernel=3, pad=1)],
             shortcut=[dict(type="conv", out=2, kernel=1)], merge="concat"),
        dict(type="conv", out=4, kernel=1), *HEAD], weight_bits=4, act_bits=4, name="cat", seed=2)
    ir = digitalify.from_qonnx(m)
    cat = next(n for n in ir.nodes if n.op_type == "concat")
    assert cat.out_features == 6
    assert digitalify.verify(m, n_vectors=16).passed


def test_unrelated_scales_need_a_quant():
    body = [dict(type="conv", out=4, kernel=3, pad=1, relu=False, bits=6),
            dict(type="quant", bits=6, scale=0.0371)]
    approx = make_cnn((4, 6, 6), [dict(type="quant", bits=6, scale=0.0529),
                                  dict(type="block", body=body), *HEAD],
                      weight_bits=4, act_bits=4, name="approx", seed=4)
    ir = digitalify.from_qonnx(approx)
    add = next(n for n in ir.nodes if n.op_type == "add")
    assert not add.attrs["requant"]["exact"]
    r = digitalify.verify(approx, n_vectors=32, tolerance_lsb=1)
    assert r.passed, r.summary()
    bad = make_cnn((4, 6, 6), [dict(type="quant", bits=6, scale=0.0529),
                               dict(type="block", body=body, relu=False, bits=None), *HEAD],
                   weight_bits=4, act_bits=4, name="bad", seed=4)
    with pytest.raises(QONNXImportError, match="no small common unit"):
        digitalify.from_qonnx(bad)


def test_broadcast_add_is_rejected():
    from onnx import helper

    from tests.conftest import make_graph, quant_node
    inits = {"W": np.ones((4, 1), dtype=np.float32)}
    nodes = [quant_node("global_in", "x", "qi", inits, 0.25, 4),
             helper.make_node("MatMul", ["x", "W"], ["m"], name="mm"),
             helper.make_node("Add", ["x", "m"], ["y"], name="add"),
             quant_node("y", "global_out", "qo", inits, 0.25, 8)]
    model = make_graph(nodes, inits, [1, 4], [1, 4])
    with pytest.raises(UnsupportedOperatorError, match="broadcasting"):
        digitalify.from_qonnx(model)


# ---------------------------------------------------------------------------
# Beat dependencies and FIFO depths
# ---------------------------------------------------------------------------

def test_stage_need():
    from digitalify.ir.node import IRNode
    from digitalify.ir.types import IntType
    t = IntType(4, False)
    pad = IRNode("p", "pad", ["__input__"], (2, 2, 1), (4, 4, 1), t, t, {"pads": (1, 1, 1, 1), "value": 0})
    assert stage_need(pad).tolist() == [-1, -1, -1, -1, -1, 0, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3]
    swg = IRNode("s", "swg", ["__input__"], (4, 4, 1), (2, 2, 9), t, t, {"kernel": (3, 3), "stride": (1, 1)})
    assert stage_need(swg).tolist() == [10, 11, 14, 15]
    gp = IRNode("g", "global_pool", ["__input__"], (4, 4, 1), (1, 1, 1), t, t, {"mode": "sum"})
    assert stage_need(gp).tolist() == [15]


def test_fifo_depths_long_and_short_branch():
    ir = digitalify.from_qonnx(resnet_small())
    need = network_need(ir)
    assert need[ir.nodes[-1].name].tolist() == [63]
    lags = {n.name: n.attrs["lag"] for n in ir.nodes if "join" in n.attrs}
    # the conv branches never wait; the identity / 1x1 branches do
    assert lags["fifo_0"] == 0 and lags["fifo_2"] == 0
    assert lags["fifo_1"] > 8 and lags["fifo_3"] > 8
    # latency makes the short branch hold more, never less
    more = fifo_depths(ir, lambda n: 5, 1.0)
    assert all(more[k] >= v for k, v in lags.items())


def test_vector_residual_needs_latency_slack():
    ir = digitalify.from_qonnx(res_mlp())
    lags = [n.attrs["lag"] for n in ir.nodes if n.op_type == "fifo"]
    assert max(lags) <= 1
    p = digitalify.plan(res_mlp())
    depths = [k["depth"] for k in p.nodes.values() if k["op"] == "fifo"]
    assert max(depths) >= 10            # one inference per clock: the body's latency in beats


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def test_plan_fifo_knobs():
    m = resnet_small()
    p = digitalify.plan(m)
    fifos = {n: k for n, k in p.nodes.items() if k["op"] == "fifo" and n.startswith("fifo")}
    assert len(fifos) == 4 and all("estimate" in k for k in fifos.values())
    assert "depth" in p.summary() and "fifo_1" in p._repr_html_()
    again = Plan.from_dict(p.to_dict())
    assert again.nodes["fifo_1"]["depth"] == p.nodes["fifo_1"]["depth"]
    # a depth set by hand survives re-planning; one below the lag gets a note
    lag = digitalify.from_qonnx(m).get_node("fifo_1").attrs["lag"]
    p.nodes["fifo_1"]["depth"] = lag - 3
    q = digitalify.plan(m, keep=p)
    assert q.nodes["fifo_1"]["depth"] == lag - 3
    assert any("deadlock" in n for n in q.notes)
    with pytest.raises(ValueError, match="non-negative"):
        digitalify.plan(m, fixed={"fifo_1": {"depth": -1}})


def test_latency_is_the_slowest_path():
    m = resnet_small()
    p = digitalify.plan(m)
    lat = digitalify.VHDLGenerator(plan=p).latency(digitalify.from_qonnx(m))
    assert lat == p.estimate["latency_clocks"]
    per_stage = sum(k["estimate"]["latency"] for k in p.nodes.values())
    assert lat < per_stage + 200


def test_generator_wires_forks_and_fifos():
    m = resnet_small()
    p = digitalify.plan(m)
    files = digitalify.convert(m, plan=p)
    top = files["res_small_top.vhd"]
    assert "res_small_fork.vhd" in files
    assert "generic map (N => 2)" in top
    # depth-0 FIFOs are wired through, the others are instantiated
    assert "res_small_fifo_0.vhd" not in files and "res_small_fifo_1.vhd" in files
    assert f"DEPTH : positive := {p.nodes['fifo_1']['depth']}" in files["res_small_fifo_1.vhd"]
    assert "in1_valid" in files["res_small_add_0.vhd"]
    # chains keep their old structure
    chain = digitalify.convert(make_cnn((4, 6, 6), [dict(type="conv", out=4), *HEAD], name="ch"))
    assert "ch_fork.vhd" not in chain


def test_editor_fifo_depth():
    pytest.importorskip("ipywidgets")
    ui = digitalify.interface(resnet_small())
    ws = ui.knob_widgets["fifo_1"]["depth"]
    ws.value = 3
    assert ui.plan.nodes["fifo_1"]["depth"] == 3
    assert "deadlock" in ui.summary_w.value


# ---------------------------------------------------------------------------
# Hardware (GHDL)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("build,fps", [(resnet_small, None), (resnet_small, 2e5), (resnet_down, None),
                                       (resnet_down, 1e5), (res_mlp, None), (res_mlp, 5e6)])
def test_vhdl_matches_reference(ghdl, build, fps):
    m = build()
    p = digitalify.plan(m, fps=fps)
    r = digitalify.simulate(m, plan=p, n_vectors=6, ghdl_path=ghdl)
    assert r.passed, r.summary() + "\n" + r.log[-2000:]


@pytest.mark.parametrize("build", [resnet_small, res_mlp])
def test_branches_do_not_slow_the_network(ghdl, build):
    """With the suggested FIFO depths the network runs at the estimated
    rate: one inference every clocks_per_inference clocks."""
    m = build()
    p = digitalify.plan(m)
    n = 8
    r = digitalify.simulate(m, plan=p, n_vectors=n, backpressure=False, ghdl_path=ghdl)
    assert r.passed
    interval = (r.cycles - r.first_output) / (n - 1)
    assert interval <= p.estimate["clocks_per_inference"] * 1.02


def test_too_shallow_fifo_deadlocks(ghdl):
    """The computed minimum is safe; well below it the network stalls."""
    m = resnet_small()
    ir = digitalify.from_qonnx(m)
    p = digitalify.plan(m)
    lag = ir.get_node("fifo_1").attrs["lag"]
    ok = copy.deepcopy(p)
    ok.nodes["fifo_1"]["depth"] = lag
    assert digitalify.simulate(m, plan=ok, n_vectors=3, ghdl_path=ghdl).passed
    bad = copy.deepcopy(p)
    bad.nodes["fifo_1"]["depth"] = lag // 2
    r = digitalify.simulate(m, plan=bad, n_vectors=3, ghdl_path=ghdl)
    assert not r.passed and r.n_passed == 0


# ---------------------------------------------------------------------------
# Smoothing FIFOs (bursty input of folded linear stages)
# ---------------------------------------------------------------------------

def test_smoothing_fifo_only_for_folded_stages():
    from digitalify.benchmark import SUITE
    m = SUITE["mnist_cnn"].build()
    ir = digitalify.from_qonnx(m)
    smooth = [n for n in ir.nodes if n.op_type == "fifo" and "feeds" in n.attrs]
    assert [n.attrs["feeds"] for n in smooth] == ["linear_0", "linear_1"]
    assert [n.name for n in smooth] == ["smooth_0", "smooth_1"]
    parallel = digitalify.plan(m)
    assert all(parallel.nodes[n.name]["depth"] == 0 for n in smooth)
    folded = digitalify.plan(m, fps=2e4)
    assert folded.nodes["smooth_1"]["depth"] > 0     # pooled, bursty input of a folded conv
    files = digitalify.convert(m, plan=parallel)
    assert not any("smooth" in f for f in files)     # depth 0: no hardware


def test_old_plan_without_fifos_still_loads():
    from digitalify.benchmark import SUITE
    m = SUITE["mnist_cnn"].build()
    p = digitalify.plan(m, fps=2e4)
    data = p.to_dict()
    data["nodes"] = {n: k for n, k in data["nodes"].items() if k["op"] != "fifo"}
    old = Plan.from_dict(data)
    old.check(digitalify.from_qonnx(m))
    assert old.nodes["smooth_1"]["depth"] == p.nodes["smooth_1"]["depth"]
    assert list(old.nodes) == list(p.nodes)


def test_folded_cnn_meets_its_estimate(ghdl):
    """A folded conv behind a padded / pooled sliding window keeps working
    through the gaps: the simulated rate is the planned one."""
    from digitalify.benchmark import SUITE
    m = SUITE["mnist_cnn"].build()
    p = digitalify.plan(m, fps=2e4)
    n = 3
    r = digitalify.simulate(m, plan=p, n_vectors=n, backpressure=False, ghdl_path=ghdl)
    assert r.passed
    assert (r.cycles - r.first_output) / (n - 1) <= p.estimate["clocks_per_inference"] * 1.01


def test_strided_conv_behind_a_join_meets_its_estimate(ghdl):
    """A strided folded conv fed by a join stalls its producer, whose
    upstream has no slack: the smoothing FIFO must absorb that too."""
    from digitalify.benchmark import SUITE
    m = SUITE["inception_tiny"].build()
    p = digitalify.plan(m, fps=2e4)
    n = 3
    r = digitalify.simulate(m, plan=p, n_vectors=n, backpressure=False, ghdl_path=ghdl)
    assert r.passed
    assert (r.cycles - r.first_output) / (n - 1) <= p.estimate["clocks_per_inference"] * 1.01
