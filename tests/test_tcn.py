"""Temporal convolutional networks: dilated and causal convolutions, Slice
(chomp, last time step), and the border FIFO in front of a padded window."""

import numpy as np
import pytest

import digitalify
from digitalify import QONNXImportError, UnsupportedOperatorError
from digitalify.benchmark import SUITE, _tcn_block
from digitalify.cost import stage_features
from digitalify.testing import make_cnn

HEAD = [dict(type="slice", start=-1), dict(type="flatten"), dict(type="linear", out=4, relu=False, bits=8)]


def tcn(head=HEAD):
    return make_cnn((3, 32), [dict(type="conv", out=8, kernel=1), _tcn_block(8, 1, chomp=True),
                              _tcn_block(8, 2), _tcn_block(8, 4)] + head,
                    weight_bits=4, act_bits=4, name="tcn", seed=3)


def stages(ir, op):
    return [n for n in ir.nodes if n.op_type == op]


def test_tcn_lowers_to_dilated_windows_and_crops():
    ir = digitalify.from_qonnx(tcn())
    dil = [tuple(n.attrs.get("dilation", (1, 1))) for n in stages(ir, "swg")]
    assert dil == [(1, 1)] * 2 + [(1, 2)] * 2 + [(1, 4)] * 2
    # causal padding: the border is at the beginning of the sequence only
    assert [n.attrs["pads"] for n in stages(ir, "pad")][2:] == [(0, 4, 0, 0)] * 2 + [(0, 8, 0, 0)] * 2
    chomp, last = stages(ir, "crop")
    assert chomp.input_shape[1] == 34 and chomp.output_shape[1] == 32 and chomp.attrs["begin"] == (0, 0)
    assert last.output_shape == (1, 1, 8) and last.attrs["begin"] == (0, 31)
    assert digitalify.verify(tcn()).n_mismatch == 0


def test_dilated_2d_conv_matches_qonnx():
    m = make_cnn((2, 12, 12), [dict(type="conv", out=4, kernel=3, dilation=2, pad=2),
                               dict(type="conv", out=4, kernel=3, dilation=3, stride=2), dict(type="flatten"),
                               dict(type="linear", out=3, relu=False, bits=8)], seed=5)
    ir = digitalify.from_qonnx(m)
    assert [n.attrs.get("dilation") for n in stages(ir, "swg")] == [(2, 2), (3, 3)]
    assert digitalify.verify(m).n_mismatch == 0


def test_slice_errors():
    bad_axis = make_cnn((3, 16), [dict(type="conv", out=4, kernel=3), dict(type="slice", end=-2)], seed=1)
    # Slice of the channel axis instead of time
    for n in bad_axis.graph.node:
        if n.op_type == "Slice":
            ax = next(i for i in bad_axis.graph.initializer if i.name == n.input[3])
            ax.CopyFrom(__import__("onnx").numpy_helper.from_array(np.array([1], dtype=np.int64), ax.name))
    with pytest.raises(UnsupportedOperatorError, match="spatial axes"):
        digitalify.from_qonnx(bad_axis)
    empty = make_cnn((3, 16), [dict(type="conv", out=4, kernel=3), dict(type="slice", start=5, end=5)], seed=1)
    with pytest.raises(QONNXImportError, match="empty"):
        digitalify.from_qonnx(empty)


@pytest.mark.parametrize("fold", [False, True])
def test_tcn_in_ghdl(ghdl, fold):
    plan = digitalify.plan(tcn(), fps=2e5) if fold else None
    r = digitalify.simulate(tcn(), plan=plan, ghdl_path=ghdl)
    assert r.passed, r.log[-2000:]


def test_dilated_2d_conv_in_ghdl(ghdl):
    m = make_cnn((2, 10, 10), [dict(type="conv", out=4, kernel=3, dilation=2, pad=2),
                               dict(type="maxpool"), dict(type="flatten"),
                               dict(type="linear", out=3, relu=False, bits=8)], seed=6)
    r = digitalify.simulate(m, folding={"linear_0": (2, 6)}, ghdl_path=ghdl)
    assert r.passed, r.log[-2000:]


def test_dilated_window_cost():
    ir = digitalify.from_qonnx(tcn())
    a, b = (n for n in stages(ir, "swg") if n.attrs.get("dilation") == (1, 4))
    f = stage_features(a)
    pix = a.input_shape[2] * a.input_dtype.bits
    assert f["win_bits"] == 3 * pix and f["lb_bits"] == 0         # one row: no line buffer
    assert f["win_delay_bits"] == 2 * 3 * pix                     # 3 columns between each pair of taps
    crop = stage_features(stages(ir, "crop")[0])
    assert crop["crop_bits"] > 0


def test_border_fifo_keeps_the_producer_going(ghdl):
    """A dilation-8 causal conv emits 16 border beats at the start of every
    sequence; its producer, folded to the same rate, would stall through
    them and never make the time up without the border FIFO."""
    m = SUITE["tcn_har"].build()
    p = digitalify.plan(m, fps=5e5)
    border = {n: k["depth"] for n, k in p.nodes.items() if n.startswith("border")}
    assert max(border.values()) > 0
    n = 6
    r = digitalify.simulate(m, plan=p, n_vectors=n, backpressure=False, ghdl_path=ghdl)
    assert r.passed
    assert (r.cycles - r.first_output) / (n - 1) <= p.estimate["clocks_per_inference"] * 1.015
    # without them it is slower
    q = p.to_dict()
    for name in border:
        q["nodes"][name]["depth"] = 0
    r0 = digitalify.simulate(m, plan=digitalify.Plan.from_dict(q), n_vectors=n, backpressure=False,
                             ghdl_path=ghdl)
    assert r0.cycles - r0.first_output > r.cycles - r.first_output


@pytest.mark.parametrize("fps", [2e4, 1e5])
def test_tcn_meets_its_estimate(ghdl, fps):
    m = SUITE["tcn_har"].build()
    p = digitalify.plan(m, fps=fps)
    n = 3
    r = digitalify.simulate(m, plan=p, n_vectors=n, backpressure=False, ghdl_path=ghdl)
    assert r.passed
    assert (r.cycles - r.first_output) / (n - 1) <= p.estimate["clocks_per_inference"] * 1.01
