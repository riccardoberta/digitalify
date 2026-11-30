"""Autoencoders and U-Nets: upsampling (Resize, ConvTranspose), a vector
reshaped back into an image, image-shaped outputs and long skip connections."""

import pytest

import digitalify
from digitalify import UnsupportedOperatorError
from digitalify.benchmark import SUITE
from digitalify.cost import stage_features
from digitalify.testing import make_cnn

HEAD = [dict(type="conv", out=3, kernel=1, relu=False, bits=8)]
BASE = [dict(type="conv", out=4, kernel=3, pad=1)]


def stages(ir, op):
    return [n for n in ir.nodes if n.op_type == op]


UPSAMPLING = {
    "nearest_2d": ((3, 6, 5), [dict(type="upsample", scale=2)]),
    "nearest_half_pixel": ((3, 6, 5), [dict(type="upsample", scale=2, ctm="half_pixel",
                                            nearest_mode="round_prefer_floor")]),
    "nearest_1d": ((3, 12), [dict(type="upsample", scale=3)]),
    "convt_2x2": ((3, 6, 5), [dict(type="convt", out=5, kernel=2, bn=True)]),
    "convt_1d": ((3, 12), [dict(type="convt", out=5, kernel=2)]),
    "convt_3x3_s2": ((3, 6, 5), [dict(type="convt", out=5, kernel=3, stride=2, pad=1, output_padding=1)]),
    "convt_4x4_s2": ((3, 6, 5), [dict(type="convt", out=5, kernel=4, stride=2, pad=1)]),
    "convt_s1": ((3, 6, 5), [dict(type="convt", out=5, kernel=3, stride=1, pad=1)]),
}


def model(case, seed=1):
    shape, layers = UPSAMPLING[case]
    return make_cnn(shape, BASE + layers + HEAD, seed=seed)


@pytest.mark.parametrize("case", list(UPSAMPLING))
def test_upsampling_matches_qonnx(case):
    assert digitalify.verify(model(case)).n_mismatch == 0


def test_upsampling_lowering():
    modes = {c: [n.attrs["mode"] for n in stages(digitalify.from_qonnx(model(c)), "upsample")]
             for c in UPSAMPLING}
    assert modes["nearest_2d"] == ["nearest"]
    assert modes["convt_2x2"] == modes["convt_1d"] == ["shuffle"]       # kernel = stride: no zeros
    assert modes["convt_3x3_s2"] == modes["convt_4x4_s2"] == ["zeros"]
    assert modes["convt_s1"] == []                                      # a flipped convolution
    ir = digitalify.from_qonnx(model("convt_2x2"))
    up = stages(ir, "upsample")[0]
    assert up.input_shape == (6, 5, 20) and up.output_shape == (12, 10, 5)
    assert ir.output_stream == (12, 10, 3)


def test_unsupported_resize():
    m = make_cnn((3, 6, 5), BASE + [dict(type="upsample", scale=2, ctm="align_corners")] + HEAD, seed=1)
    with pytest.raises(UnsupportedOperatorError, match="repeat"):
        digitalify.from_qonnx(m)


def test_vector_back_to_image():
    m = SUITE["conv_ae"].build()
    ir = digitalify.from_qonnx(m)
    (u,) = stages(ir, "unflatten")
    assert u.input_shape == (1, 1, 784) and u.output_shape == (7, 7, 16)
    assert sorted(u.attrs["order"]) == list(range(784))
    assert ir.output_stream == (28, 28, 1)
    assert digitalify.verify(m).n_mismatch == 0


def test_upsample_cost_features():
    ir = digitalify.from_qonnx(model("convt_2x2"))
    f = stage_features(stages(ir, "upsample")[0])
    pix = 5 * ir.get_node(stages(ir, "upsample")[0].name).input_dtype.bits
    assert f["lb_bits"] == 5 * 2 * pix              # the second row of every block, one input row
    z = stage_features(stages(digitalify.from_qonnx(model("convt_3x3_s2")), "upsample")[0])
    assert "lb_bits" not in z                       # zero insertion needs no line buffer


@pytest.mark.parametrize("case", ["nearest_2d", "convt_2x2", "convt_1d", "convt_3x3_s2"])
@pytest.mark.parametrize("fold", [False, True])
def test_upsampling_in_ghdl(ghdl, case, fold):
    m = model(case)
    plan = digitalify.plan(m, fps=2e5) if fold else None
    r = digitalify.simulate(m, plan=plan, ghdl_path=ghdl)
    assert r.passed, r.log[-2000:]


@pytest.mark.parametrize("fps", [2e4, 1e5, 3e5])
def test_autoencoder_meets_its_estimate(ghdl, fps):
    """The border FIFO in front of the upsampling keeps the stage before it
    going while the upsampling replays a row."""
    m = SUITE["conv_ae"].build()
    p = digitalify.plan(m, fps=fps)
    r = digitalify.simulate(m, plan=p, n_vectors=6, backpressure=False, ghdl_path=ghdl)
    assert r.passed
    assert r.interval <= p.estimate["clocks_per_inference"] * 1.01


def test_unet_in_ghdl(ghdl):
    m = SUITE["unet_tiny"].build()
    assert digitalify.verify(m).n_mismatch == 0
    p = digitalify.plan(m, fps=1e5)
    r = digitalify.simulate(m, plan=p, n_vectors=6, backpressure=False, ghdl_path=ghdl)
    assert r.passed, r.log[-2000:]
    assert r.interval <= p.estimate["clocks_per_inference"] * 1.01
