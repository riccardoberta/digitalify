"""The clock-by-clock model of the handshakes against GHDL, and the planner's
check of the FIFO depths with it."""

import pytest

import digitalify
from digitalify.benchmark import SUITE
from digitalify.ir.flowsim import simulate_flow
from digitalify.planner import _handler_of


def flow(name, fps, n_frames=4):
    m = SUITE[name].build()
    p = digitalify.plan(m, fps=fps)
    ir = digitalify.from_qonnx(m, thresholds=p.thresholds_map())
    depths = {n: k["depth"] for n, k in p.nodes.items() if k["op"] == "fifo"}
    return m, p, simulate_flow(ir, _handler_of(p), depths, n_frames=n_frames)


@pytest.mark.parametrize("case", [("unet_tiny", 1e5), ("conv_ae", 1e5), ("resnet_tiny", 2e4),
                                  ("tcn_har", 1e5), ("inception_tiny", 8e4), ("mobilenet_tiny", 2e5)])
def test_planned_networks_keep_their_rate(case):
    _, p, r = flow(*case)
    assert r.interval <= p.estimate["clocks_per_inference"]


def test_check_deepens_what_the_chain_models_miss():
    """The skip connections of the U-Net wait for a descent through folded
    convolutions and upsamplings; without the check the network is slower."""
    m = SUITE["unet_tiny"].build()
    p = digitalify.plan(m, fps=1e5)
    ir = digitalify.from_qonnx(m, thresholds=p.thresholds_map())
    from digitalify.planner import suggest_fifo_depths
    first = {n: d for n, d in suggest_fifo_depths(ir, _handler_of(p)).items()}
    r = simulate_flow(ir, _handler_of(p), first)
    assert r.interval > p.estimate["clocks_per_inference"]


@pytest.mark.parametrize("case", [("conv_ae", 1e5), ("tcn_har", 5e5), ("inception_tiny", 8e4)])
def test_model_matches_ghdl(ghdl, case):
    n = 4
    m, p, r = flow(*case, n_frames=n)
    g = digitalify.simulate(m, plan=p, n_vectors=n, backpressure=False, ghdl_path=ghdl)
    assert g.passed
    model = (r.starts[-1] - r.starts[0]) / (n - 1)
    assert abs(model - g.interval) <= 0.01 * g.interval
