"""Device profiles and build plans (knobs chosen from an objective, editable)."""

import json

import pytest

import digitalify
from digitalify import Plan, get_device
from digitalify.planner import edits
from digitalify.testing import make_cnn, make_mlp

CNN = ((3, 8, 8), [dict(type="conv", out=4, kernel=3, pad=1), dict(type="maxpool"),
                   dict(type="conv", out=6, kernel=3, stride=2), dict(type="flatten"),
                   dict(type="linear", out=5, relu=False, bits=8)])


@pytest.fixture(scope="module")
def mlp():
    return make_mlp([16, 8, 4], seed=5)


@pytest.fixture(scope="module")
def thr_mlp():
    """Small outputs with non-power-of-two scales: "auto" picks thresholds."""
    return make_mlp([16, 8, 4], act_bits=3, output_bits=4, per_channel=True,
                    pow2_scales=False, seed=7)


# ---- devices ------------------------------------------------------------------------

def test_device_lookup():
    assert get_device(None).name == "xc7a200t"
    assert get_device("nexys_video").name == "xc7a200t"
    assert get_device("KV260").name == "xck26"
    assert get_device("xc7a200tsbg484-1").name == "xc7a200t"
    assert get_device("versal").dsp == (27, 24)
    assert get_device({"name": "mine", "family": "7series", "luts": 1, "ffs": 2, "dsps": 3,
                       "brams": 4}).dsps == 3
    with pytest.raises(ValueError, match="Unknown device"):
        get_device("xc9999")
    with pytest.raises(ValueError, match="family"):
        get_device({"name": "x", "family": "stratix", "luts": 1, "ffs": 1, "dsps": 1, "brams": 1})


@pytest.mark.parametrize("family,a,b,fits", [
    ("7series", 25, 18, True), ("7series", 18, 25, True), ("7series", 26, 18, False),
    ("ultrascale_plus", 26, 18, True), ("ultrascale_plus", 27, 19, False), ("versal", 27, 24, True),
])
def test_dsp_width(family, a, b, fits):
    assert get_device(family).fits_one_dsp(a, b) == fits


def test_device_sets_product_registers():
    """MNIST linear_2: acc x MULT needs 3 registers on a 25x18 DSP; the
    automatic depth follows the device."""
    from digitalify.operators.linear import LinearOperator
    ir = digitalify.from_qonnx("examples/mnist/mnist_cnn.onnx")
    node = ir.get_node("linear_2")
    aw = node.attrs["acc_dtype"].bits
    mb = max(int(m).bit_length() for m in node.attrs["requant"]["multiplier"]) + 1
    for dev in ("7series", "ultrascale_plus", "versal"):
        d = get_device(dev)
        assert LinearOperator.auto_mult_depth(node, d) == (1 if d.fits_one_dsp(aw, mb) else 3)
    assert LinearOperator.auto_mult_depth(node, get_device("7series")) == 3


# ---- planning -----------------------------------------------------------------------

def test_default_plan_is_full_pipeline(mlp):
    """No target: fully parallel, every register: the same VHDL as pipeline=True."""
    p = digitalify.plan(mlp)
    assert all(k["estimate"]["parallel"] for k in p.nodes.values())
    assert p.estimate["clocks_per_inference"] == 1
    planned = digitalify.convert(mlp, plan=p)
    piped = digitalify.convert(mlp, pipeline=True)
    assert planned.keys() == piped.keys()
    def code(src):                      # the header comments list the pipeline differently
        return [ln for ln in src.splitlines() if not ln.startswith("--")]
    for f in planned:
        assert code(planned[f]) == code(piped[f]), f
    assert "-- Plan: xc7a200t, maximum throughput at 200 MHz" in planned["mlp_top.vhd"]


def test_fps_target_folds_to_fewest_multipliers(mlp):
    p = digitalify.plan(mlp, fps=12.5e6, clock_mhz=100)            # 8 clocks per inference
    assert p.fold_of("linear_0") == (1, 16) and p.fold_of("linear_1") == (1, 4)
    assert p.estimate["clocks_per_inference"] == 8 and p.estimate["fps"] == 12.5e6
    assert p.estimate["multipliers"] == 20 and not p.notes


def test_plan_simulates_at_estimated_throughput(mlp, ghdl):
    p = digitalify.plan(mlp, fps=12.5e6, clock_mhz=100)
    runs = [digitalify.simulate(mlp, n_vectors=n, ghdl_path=ghdl, backpressure=False, plan=p)
            for n in (4, 8)]
    assert all(r.passed for r in runs)
    assert runs[1].cycles - runs[0].cycles == 4 * p.estimate["clocks_per_inference"]


@pytest.mark.parametrize("fps", [None, 4000, 1000])
def test_planned_cnn_matches_reference(fps, ghdl):
    model = make_cnn(*CNN, seed=1)
    p = digitalify.plan(model, fps=fps, clock_mhz=1)                 # 1e6 / fps clocks
    result = digitalify.simulate(model, n_vectors=3, ghdl_path=ghdl, plan=p)
    assert result.passed, result.summary() + "\n" + result.log[-3000:]
    if fps:
        assert p.estimate["clocks_per_inference"] <= 1e6 / fps
        assert any(not k["estimate"].get("parallel", True) for k in p.nodes.values())


def test_unreachable_target_balances_to_bottleneck():
    model = make_cnn(*CNN, seed=1)
    p = digitalify.plan(model, fps=1e9)
    assert p.notes and "not reachable" in p.notes[0]
    # the pad stage (10x10 beats) bounds the network: linear stages fold down to it
    assert p.estimate["clocks_per_inference"] == 100
    assert not p.nodes["linear_2"]["estimate"]["parallel"]


def test_fixed_fold_rebalances_the_others(mlp):
    p = digitalify.plan(mlp, fps=12.5e6, clock_mhz=100, fixed={"linear_0": {"fold": (1, 2)}})
    assert p.fold_of("linear_0") == (1, 2)                           # 64 clocks: slower than asked
    assert p.estimate["clocks_per_inference"] == 64 and p.estimate["bottleneck"] == "linear_0"
    assert p.fold_of("linear_1") == (1, 1)                           # 32 clocks, fewest multipliers
    assert any("not reachable" in n for n in p.notes)


def test_thresholds_knob(thr_mlp):
    auto = digitalify.plan(thr_mlp)
    assert all(k["thresholds"] for k in auto.nodes.values())
    p = digitalify.plan(thr_mlp, fixed={"linear_0": {"thresholds": False}})
    assert not p.nodes["linear_0"]["thresholds"] and p.nodes["linear_1"]["thresholds"]
    assert "round" in p.nodes["linear_0"]["pipeline"]
    files = digitalify.convert(thr_mlp, plan=p)
    assert "round_reg" in files["mlp_linear_0.vhd"]
    with pytest.raises(ValueError, match="imported network has thresholds"):
        digitalify.convert(digitalify.from_qonnx(thr_mlp), plan=p)


def test_thresholds_knob_simulates(thr_mlp, ghdl):
    p = digitalify.plan(thr_mlp, fps=25e6, clock_mhz=100, fixed={"linear_1": {"thresholds": False}})
    result = digitalify.simulate(thr_mlp, n_vectors=16, ghdl_path=ghdl, plan=p)
    assert result.passed, result.summary() + "\n" + result.log[-3000:]


# ---- files and user edits -----------------------------------------------------------

@pytest.mark.parametrize("ext", [".json", ".yaml"])
def test_save_load_round_trip(mlp, tmp_path, ext):
    p = digitalify.plan(mlp, device="kv260", fps=12.5e6, clock_mhz=100)
    path = tmp_path / f"plan{ext}"
    p.save(path)
    q = Plan.load(path)
    assert q.to_dict() == p.to_dict() and q.device.name == "xck26"
    assert digitalify.convert(mlp, plan=path) == digitalify.convert(mlp, plan=p)


def test_keep_preserves_user_edits(mlp, tmp_path):
    path = tmp_path / "plan.json"
    digitalify.plan(mlp, fps=12.5e6, clock_mhz=100).save(path)
    data = json.loads(path.read_text())
    data["nodes"]["linear_1"]["fold"] = [2, 8]                      # the user's choice
    data["nodes"]["linear_0"]["pipeline"] = ["acc"]
    path.write_text(json.dumps(data))
    assert edits(mlp, path) == {"linear_1": {"fold": [2, 8]}, "linear_0": {"pipeline": ["acc"]}}
    q = digitalify.plan(mlp, fps=25e6, clock_mhz=100, keep=path)    # new target
    assert q.fold_of("linear_1") == (2, 8) and q.nodes["linear_0"]["pipeline"] == ["acc"]
    assert q.fold_of("linear_0") == (2, 16)                          # re-planned: 4 clocks


def test_check_rejects_bad_plans(mlp):
    p = digitalify.plan(mlp).to_dict()
    other = make_mlp([16, 8, 6, 4], seed=1)
    with pytest.raises(ValueError, match="does not match"):
        digitalify.convert(other, plan=p)
    bad = json.loads(json.dumps(p))
    bad["nodes"]["linear_0"]["fold"] = [3, 16]
    with pytest.raises(ValueError, match="must divide"):
        digitalify.convert(mlp, plan=bad)
    bad = json.loads(json.dumps(p))
    bad["nodes"]["linear_0"]["pipeline"] = ["pool"]
    with pytest.raises(ValueError, match="cannot use pipeline"):
        digitalify.convert(mlp, plan=bad)
    bad = json.loads(json.dumps(p))
    bad["nodes"]["linear_0"]["speed"] = 1
    with pytest.raises(ValueError, match="unknown knob"):
        digitalify.convert(mlp, plan=bad)
    bad = json.loads(json.dumps(p))
    bad["nodes"]["linear_0"]["memory"] = "uram"
    with pytest.raises(ValueError, match="memory must be"):
        digitalify.convert(mlp, plan=bad)
    with pytest.raises(ValueError, match="either a plan"):
        digitalify.convert(mlp, plan=p, pipeline=True)
    with pytest.raises(ValueError, match="no knob"):
        digitalify.plan(mlp, fixed={"linear_0": {"speed": 1}})
    with pytest.raises(ValueError, match="not stages"):
        digitalify.plan(mlp, fixed={"linear_7": {"fold": (1, 1)}})


def test_edited_plan_reports_missed_target(mlp):
    p = digitalify.plan(mlp, fps=12.5e6, clock_mhz=100)
    p.nodes["linear_1"]["fold"] = [1, 1]
    p.check(digitalify.from_qonnx(mlp))
    assert p.estimate["clocks_per_inference"] == 32
    assert any("missed" in n for n in p.notes)


# ---- notebook interface -------------------------------------------------------------

def test_plan_renders_as_html(mlp):
    page = digitalify.plan(mlp, fps=12.5e6, clock_mhz=100)._repr_html_()
    assert "<table>" in page and "linear_0" in page and "12,500,000 inferences/s" in page


def test_editor_updates_plan_from_widgets(thr_mlp, tmp_path):
    ui = digitalify.interface(thr_mlp, fps=25e6, clock_mhz=100)
    ws = ui.knob_widgets["linear_0"]
    ws["fold"].value = (1, 1)                                       # 128 clocks per beat
    assert ui.plan.fold_of("linear_0") == (1, 1)
    assert ui.plan.estimate["bottleneck"] == "linear_0" and "missed" in ui.summary_w.value
    ws["acc"].value = False
    ws["mult_depth"].value = 2
    assert "acc" not in ui.plan.nodes["linear_0"]["pipeline"]
    assert "mult:2" in ui.plan.nodes["linear_0"]["pipeline"]
    ws["thresholds"].value = False                                  # re-imports the stage
    assert ui.ir().get_node("linear_0").attrs.get("thresholds") is None
    assert ui.message_w.value == ""
    # a new target keeps the hand-made fold and re-plans the rest
    ui.fps_w.value = 12.5e6
    plan = ui.replan()
    assert plan.fold_of("linear_0") == (1, 1) and not plan.nodes["linear_0"]["thresholds"]
    assert ui.knob_widgets["linear_0"]["fold"].value == (1, 1)
    files = ui.build()
    assert "mlp_top.vhd" in files and "-- Plan: xc7a200t" in files["mlp_top.vhd"]
    ui.save(tmp_path / "p.json")
    assert Plan.load(tmp_path / "p.json").fold_of("linear_0") == (1, 1)


def test_editor_shows_errors_instead_of_raising(mlp):
    ui = digitalify.interface(mlp)
    ui.device_w.value = "no_such_fpga"
    ui._guard(ui.replan)
    assert "Unknown device" in ui.message_w.value


def test_editor_simulates(mlp, ghdl):
    ui = digitalify.interface(mlp, fps=12.5e6, clock_mhz=100)
    assert ui.simulate(n_vectors=4, ghdl_path=ghdl).passed
