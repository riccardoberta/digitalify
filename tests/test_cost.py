"""Resource model and resource-budget planning."""

import numpy as np
import pytest

import digitalify
from digitalify.calibration import build_case
from digitalify.cost import (
    CostModel,
    bram_tiles,
    csd_digits,
    estimate_resources,
    fit,
    load_model,
    nnls,
    stage_features,
)
from digitalify.planner import Plan, normalize_budget


@pytest.fixture(scope="module")
def jet():
    return build_case("jet_mlp")


def test_csd_digits():
    assert [csd_digits(v) for v in (0, 1, 2, 3, 7, -7, 5, 15, 11, 85)] == [0, 1, 1, 2, 2, 2, 2, 2, 3, 4]


def test_bram_tiles():
    assert bram_tiles(1024, 18) == 0.5          # one RAMB18
    assert bram_tiles(512, 72) == 1.0           # two RAMB18 side by side
    assert bram_tiles(4096, 9) == 1.0


def test_nnls_recovers_non_negative_solution():
    rng = np.random.default_rng(0)
    A = rng.random((60, 6))
    x = np.array([2.0, 0, 0.5, 0, 3.0, 1.0])
    assert np.allclose(nnls(A, A @ x), x, atol=1e-8)
    assert (nnls(A, -A @ x) >= 0).all()


def test_features_follow_the_architecture(jet):
    par = digitalify.plan(jet)
    fold = digitalify.plan(jet, fps=2e6)
    ir = digitalify.from_qonnx(jet)
    node = ir.nodes[0]
    fp, ff = stage_features(node, par), stage_features(node, fold)
    assert fp["cmul_terms"] > 0 and "vmul_bits" not in fp          # constant products
    assert ff["vmul_bits"] > 0 and "cmul_terms" not in ff          # multipliers + weight ROM
    assert ff.get("rom_lut", 0) + ff["brams"] > 0


def test_plan_estimates_resources(jet):
    p = digitalify.plan(jet)
    res = p.estimate["resources"]
    assert set(res) == {"luts", "ffs", "dsps", "brams"}
    assert res["luts"] == pytest.approx(sum(k["estimate"]["luts"] for k in p.nodes.values()), abs=1)
    assert p.estimate["utilization"]["luts"] == pytest.approx(100 * res["luts"] / p.device.luts, abs=0.1)
    assert "LUT" in p.summary() and "<th>LUT</th>" in p._repr_html_()
    folded = digitalify.plan(jet, fps=2e6)
    assert folded.estimate["resources"]["luts"] < res["luts"] / 3


def test_shipped_model_and_fallback():
    m = load_model("xc7a200t")
    assert m.coefficients["luts"] and m.error["luts"]["median"] < 0.5
    assert "calibrated on" in m.source
    assert "not calibrated" in load_model("kv260").source


def test_fit_on_synthetic_measurements(jet):
    """Measurements made from known coefficients are fitted back exactly."""
    truth = {"cmul_bits": 0.3, "vmul_bits": 1.1, "rom_lut": 1.0, "skid_bits": 0.5, "is_linear": 20}
    samples = []
    for fps in (None, 20e6, 2e6):
        p = digitalify.plan(jet, fps=fps)
        ir = digitalify.from_qonnx(jet)
        stages = {}
        for n in ir.nodes:
            f = stage_features(n, p)
            luts = sum(c * f.get(k, 0) for k, c in truth.items())
            stages[n.name] = {"luts": luts, "flip_flops": f["skid_bits"] * 2, "dsps": f["dsps"],
                              "brams": f["brams"], "lut_ram": 0, "srls": 0}
        samples.append({"run": f"jet@{fps}", "case": "jet_mlp", "fps": fps, "pipeline": True,
                        "plan": p.to_dict(), "stages": stages})
    model = fit({"device": "xc7a200t", "family": "7series", "samples": samples})
    p = digitalify.plan(jet, fps=20e6)
    est = estimate_resources(digitalify.from_qonnx(jet), p, model)
    meas = sum(s["luts"] for s in samples[1]["stages"].values())
    assert est["total"]["luts"] == pytest.approx(meas, rel=1e-3)
    assert CostModel.from_dict(model.to_dict()).coefficients == model.coefficients


def test_budget_normalisation():
    dev = digitalify.get_device("xc7a200t")
    assert normalize_budget(0.5, dev)["luts"] == 67300
    b = normalize_budget({"lut": 20000, "dsps": 0.1}, dev)
    assert b == {"luts": 20000.0, "dsps": 74.0}
    with pytest.raises(ValueError, match="Unknown resource"):
        normalize_budget({"uram": 1}, dev)


def test_budget_folds_until_it_fits(jet):
    full = digitalify.plan(jet)
    cap = full.estimate["resources"]["luts"] / 4
    p = digitalify.plan(jet, budget={"luts": cap})
    assert p.estimate["resources"]["luts"] <= cap
    assert p.estimate["fps"] < full.estimate["fps"]
    assert not any("does not fit" in n for n in p.notes)
    # a target above what fits is lowered, with a note
    q = digitalify.plan(jet, fps=full.estimate["fps"], budget={"luts": cap})
    assert q.estimate["resources"]["luts"] <= cap
    assert any("lowered" in n for n in q.notes)
    # the budget survives save / load and re-planning keeps it
    again = Plan.from_dict(p.to_dict())
    assert again.objective["budget"] == {"luts": pytest.approx(cap, abs=0.1)}


def test_impossible_budget_is_noted(jet):
    p = digitalify.plan(jet, budget={"luts": 10})
    assert any("does not fit" in n for n in p.notes)
    assert p.estimate["multipliers"] < digitalify.plan(jet, fps=2e6).estimate["multipliers"]


def test_keep_preserves_edits_under_budget(jet):
    p = digitalify.plan(jet, budget=0.05)
    first = next(iter(p.nodes))
    p.nodes[first]["fold"] = [1, 1]
    q = digitalify.plan(jet, budget=0.05, keep=p)
    assert q.nodes[first]["fold"] == [1, 1]


def test_editor_budget(jet):
    pytest.importorskip("ipywidgets")
    ui = digitalify.interface(jet)
    full = ui.plan.estimate["resources"]["luts"]
    ui.budget_w.value = round(100 * full / 4 / ui.plan.device.luts, 1)
    ui.replan()
    assert ui.plan.estimate["resources"]["luts"] <= full / 4 * 1.01
    assert "Budget" in ui.budget_w.description and "Resources (estimated)" in ui.summary_w.value
