"""Weight ROMs in block RAM: generated VHDL, bit-exactness, latency, plan and cost."""

import pytest

import digitalify
from digitalify.cost import estimate_resources, rom_bits, rom_tiles, stage_features
from digitalify.testing import make_cnn, make_mlp

MLP = dict(weight_bits=5, act_bits=4, seed=2)
FOLD = {"linear_0": (3, 4), "linear_1": (2, 3)}
BRAM = {"linear_0": "bram", "linear_1": "bram"}


def mlp():
    return make_mlp([24, 12, 6], **MLP)


def test_block_ram_rom_is_inferable():
    src = digitalify.convert(mlp(), folding=FOLD, memory=BRAM)["mlp_linear_0.vhd"]
    # Vivado maps an initialised array *signal* with rom_style "block", read in
    # a clocked process, to block RAM (a constant array stays in LUTs)
    assert "signal WROM : wrom_t" in src
    assert 'attribute rom_style of WROM : signal is "block"' in src
    assert "w_rd <= WROM(widx);" in src
    assert "weights in BRAM" in digitalify.convert(mlp(), folding=FOLD, memory=BRAM)["mlp_top.vhd"]
    lut = digitalify.convert(mlp(), folding=FOLD)["mlp_linear_0.vhd"]
    assert "constant WROM" in lut and "rom_style" not in lut


def test_parallel_stage_ignores_block_ram():
    files = digitalify.convert(mlp(), memory=BRAM)
    assert "WROM" not in files["mlp_linear_0.vhd"]


def test_memory_names_are_checked():
    with pytest.raises(ValueError, match="memory names"):
        digitalify.convert(mlp(), folding=FOLD, memory={"linear_9": "bram"})
    with pytest.raises(ValueError, match="'lut' or 'bram'"):
        digitalify.convert(mlp(), folding=FOLD, memory={"linear_0": "uram"})


@pytest.mark.parametrize("pipeline", [None, True, ["acc"]])
def test_block_ram_mlp_in_ghdl(ghdl, pipeline):
    r = digitalify.simulate(mlp(), folding=FOLD, memory=BRAM, pipeline=pipeline, ghdl_path=ghdl)
    assert r.passed, r.log[-2000:]


def test_block_ram_cnn_in_ghdl(ghdl):
    cnn = make_cnn((3, 8, 8), [dict(type="conv", out=8, kernel=3, pad=1), dict(type="maxpool"),
                               dict(type="flatten"), dict(type="linear", out=4, relu=False, bits=8)])
    r = digitalify.simulate(cnn, folding={"linear_0": (2, 9), "linear_1": (1, 16)},
                            memory={"linear_0": "bram", "linear_1": "bram"}, pipeline=True, ghdl_path=ghdl)
    assert r.passed, r.log[-2000:]


def test_block_ram_latency(ghdl):
    """Block RAM reads the weights through two more registers than a LUT ROM
    (synchronous read and output register): two clocks per stage, with or
    without the "products" register."""
    for pipe in ({}, {"pipeline": []}):
        a = digitalify.plan(mlp(), fixed={n: {"fold": list(f), "memory": "lut", **pipe} for n, f in FOLD.items()})
        b = digitalify.plan(mlp(), fixed={n: {"fold": list(f), "memory": "bram", **pipe} for n, f in FOLD.items()})
        assert b.estimate["latency_clocks"] == a.estimate["latency_clocks"] + 2 * 2
        ra = digitalify.simulate(mlp(), plan=a, backpressure=False, ghdl_path=ghdl)
        rb = digitalify.simulate(mlp(), plan=b, backpressure=False, ghdl_path=ghdl)
        assert ra.passed and rb.passed
        assert rb.first_output - ra.first_output == 4


def test_cost_counts_block_ram_tiles():
    m = mlp()
    ir = digitalify.from_qonnx(m)
    p = digitalify.plan(m, fixed={"linear_0": {"fold": [3, 4], "memory": "bram"},
                                  "linear_1": {"fold": [2, 3], "memory": "lut"}})
    f0 = stage_features(ir.get_node("linear_0"), p)
    f1 = stage_features(ir.get_node("linear_1"), p)
    W = ir.get_node("linear_0").attrs["weight"]
    assert "rom_lut" not in f0 and f0["brams"] == rom_tiles(4 * 6, rom_bits(W, 3, 4, 5)) > 0
    assert f1["rom_lut"] > 0 and f1["brams"] == 0
    est = estimate_resources(ir, p)["stages"]
    assert est["linear_0"]["brams"] > 0


def test_planner_moves_large_roms_to_block_ram():
    from digitalify.benchmark import SUITE
    m = SUITE["anomaly_ae"].build()
    p = digitalify.plan(m, fps=1e6)
    assert any(k.get("memory") == "bram" for k in p.nodes.values())
    assert p.estimate["resources"]["brams"] > 0
    # no block RAM in the budget: every ROM stays in LUTs
    q = digitalify.plan(m, fps=1e6, budget={"brams": 0})
    assert all(k.get("memory") != "bram" for k in q.nodes.values())
    # a fixed choice is kept
    r = digitalify.plan(m, fps=1e6, fixed={"linear_0": {"memory": "lut"}})
    assert r.nodes["linear_0"]["memory"] == "lut"


def test_parallel_plan_keeps_luts():
    p = digitalify.plan(mlp())
    assert all(k["memory"] == "lut" for k in p.nodes.values() if k["op"] == "linear")


def test_old_plan_without_memory_builds():
    p = digitalify.plan(mlp(), fixed={n: {"fold": list(f)} for n, f in FOLD.items()}).to_dict()
    for k in p["nodes"].values():
        k.pop("memory", None)
    files = digitalify.convert(mlp(), plan=p)
    assert "constant WROM" in files["mlp_linear_0.vhd"]
