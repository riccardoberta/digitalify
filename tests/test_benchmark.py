"""Benchmark suite and runner (synthesis replaced by a fake service)."""

import pytest

import digitalify
from digitalify.benchmark import SUITE, BenchmarkReport, run_benchmark
from digitalify.synthesis import SynthesisError


class FakeVivado:
    """Stands in for VivadoService: utilisation grows with the VHDL size."""

    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    def board_for(self, device):
        return "nexys_video"

    def synthesize(self, files, top, device, clock_period_ns):
        self.calls.append((top, device, clock_period_ns))
        if any(top.startswith(f) for f in self.fail):
            raise SynthesisError("Vivado ran out of memory")
        size = sum(len(s) for s in files.values())
        return {"utilization": {"luts": size // 50, "flip_flops": size // 80, "dsps": 4, "brams": 1.5},
                "timing": {"fmax_mhz": 180.0, "wns_ns": -0.5}, "power": None, "elapsed_sec": 1.0,
                "board": device, "job_id": "x"}


@pytest.mark.parametrize("name", sorted(SUITE))
def test_every_case_plans_and_meets_its_target(name):
    case = SUITE[name]
    model = case.build()
    p = digitalify.plan(model, fps=case.fps)
    assert not p.notes, p.notes
    if case.fps:
        assert p.estimate["fps"] >= case.fps
    digitalify.convert(model, plan=p)


def test_suite_spans_families():
    families = {c.family for c in SUITE.values()}
    assert {"MLP", "CNN", "1-D CNN", "Depthwise CNN", "Autoencoder"} <= families
    parallel = [c for c in SUITE.values() if c.fps is None]
    assert parallel and len(parallel) < len(SUITE)


def test_run_with_fake_synthesis(tmp_path):
    vivado = FakeVivado(fail=["lowbit"])
    path = tmp_path / "bench.json"
    report = run_benchmark(["jet_mlp", "lowbit_mlp", "anomaly_ae"], simulate=False, synthesize=True,
                           vivado=vivado, save_to=path, progress=False)
    assert [c[2] for c in vivado.calls] == [5.0] * 3              # 200 MHz on xc7a200t
    jet = report["jet_mlp"]
    assert jet.verify_passed and jet.util("luts") > 0 and jet.fmax_mhz == 180
    assert jet.achieved_fps == pytest.approx(180e6)                # 1 clock per inference
    assert "out of memory" in report["lowbit_mlp"].error
    ae = report["anomaly_ae"]
    assert ae.achieved_fps == pytest.approx(180e6 / ae.estimate["clocks_per_inference"])

    loaded = BenchmarkReport.load(path)
    assert loaded.to_dict() == report.to_dict()
    assert "jet_mlp" in loaded.summary() and "<table>" in loaded._repr_html_()
    worse = BenchmarkReport.load(path)
    worse["jet_mlp"].synthesis["utilization"]["luts"] *= 2
    assert "(+100%)" in worse.compare(report)


def test_broken_case_does_not_stop_the_suite(monkeypatch):
    from digitalify import benchmark

    def boom():
        raise RuntimeError("cannot build")
    monkeypatch.setitem(benchmark.SUITE, "jet_mlp",
                        benchmark.BenchmarkCase("jet_mlp", "MLP", "broken", boom))
    report = run_benchmark(["jet_mlp", "lowbit_mlp"], verify=False, simulate=False, progress=False)
    assert "cannot build" in report["jet_mlp"].error
    assert report["lowbit_mlp"].plan and report["lowbit_mlp"].error is None


def test_unknown_case():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        run_benchmark(["resnet152"])


def test_small_cases_simulate(ghdl):
    report = run_benchmark(["jet_mlp", "anomaly_ae"], ghdl_path=ghdl, progress=False)
    assert all(r.verify_passed and r.simulate_passed for r in report.results)
