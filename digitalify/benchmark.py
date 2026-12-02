"""
Benchmark: a fixed set of different networks, planned, checked and synthesised.

Every optimisation of the generator should be judged on the whole suite, not
on one network.  For each case :func:`run_benchmark`:

1. builds the QONNX model and plans it for the device and the case's target
   throughput (:func:`digitalify.plan`);
2. checks the integer model against QONNX (``verify``) and, optionally, the
   VHDL against the integer model in GHDL (``simulate``);
3. optionally synthesises the VHDL with Vivado (through ``vivado_api``,
   see :mod:`digitalify.synthesis`) and records LUT / FF / DSP / BRAM and
   the reachable clock.

The :class:`BenchmarkReport` shows as a table in a notebook, saves to JSON
and compares with an earlier run (``report.compare(previous)``).

The suite covers MLPs, CNNs, 1-D convolutions, depthwise-separable blocks,
autoencoders (dense and convolutional), residual and inception-like
networks, temporal convolutional networks, a U-Net, an LSTM, a transformer
encoder, lookup-table and threshold activations, and low and mixed precision.
"""

from __future__ import annotations

import html
import json
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from digitalify._version import get_version
from digitalify.device import get_device

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@dataclass(frozen=True)
class BenchmarkCase:
    """One network of the suite.

    ``fps``: target inferences per second for the plan (``None``: maximum
    throughput, every linear stage fully parallel)."""

    name: str
    family: str
    description: str
    build: Callable
    fps: float | None = None
    tolerance_lsb: float = 0.0


def _mlp(**kw):
    def build():
        from digitalify.testing import make_mlp
        return make_mlp(**kw)
    return build


def _cnn(shape, layers, **kw):
    def build():
        from digitalify.testing import make_cnn
        return make_cnn(shape, layers, **kw)
    return build


def _tcn_block(c, d, *, chomp=False, shortcut=None):
    """Residual TCN block: two causal convs of kernel 3 and dilation *d*.
    ``chomp``: the first conv as PyTorch TCNs write it (padding on both
    sides, then a Slice drops the tail)."""
    if chomp:
        first = [dict(type="conv", out=c, kernel=3, dilation=d, pad=2 * d, relu=False, bits=None),
                 dict(type="slice", end=-2 * d), dict(type="act", fn="Relu", bits=4, signed=False)]
    else:
        first = [dict(type="conv", out=c, kernel=3, dilation=d, causal=True)]
    return dict(type="block", body=first + [dict(type="conv", out=c, kernel=3, dilation=d, causal=True,
                                                    relu=False, bits=5)], shortcut=shortcut or [])


def _encoder(d, heads, hidden):
    """Transformer encoder block (post-norm, as PyTorch's default): self-
    attention + residual, LayerNorm, MLP + residual, LayerNorm."""
    return [dict(type="block", body=[dict(type="attention", heads=heads)], relu=False, bits=None),
            dict(type="layernorm", bits=8),
            dict(type="block", body=[dict(type="linear", out=hidden, bits=8),
                                     dict(type="linear", out=d, relu=False, bits=None)], relu=False, bits=None),
            dict(type="layernorm", bits=8)]


def _mnist():
    import onnx
    return onnx.load(str(EXAMPLES / "mnist" / "mnist_cnn.onnx"))


SUITE: dict[str, BenchmarkCase] = {c.name: c for c in [
    BenchmarkCase(
        "jet_mlp", "MLP", "jet tagging (hls4ml): 16-64-32-32-5, 6-bit weights and activations",
        _mlp(layer_sizes=[16, 64, 32, 32, 5], weight_bits=6, act_bits=6, output_bits=8,
             name="jet_mlp", seed=11)),
    BenchmarkCase(
        "lowbit_mlp", "MLP", "64-64-32-10, 2-bit weights, 2-bit activations, non-power-of-two "
        "scales (threshold activations)",
        _mlp(layer_sizes=[64, 64, 32, 10], weight_bits=2, act_bits=2, output_bits=4,
             pow2_scales=False, per_channel=True, name="lowbit_mlp", seed=12)),
    BenchmarkCase(
        "anomaly_ae", "Autoencoder", "anomaly detection (MLPerf Tiny style): 128-64-32-8-32-64-128",
        _mlp(layer_sizes=[128, 64, 32, 8, 32, 64, 128], weight_bits=6, act_bits=6, output_bits=8,
             name="anomaly_ae", seed=13), fps=1e6),
    BenchmarkCase(
        "mnist_cnn", "CNN", "MNIST CNN trained with Brevitas (examples/mnist): 2 conv + 2 maxpool + linear",
        _mnist, fps=20_000),
    BenchmarkCase(
        "cifar_cnn", "CNN", "CIFAR-10 shaped: 3x32x32, conv16-pool-conv32-pool-conv32-gap-linear10",
        _cnn((3, 32, 32), [dict(type="conv", out=16, kernel=3, pad=1), dict(type="maxpool"),
                           dict(type="conv", out=32, kernel=3, pad=1), dict(type="maxpool"),
                           dict(type="conv", out=32, kernel=3, pad=1), dict(type="gap"),
                           dict(type="flatten"), dict(type="linear", out=10, relu=False, bits=8)],
             weight_bits=4, act_bits=4, name="cifar_cnn", seed=14), fps=10_000),
    BenchmarkCase(
        "mobilenet_tiny", "Depthwise CNN", "depthwise-separable blocks: 3x32x32, conv s2, "
        "dw/pw, dw s2/pw, gap, linear10",
        _cnn((3, 32, 32), [dict(type="conv", out=8, kernel=3, stride=2, pad=1),
                           dict(type="conv", out=8, kernel=3, pad=1, groups=8, bn=True),
                           dict(type="conv", out=16, kernel=1),
                           dict(type="conv", out=16, kernel=3, stride=2, pad=1, groups=16, bn=True),
                           dict(type="conv", out=32, kernel=1), dict(type="gap"), dict(type="flatten"),
                           dict(type="linear", out=10, relu=False, bits=8)],
             weight_bits=6, act_bits=6, name="mobilenet_tiny", seed=15), fps=50_000,
        tolerance_lsb=1),
    BenchmarkCase(
        "kws_1d", "1-D CNN", "keyword spotting: 10 MFCC x 49 frames, conv1d, depthwise, pointwise, "
        "gap, linear12",
        _cnn((10, 49), [dict(type="conv", out=32, kernel=3, pad=1),
                        dict(type="conv", out=32, kernel=3, pad=1, groups=32),
                        dict(type="conv", out=32, kernel=1), dict(type="maxpool"),
                        dict(type="conv", out=32, kernel=3, pad=1), dict(type="gap"), dict(type="flatten"),
                        dict(type="linear", out=12, relu=False, bits=8)],
             weight_bits=4, act_bits=4, name="kws_1d", seed=16), fps=100_000),
    BenchmarkCase(
        "lut_cnn", "CNN", "1x28x28, conv+BN+tanh (lookup table), avgpool, conv+BN+sigmoid, maxpool, linear10",
        _cnn((1, 28, 28), [dict(type="conv", out=8, kernel=3, bn=True, relu=False, bits=4),
                           dict(type="act", fn="Tanh", bits=4), dict(type="avgpool"),
                           dict(type="quant", bits=6),
                           dict(type="conv", out=16, kernel=3, bn=True, relu=False, bits=4),
                           dict(type="act", fn="Sigmoid", bits=4, signed=False), dict(type="maxpool"),
                           dict(type="flatten"), dict(type="linear", out=10, relu=False, bits=8)],
             weight_bits=4, act_bits=6, name="lut_cnn", seed=17), fps=50_000, tolerance_lsb=1),
    BenchmarkCase(
        "resnet_tiny", "ResNet", "residual CNN: 3x32x32, conv16, residual block, downsampling residual "
        "block (stride 2, 1x1 shortcut) to 32 channels, gap, linear10",
        _cnn((3, 32, 32), [
            dict(type="conv", out=16, kernel=3, pad=1),
            dict(type="block", body=[dict(type="conv", out=16, kernel=3, pad=1),
                                     dict(type="conv", out=16, kernel=3, pad=1, relu=False, bits=5)]),
            dict(type="block", body=[dict(type="conv", out=32, kernel=3, stride=2, pad=1),
                                     dict(type="conv", out=32, kernel=3, pad=1, relu=False, bits=5)],
                 shortcut=[dict(type="conv", out=32, kernel=1, stride=2, relu=False, bits=5)]),
            dict(type="gap"), dict(type="flatten"), dict(type="linear", out=10, relu=False, bits=8)],
             weight_bits=4, act_bits=4, name="resnet_tiny", seed=18), fps=10_000),
    BenchmarkCase(
        "res_mlp", "Residual MLP", "32-64, two residual blocks of 64-64, 10 outputs; one inference per clock",
        _cnn((32,), [
            dict(type="linear", out=64),
            dict(type="block", body=[dict(type="linear", out=64), dict(type="linear", out=64, relu=False, bits=6)]),
            dict(type="block", body=[dict(type="linear", out=64), dict(type="linear", out=64, relu=False, bits=6)]),
            dict(type="linear", out=10, relu=False, bits=8)],
             weight_bits=4, act_bits=4, name="res_mlp", seed=19)),
    BenchmarkCase(
        "inception_tiny", "Inception", "3x16x16, conv16, two modules concatenating a 3x3 and a 1x1 branch "
        "(differently quantised), maxpool between, gap, linear10",
        _cnn((3, 16, 16), [
            dict(type="conv", out=16, kernel=3, pad=1),
            dict(type="block", body=[dict(type="conv", out=8, kernel=3, pad=1)],
                 shortcut=[dict(type="conv", out=8, kernel=1)], merge="concat"),
            dict(type="maxpool"),
            dict(type="block", body=[dict(type="conv", out=16, kernel=3, pad=1)],
                 shortcut=[dict(type="conv", out=16, kernel=1)], merge="concat"),
            dict(type="gap"), dict(type="flatten"), dict(type="linear", out=10, relu=False, bits=8)],
             weight_bits=4, act_bits=4, name="inception_tiny", seed=20), fps=20_000),
    BenchmarkCase(
        "tcn_har", "TCN", "activity recognition: 6 IMU channels x 128 steps, four residual blocks of "
        "causal dilated convs (dilation 1, 2, 4, 8; the first chomped), last time step, linear6",
        _cnn((6, 128), [
            _tcn_block(16, 1, chomp=True, shortcut=[dict(type="conv", out=16, kernel=1, relu=False, bits=5)]),
            _tcn_block(16, 2), _tcn_block(16, 4), _tcn_block(16, 8),
            dict(type="slice", start=-1), dict(type="flatten"), dict(type="linear", out=6, relu=False, bits=8)],
             weight_bits=4, act_bits=4, name="tcn_har", seed=21), fps=100_000),
    BenchmarkCase(
        "conv_ae", "Autoencoder", "convolutional autoencoder: 1x28x28, conv8 s2, conv16 s2, linear16 "
        "bottleneck, linear back to 16x7x7, transposed convs (3x3 s2, then 2x2 s2) to 1x28x28",
        _cnn((1, 28, 28), [
            dict(type="conv", out=8, kernel=3, stride=2, pad=1), dict(type="conv", out=16, kernel=3, stride=2, pad=1),
            dict(type="flatten"), dict(type="linear", out=16), dict(type="linear", out=16 * 7 * 7),
            dict(type="unflatten", shape=(16, 7, 7)),
            dict(type="convt", out=8, kernel=3, stride=2, pad=1, output_padding=1),
            dict(type="convt", out=1, kernel=2, relu=False, bits=8)],
             weight_bits=4, act_bits=4, name="conv_ae", seed=22), fps=20_000),
    BenchmarkCase(
        "unet_tiny", "U-Net", "segmentation: 1x32x32, two levels (conv8 / conv16 / conv32 bottleneck), "
        "skip connections concatenated, upsampling by a 2x2 transposed conv and by nearest resize + "
        "conv, 2 classes per pixel",
        _cnn((1, 32, 32), [
            dict(type="conv", out=8, kernel=3, pad=1),
            dict(type="block", merge="concat", body=[
                dict(type="maxpool"), dict(type="conv", out=16, kernel=3, pad=1),
                dict(type="block", merge="concat", body=[
                    dict(type="maxpool"), dict(type="conv", out=32, kernel=3, pad=1),
                    dict(type="upsample"), dict(type="conv", out=16, kernel=1)]),
                dict(type="conv", out=16, kernel=3, pad=1), dict(type="convt", out=8, kernel=2)]),
            dict(type="conv", out=8, kernel=3, pad=1),
            dict(type="conv", out=2, kernel=1, relu=False, bits=8)],
             weight_bits=4, act_bits=4, name="unet_tiny", seed=23), fps=20_000),
    BenchmarkCase(
        "lstm_har", "RNN", "activity recognition: 6 IMU channels x 128 steps, a Brevitas-style quantised "
        "LSTM of 32 hidden units (8-bit, sigmoids at 1/255), last step, linear6",
        _cnn((128, 6), [dict(type="lstm", hidden=32), dict(type="last"),
                        dict(type="linear", out=6, relu=False, bits=8)],
             weight_bits=8, act_bits=8, name="lstm_har", seed=24), fps=20_000),
    BenchmarkCase(
        "tf_har", "Transformer", "activity recognition: 6 IMU channels x 32 steps, per-step embedding to 16, "
        "one encoder block (2-head self-attention, LayerNorm, MLP 32), mean over time, linear6",
        _cnn((32, 6), [dict(type="linear", out=16, relu=False, bits=8)] + _encoder(16, 2, 32)
             + [dict(type="mean_tokens"), dict(type="linear", out=6, relu=False, bits=8)],
             weight_bits=8, act_bits=8, name="tf_har", seed=25), fps=5_000),
]}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    name: str
    family: str
    stages: int = 0
    weights: int = 0
    target_fps: float | None = None
    plan: dict = field(default_factory=dict)          # the plan, as saved
    verify: str | None = None                          # summary
    verify_passed: bool | None = None
    simulate: str | None = None
    simulate_passed: bool | None = None
    synthesis: dict | None = None                      # utilization / timing / power / elapsed_sec
    error: str | None = None
    seconds: float = 0.0

    # ---- derived figures -------------------------------------------------------------

    @property
    def estimate(self) -> dict:
        return self.plan.get("estimate", {})

    @property
    def fmax_mhz(self) -> float | None:
        t = (self.synthesis or {}).get("timing") or {}
        return t.get("fmax_mhz")

    @property
    def achieved_fps(self) -> float | None:
        """Inferences per second at the clock synthesis reaches (capped at
        the planned clock: the design is constrained to it)."""
        clocks = self.estimate.get("clocks_per_inference")
        clock = self.plan.get("objective", {}).get("clock_mhz")
        if not clocks or self.fmax_mhz is None:
            return None
        return min(self.fmax_mhz, clock) * 1e6 / clocks

    def util(self, key: str):
        return ((self.synthesis or {}).get("utilization") or {}).get(key)

    def estimated(self, key: str):
        """The plan's estimate of a resource (``luts``, ``ffs``, ``dsps``, ``brams``)."""
        v = (self.estimate.get("resources") or {}).get(key)
        return round(v) if v is not None and key in ("luts", "ffs") else v


@dataclass
class BenchmarkReport:
    device: str
    clock_mhz: float
    started: str
    results: list = field(default_factory=list)
    digitalify_commit: str | None = None
    digitalify_version: str | None = None

    def __repr__(self) -> str:
        return self.summary()

    def __getitem__(self, name: str) -> CaseResult:
        return next(r for r in self.results if r.name == name)

    # ---- files ------------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {"device": self.device, "clock_mhz": self.clock_mhz, "started": self.started,
                "digitalify_commit": self.digitalify_commit,
                "digitalify_version": self.digitalify_version,
                "results": [asdict(r) for r in self.results]}

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> BenchmarkReport:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        results = [CaseResult(**r) for r in data.pop("results")]
        return cls(**data, results=results)

    # ---- tables ------------------------------------------------------------------------

    COLUMNS = ("case", "family", "weights", "plan", "mults", "verify", "GHDL", "LUT", "(est)", "FF",
               "(est)", "DSP", "(est)", "BRAM", "(est)", "Fmax MHz", "inf/s", "synth s")

    def rows(self) -> list[tuple]:
        out = []
        for r in self.results:
            e = r.estimate
            par = sum(1 for k in r.plan.get("nodes", {}).values()
                      if k.get("estimate", {}).get("parallel"))
            lin = sum(1 for k in r.plan.get("nodes", {}).values() if k.get("op") in ("linear", "lstm"))
            plan = (f"{par}/{lin} parallel" if lin else "-")
            mark = {True: "ok", False: "FAIL", None: "-"}
            fps = r.achieved_fps
            out.append((
                r.name, r.family, f"{r.weights:,}", plan, f"{e.get('multipliers', 0):,}",
                mark[r.verify_passed], mark[r.simulate_passed],
                _n(r.util("luts")), _n(r.estimated("luts")), _n(r.util("flip_flops")), _n(r.estimated("ffs")),
                _n(r.util("dsps")), _n(r.estimated("dsps")), _n(r.util("brams")), _n(r.estimated("brams")),
                f"{r.fmax_mhz:.0f}" if r.fmax_mhz else "-",
                f"{fps:,.0f}" if fps else (f"({e['fps']:,.0f})" if e.get("fps") else "-"),
                f"{(r.synthesis or {}).get('elapsed_sec') or 0:.0f}" if r.synthesis else "-",
            ))
        return out

    def summary(self) -> str:
        rows = [self.COLUMNS] + self.rows()
        widths = [max(len(str(row[i])) for row in rows) for i in range(len(self.COLUMNS))]
        lines = [f"Benchmark on {self.device}, clock {self.clock_mhz:g} MHz ({self.started})"]
        lines += ["  ".join(str(c).ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows]
        lines += [f"{r.name}: {r.error.splitlines()[0]}" for r in self.results if r.error]
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        head = "".join(f"<th>{c}</th>" for c in self.COLUMNS)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
                       for row in self.rows())
        errors = "".join(f"<p style='color:#c00'><b>{r.name}</b>: {html.escape(r.error.splitlines()[0])}</p>"
                         for r in self.results if r.error)
        return (f"<div><b>Benchmark on {html.escape(self.device)}</b>, clock {self.clock_mhz:g} MHz "
                f"({self.started})<table><tr>{head}</tr>{body}</table>"
                f"<p style='font-size:90%'>(est): the plan's estimate from the resource model.  "
                f"inf/s: at min(Fmax, clock); in brackets the plan's estimate when not synthesised."
                f"</p>{errors}</div>")

    def compare(self, other: BenchmarkReport) -> str:
        """Per-case change of LUT, FF, DSP and Fmax against *other* (an
        earlier run), as text."""
        lines = [f"{'case':<16}{'LUT':>16}{'FF':>16}{'DSP':>12}{'Fmax MHz':>16}"]
        for r in self.results:
            try:
                o = other[r.name]
            except StopIteration:
                continue

            def delta(a, b, fmt="{:,.0f}"):
                if a is None or b is None:
                    return "-"
                pct = f" ({(a - b) / b:+.0%})" if b else ""
                return fmt.format(a) + pct
            lines.append(f"{r.name:<16}{delta(r.util('luts'), o.util('luts')):>16}"
                         f"{delta(r.util('flip_flops'), o.util('flip_flops')):>16}"
                         f"{delta(r.util('dsps'), o.util('dsps')):>12}"
                         f"{delta(r.fmax_mhz, o.fmax_mhz):>16}")
        return "\n".join(lines)


def _n(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and not v.is_integer():
        return f"{v:g}"
    return f"{v:,.0f}" if isinstance(v, (int, float)) else str(v)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run_benchmark(cases=None, device="nexys_video", clock_mhz: float | None = None,
                  verify: bool = True, simulate: bool = True, synthesize: bool = False,
                  vivado=None, parallel: int = 2, ghdl_path: str | None = None,
                  save_to=None, progress: bool = True) -> BenchmarkReport:
    """
    Run the suite (or the named *cases*) on *device*.

    Parameters
    ----------
    cases : iterable of str, optional
        Case names from :data:`SUITE`; default: all.
    device : str | Device
        Target for the plans and for synthesis.
    clock_mhz : float, optional
        Clock of the plans and synthesis constraint (default: the device's
        nominal clock).
    verify, simulate : bool
        Check against QONNX and in GHDL (a few vectors each).
    synthesize : bool
        Synthesise with Vivado through *vivado* (a
        :class:`~digitalify.synthesis.VivadoService`; started locally with
        ``VivadoService.local()`` when None) — minutes to an hour per case.
    parallel : int
        Synthesis jobs running at the same time.
    save_to : path, optional
        Write the report as JSON (updated after every case).
    """
    from digitalify import convert, plan
    from digitalify import simulate as ghdl_simulate
    from digitalify import verify as qonnx_verify
    from digitalify.frontend.qonnx_importer import from_qonnx

    dev = get_device(device)
    clock = float(clock_mhz or dev.clock_mhz)
    names = list(cases) if cases is not None else list(SUITE)
    unknown = [n for n in names if n not in SUITE]
    if unknown:
        raise ValueError(f"Unknown benchmark cases {unknown}; known: {list(SUITE)}.")
    report = BenchmarkReport(dev.name, clock, datetime.now().strftime("%Y-%m-%d %H:%M"),
                             digitalify_commit=_git_commit(),
                             digitalify_version=get_version())
    say = _progress(progress)

    jobs = []
    for name in names:
        case = SUITE[name]
        res = CaseResult(name, case.family, target_fps=case.fps)
        report.results.append(res)
        t0 = time.time()
        try:
            model = case.build()
            p = plan(model, device=dev, fps=case.fps, clock_mhz=clock)
            ir = from_qonnx(model, thresholds=p.thresholds_map())
            res.stages = len(ir.nodes)
            res.weights = int(sum(n.attrs["weight"].size for n in ir.nodes if n.op_type in ("linear", "lstm")))
            res.plan = p.to_dict()
            say(f"{name}: planned, {p.estimate['multipliers']:,} multipliers, "
                f"{p.estimate['fps']:,.0f} inferences/s estimated")
            if verify:
                v = qonnx_verify(model, ir=ir, n_vectors=8, tolerance_lsb=case.tolerance_lsb)
                res.verify, res.verify_passed = v.summary(), v.passed
                say(f"{name}: {v.summary()}")
            if simulate:
                s = ghdl_simulate(ir, n_vectors=2, plan=p, ghdl_path=ghdl_path)
                res.simulate, res.simulate_passed = s.summary(), s.passed
                say(f"{name}: GHDL {s.summary()}")
            if synthesize:
                jobs.append((res, convert(ir, plan=p), f"{ir.name}_top"))
        except Exception as exc:                 # one broken case must not stop the suite
            res.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            say(f"{name}: ERROR {type(exc).__name__}: {exc}")
        res.seconds = round(time.time() - t0, 1)
        if save_to:
            report.save(save_to)

    if jobs:
        _synthesize_all(jobs, vivado, dev, clock, parallel, say, report, save_to)
    return report


def _synthesize_all(jobs, vivado, dev, clock, parallel, say, report, save_to):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from digitalify.synthesis import VivadoService

    own = vivado is None
    if own:
        say("starting vivado_api locally ...")
        vivado = VivadoService.local()
    try:
        board = vivado.board_for(dev)
        say(f"synthesising {len(jobs)} cases on board '{board}' ({parallel} at a time) ...")

        def one(job):
            res, files, top = job
            return res, vivado.synthesize(files, top, device=board, clock_period_ns=1000.0 / clock)

        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            futures = {pool.submit(one, job): job[0] for job in jobs}
            for fut in as_completed(futures):
                res = futures[fut]
                try:
                    _, syn = fut.result()
                    res.synthesis = syn
                    u, t = syn.get("utilization") or {}, syn.get("timing") or {}
                    say(f"{res.name}: {u.get('luts', 0):,} LUT, {u.get('flip_flops', 0):,} FF, "
                        f"{u.get('dsps', 0)} DSP, {u.get('brams', 0)} BRAM, "
                        f"Fmax {t.get('fmax_mhz') or 0:.0f} MHz ({syn.get('elapsed_sec') or 0:.0f} s)")
                except Exception as exc:
                    res.error = f"{type(exc).__name__}: {exc}"
                    say(f"{res.name}: synthesis ERROR {exc}")
                if save_to:
                    report.save(save_to)
    finally:
        if own:
            vivado.close()


def _progress(enabled: bool):
    if not enabled:
        return lambda msg: None

    def say(msg: str):
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)
    return say


def _git_commit() -> str | None:
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[1], timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None
