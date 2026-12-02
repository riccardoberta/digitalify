"""
Calibration data for the resource model (:mod:`digitalify.cost`).

:func:`collect` synthesises a set of networks, each under several plans
(fully parallel, folded to different throughputs, with and without
pipeline registers), and records the utilisation of every stage from
Vivado's hierarchical report.  The samples are saved with the plans, so the
features of the cost model can be changed and refitted without running
Vivado again (:func:`digitalify.cost.fit`).

>>> from digitalify.calibration import collect
>>> data = collect(device="xc7a200t", save_to="benchmarks/calibration/xc7a200t.json")
"""

from __future__ import annotations

import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from digitalify.device import get_device


@dataclass(frozen=True)
class CalibrationRun:
    """One network under one plan.  ``fps=None``: fully parallel;
    ``pipeline=False``: every pipeline register removed; ``memory``: where
    every folded stage keeps its weights (``"lut"`` or ``"bram"``)."""

    case: str
    fps: float | None = None
    pipeline: bool = True
    memory: str = "lut"

    @property
    def name(self) -> str:
        fps = "parallel" if self.fps is None else f"{self.fps:g}fps"
        return (f"{self.case}@{fps}" + ("" if self.pipeline else "-nopipe")
                + ("" if self.memory == "lut" else f"-{self.memory}"))


def _extra_cases() -> dict[str, Callable]:
    from digitalify.benchmark import _cnn, _encoder, _mlp
    return {
        "tf_wide": _cnn((16, 8), [dict(type="linear", out=32, relu=False, bits=8)] + _encoder(32, 4, 64)
                        + [dict(type="mean_tokens"), dict(type="linear", out=4, relu=False, bits=8)],
                        weight_bits=8, act_bits=8, name="tf_wide", seed=26),
        "lstm_stack": _cnn((49, 10), [dict(type="lstm", hidden=16), dict(type="lstm", hidden=16),
                                      dict(type="last"), dict(type="linear", out=12, relu=False, bits=8)],
                           weight_bits=8, act_bits=8, name="lstm_stack", seed=25),
        "mlp_w3": _mlp(layer_sizes=[32, 32, 16], weight_bits=3, act_bits=4, output_bits=8,
                       name="mlp_w3", seed=21),
        "mlp_w8": _mlp(layer_sizes=[32, 32, 16], weight_bits=8, act_bits=8, output_bits=8,
                       name="mlp_w8", seed=22),
    }


#: Networks x plans used to calibrate the default cost model.
DEFAULT_RUNS: list[CalibrationRun] = [
    CalibrationRun("jet_mlp"), CalibrationRun("jet_mlp", 20e6), CalibrationRun("jet_mlp", 2e6),
    CalibrationRun("jet_mlp", pipeline=False),
    CalibrationRun("lowbit_mlp"), CalibrationRun("lowbit_mlp", 20e6), CalibrationRun("lowbit_mlp", 2e6),
    CalibrationRun("anomaly_ae", 4e6), CalibrationRun("anomaly_ae", 1e6), CalibrationRun("anomaly_ae", 0.25e6),
    CalibrationRun("mnist_cnn", 80e3), CalibrationRun("mnist_cnn", 20e3), CalibrationRun("mnist_cnn", 5e3),
    CalibrationRun("mnist_cnn", 20e3, pipeline=False),
    CalibrationRun("cifar_cnn", 40e3), CalibrationRun("cifar_cnn", 10e3), CalibrationRun("cifar_cnn", 2.5e3),
    CalibrationRun("mobilenet_tiny", 200e3), CalibrationRun("mobilenet_tiny", 50e3),
    CalibrationRun("mobilenet_tiny", 12.5e3),
    CalibrationRun("kws_1d", 400e3), CalibrationRun("kws_1d", 100e3), CalibrationRun("kws_1d", 25e3),
    CalibrationRun("lut_cnn", 200e3), CalibrationRun("lut_cnn", 50e3), CalibrationRun("lut_cnn", 12.5e3),
    CalibrationRun("mlp_w3"), CalibrationRun("mlp_w3", 5e6),
    CalibrationRun("mlp_w8"), CalibrationRun("mlp_w8", 5e6),
    CalibrationRun("lowbit_mlp", pipeline=False), CalibrationRun("mlp_w8", pipeline=False),
    CalibrationRun("mlp_w3", pipeline=False), CalibrationRun("cifar_cnn", 10e3, pipeline=False),
    # branching networks: add / concat joins, branch and smoothing FIFOs
    CalibrationRun("resnet_tiny", 20e3), CalibrationRun("resnet_tiny", 5e3),
    CalibrationRun("res_mlp"), CalibrationRun("res_mlp", 5e6),
    CalibrationRun("inception_tiny", 80e3), CalibrationRun("inception_tiny", 20e3),
    # weight ROMs in block RAM
    *[CalibrationRun(case, fps, memory="bram") for case, fps in (
        ("jet_mlp", 2e6), ("anomaly_ae", 1e6), ("anomaly_ae", 0.25e6), ("mnist_cnn", 20e3),
        ("cifar_cnn", 10e3), ("cifar_cnn", 2.5e3), ("mobilenet_tiny", 50e3), ("kws_1d", 100e3),
        ("lut_cnn", 50e3), ("mlp_w8", 5e6), ("resnet_tiny", 5e3), ("res_mlp", 5e6))],
    # temporal convolutional network: dilated windows, crops, border FIFOs
    CalibrationRun("tcn_har", 5e5), CalibrationRun("tcn_har", 1e5), CalibrationRun("tcn_har", 2e4),
    # autoencoder and U-Net: upsampling, unflatten, long skip connections
    CalibrationRun("conv_ae", 3e5), CalibrationRun("conv_ae", 1e5), CalibrationRun("conv_ae", 2e4),
    CalibrationRun("unet_tiny", 3e5), CalibrationRun("unet_tiny", 1e5), CalibrationRun("unet_tiny", 2e4),
    # recurrent network: the lstm stage (gate unit folded or not, cell update)
    CalibrationRun("lstm_har", 1e5), CalibrationRun("lstm_har", 2e4), CalibrationRun("lstm_har", 5e3),
    CalibrationRun("lstm_stack", 5e4), CalibrationRun("lstm_stack", 1e4),
    # transformer encoders: attention, layernorm, linears on every time step
    CalibrationRun("tf_har", 1e4), CalibrationRun("tf_har", 2e3),
    CalibrationRun("tf_wide", 1e4), CalibrationRun("tf_wide", 2e3),
]

#: The runs with weight ROMs in block RAM.
BRAM_RUNS = [r for r in DEFAULT_RUNS if r.memory == "bram"]

#: The runs of the temporal convolutional network.
TCN_RUNS = [r for r in DEFAULT_RUNS if r.case == "tcn_har"]

#: The runs of the convolutional autoencoder and the U-Net.
UPSAMPLING_RUNS = [r for r in DEFAULT_RUNS if r.case in ("conv_ae", "unet_tiny")]

#: The runs of the recurrent network.
RNN_RUNS = [r for r in DEFAULT_RUNS if r.case in ("lstm_har", "lstm_stack")]


#: The runs of the transformer encoders.
TRANSFORMER_RUNS = [r for r in DEFAULT_RUNS if r.case in ("tf_har", "tf_wide")]


def build_case(case: str):
    """The QONNX model of a benchmark or calibration case."""
    from digitalify.benchmark import SUITE
    if case in SUITE:
        return SUITE[case].build()
    extra = _extra_cases()
    if case in extra:
        return extra[case]()
    raise ValueError(f"Unknown case '{case}'.")


def plan_for(run: CalibrationRun, device):
    import digitalify
    model = build_case(run.case)
    linear = {n for n, k in digitalify.plan(model, device=device, fps=run.fps).nodes.items()
              if k["op"] == "linear"}
    fixed = {n: {"memory": run.memory} for n in linear}
    plan = digitalify.plan(model, device=device, fps=run.fps, fixed=fixed)
    if not run.pipeline:
        for n in plan.nodes:
            fixed.setdefault(n, {})["pipeline"] = []
        plan = digitalify.plan(model, device=device, fps=run.fps, fixed=fixed)
    return model, plan


def collect(runs=None, device="xc7a200t", vivado=None, parallel: int = 3, save_to=None,
            progress: bool = True) -> dict:
    """Synthesise every run and return ``{"device", "clock_mhz", "samples": [...]}``.

    Each sample: ``{"run", "case", "fps", "pipeline", "plan" (dict),
    "top": {utilisation of the whole network}, "stages": {stage_name:
    {"luts", "flip_flops", "dsps", "brams", "lut_ram", "srls"}}, "fmax_mhz"}``.
    ``vivado``: a :class:`~digitalify.synthesis.VivadoService` (default: one
    started locally).  Runs that fail are recorded with their error."""
    import digitalify
    from digitalify.synthesis import VivadoService

    dev = get_device(device)
    runs = list(runs or DEFAULT_RUNS)
    say = (lambda m: print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)) if progress else (lambda m: None)

    jobs = []
    for run in runs:
        try:
            model, plan = plan_for(run, dev)
            files = digitalify.convert(model, plan=plan)
            top = next(f[:-4] for f in files if f.endswith("_top.vhd"))
            jobs.append((run, plan, files, top))
        except Exception as exc:
            say(f"{run.name}: cannot build: {exc}")

    own = vivado is None
    vivado = vivado or VivadoService.local()
    samples = []
    try:
        def one(job):
            run, plan, files, top = job
            t0 = time.time()
            try:
                res = vivado.synthesize(files, top, dev, 1000.0 / plan.objective["clock_mhz"])
                return job, res, None, time.time() - t0
            except Exception as exc:
                return job, None, f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}", time.time() - t0

        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            futures = [pool.submit(one, j) for j in jobs]
            for fut in as_completed(futures):
                (run, plan, files, top), res, err, secs = fut.result()
                sample = {"run": run.name, "case": run.case, "fps": run.fps, "pipeline": run.pipeline,
                          "plan": plan.to_dict(), "seconds": round(secs, 1)}
                if err:
                    sample["error"] = err
                    say(f"{run.name}: FAILED {err.splitlines()[0]}")
                else:
                    sample["top"] = res["utilization"]
                    sample["fmax_mhz"] = (res.get("timing") or {}).get("fmax_mhz")
                    sample["stages"] = _stages_of(res.get("hierarchy") or [], top, plan)
                    u = res["utilization"]
                    say(f"{run.name}: {u['luts']:,} LUT, {u['flip_flops']:,} FF, {u['dsps']} DSP, "
                        f"{u['brams']} BRAM ({secs:.0f} s)")
                samples.append(sample)
                if save_to:
                    _save(save_to, dev, samples)
    finally:
        if own:
            vivado.close()
    samples.sort(key=lambda s: [r.name for r in runs].index(s["run"]))
    data = _data(dev, samples)
    if save_to:
        _save(save_to, dev, samples)
    return data


def _stages_of(hierarchy: list[dict], top: str, plan) -> dict:
    """Per-stage rows of the hierarchical report, keyed by stage name."""
    prefix = top[: -len("_top")] + "_"
    out = {}
    for row in hierarchy:
        if row.get("depth") != 1:
            continue
        module = row.get("module") or row["instance"].removesuffix("_inst")
        name = module[len(prefix):] if module.startswith(prefix) else module
        out[name] = {k: row.get(k) for k in ("luts", "flip_flops", "dsps", "brams", "lut_ram", "srls")}
    return out


def _data(dev, samples) -> dict:
    return {"device": dev.name, "family": dev.family, "created": f"{datetime.now():%Y-%m-%d %H:%M}",
            "samples": samples}


def _save(path, dev, samples) -> None:
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_data(dev, samples), fh, indent=1)


def load(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
