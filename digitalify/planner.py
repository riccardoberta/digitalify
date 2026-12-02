"""
Build plans: the hardware knobs of every stage, chosen from an objective.

A :class:`Plan` says, for each stage of a network, how it is built:

``linear`` stages
    ``fold``       — ``[PE, SIMD]``: multipliers per clock; ``[out, in]`` is
                     fully parallel (see ``docs/dataflow_design.md``).
    ``pipeline``   — extra registers inside the stage (``"products"``,
                     ``"tree"`` / ``"tree:K"``, ``"acc"``, ``"mult"`` /
                     ``"mult:K"``, ``"round"``; see
                     ``digitalify.operators.base.PIPELINE_STAGES``).
    ``thresholds`` — requantisation as threshold comparisons (True) or as a
                     fixed-point multiplier (False).
``pool`` stages
    ``pipeline``   — ``["pool"]`` registers halfway through the window tree.
``fifo`` stages
    ``depth``      — beats the FIFO holds; 0 removes it.  In front of every
                     input of an ``add`` / ``concat``: what the branch holds
                     while the others catch up (the data they wait for in
                     line buffers, plus their extra latency, so the join does
                     not slow the network down); below the stage's ``lag``
                     the network can deadlock (a note says so).  In front of
                     a linear stage on an image: the windows that arrive in
                     bursts (padding border, strides) while the folded stage
                     is busy, so it never idles; 0 when it is parallel.

:func:`make_plan` fills the knobs from a device profile and an objective; the
user may edit any of them (in Python or in the saved JSON / YAML file) and
build with the result.  Re-planning with ``keep=<edited plan>`` keeps every
knob the user changed and re-balances the others around it.

Throughput is the steady-state clocks per inference of the slowest stage
(from the folding; the FIFOs keep the simulated rate within about 2 % of it)
and latency the clocks along the slowest path, without stalls; LUT / FF / DSP / BRAM come
from the resource model calibrated on Vivado syntheses (:mod:`digitalify.cost`).

The objective is a target throughput (``fps``), a resource budget
(``budget``), or both: without ``fps`` the planner looks for the highest
throughput that fits the budget (the whole device by default); with both,
the target is lowered when it does not fit.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from digitalify._version import get_version
from digitalify.device import DEVICES, Device, get_device
from digitalify.ir.graph import IRGraph
from digitalify.operators.base import normalize_pipeline

PLAN_VERSION = 1

#: Knobs per stage type, and the pipeline stages each type accepts.
KNOBS = {"linear": ("fold", "pipeline", "thresholds", "memory"), "lstm": ("fold",), "pool": ("pipeline",),
         "fifo": ("depth",), "attention": (), "layernorm": ()}      # the last two: shown, no knobs
#: Stages with a weight matrix folded as (PE, SIMD).
FOLDABLE = ("linear", "lstm")
#: Stages with a fixed schedule of their own (no knob): their rate bounds the network's.
SCHEDULED = ("attention", "layernorm")
MEMORIES = ("lut", "bram")
STAGES_OF = {"linear": ("products", "tree", "acc", "mult", "round"), "lstm": (), "pool": ("pool",), "fifo": (),
             "attention": (), "layernorm": ()}

#: Beats added to every suggested FIFO depth that is not 0 (cycle-level
#: effects the beat models leave out).
FIFO_MARGIN = 2

#: A weight ROM goes to block RAM only if it saves at least this many LUTs
#: per 36 Kb tile.
MIN_LUTS_PER_BRAM = 64


@dataclass
class Plan:
    """
    Attributes
    ----------
    model : str
        Name of the network (IR graph) the plan was made for.
    device : Device
    objective : dict
        ``{"fps": target inferences per second or None, "clock_mhz": clock,
        "budget": {resource: maximum} or None}``.
    nodes : dict[str, dict]
        ``{stage_name: {"op": ..., <knobs>..., "estimate": {...}}}`` for every
        stage with knobs (``linear``, ``pool``, ``fifo``).
    estimate : dict
        Whole-network figures: ``clocks_per_inference``, ``fps``,
        ``bottleneck``, ``latency_clocks``, ``multipliers``, ``resources``
        (estimated ``luts``, ``ffs``, ``dsps``, ``brams``) and
        ``utilization`` (the same in % of the device).
    notes : list[str]
        Warnings from planning or checking (unreachable target, ...).
    """

    model: str
    device: Device
    objective: dict
    nodes: dict = field(default_factory=dict)
    estimate: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    # ---- knob access ------------------------------------------------------

    def fold_of(self, name: str) -> tuple[int, int] | None:
        fold = self.nodes.get(name, {}).get("fold")
        return tuple(int(v) for v in fold) if fold is not None else None

    def memory_of(self, name: str) -> str | None:
        return self.nodes.get(name, {}).get("memory")

    def pipeline_of(self, name: str):
        return normalize_pipeline(list(self.nodes.get(name, {}).get("pipeline", [])))

    def thresholds_map(self) -> dict:
        """``{linear_stage: bool}`` for :func:`digitalify.from_qonnx`."""
        return {n: bool(k["thresholds"]) for n, k in self.nodes.items() if "thresholds" in k}

    def knobs(self, name: str) -> dict:
        """The knobs of one stage (without its estimate)."""
        return {k: v for k, v in self.nodes[name].items() if k in KNOBS.get(self.nodes[name]["op"], ())}

    # ---- checking ----------------------------------------------------------

    def check(self, ir: IRGraph) -> Plan:
        """Validate the plan against *ir* and refresh the estimates.

        Raises ``ValueError`` when the plan does not belong to this network
        (stage names or types differ), a knob is malformed, or a fold does not
        divide the layer.  Returns ``self``."""
        planned = {n.name: n for n in ir.nodes if n.op_type in KNOBS}
        missing = [n for n in planned if n not in self.nodes]
        if missing and all(planned[n].op_type == "fifo" or not KNOBS[planned[n].op_type] for n in missing):
            # a plan saved before the network had these FIFOs (suggested depths) or
            # before stages without knobs were listed
            suggested = suggest_fifo_depths(ir, _handler_of(self))
            for n in planned:
                if n in missing:
                    self.nodes[n] = ({"op": "fifo", "depth": int(suggested.get(n, 0))} if planned[n].op_type == "fifo"
                                     else {"op": planned[n].op_type})      # a stage without knobs
            self.nodes = {n: self.nodes[n] for n in planned if n in self.nodes} | \
                         {n: k for n, k in self.nodes.items() if n not in planned}
        stale = sorted(set(self.nodes) ^ set(planned))
        if stale:
            raise ValueError(f"The plan does not match network '{ir.name}': stages {stale} are only in "
                             f"one of the two (plan made for '{self.model}'?).  Re-plan the model.")
        for name, node in planned.items():
            knobs = self.nodes[name]
            if knobs.get("op") != node.op_type:
                raise ValueError(f"Plan stage '{name}' is a {knobs.get('op')!r}, the network has a "
                                 f"{node.op_type!r}.")
            _validate_knobs(name, node, knobs)
            if node.op_type == "linear":
                has = node.attrs.get("thresholds") is not None
                if bool(knobs["thresholds"]) != has:
                    raise ValueError(
                        f"Stage '{name}': the plan asks for thresholds={knobs['thresholds']} but the "
                        f"imported network has {'thresholds' if has else 'a multiplier'} there"
                        + (" (thresholds need a requantised output of at most 8 bits)."
                           if knobs["thresholds"] else "; import it with this plan's thresholds."))
        self.notes = [n for n in self.notes if not n.startswith(("target", "estimated", "fifo"))]
        _estimate(ir, self)
        return self

    # ---- reporting -----------------------------------------------------------

    def summary(self) -> str:
        fps, clock = self.objective.get("fps"), self.objective["clock_mhz"]
        target = f"target {fps:,.0f} inferences/s" if fps else "target: maximum throughput"
        if self.objective.get("budget"):
            target += ", budget " + budget_text(self.objective["budget"])
        lines = [f"Plan for '{self.model}' on {self.device}", f"{target}, clock {clock:g} MHz", ""]
        rows = [("stage", "fold (PE, SIMD)", "mults", "clocks/inf", "latency", "LUT", "FF", "DSP", "BRAM",
                 "pipeline")]
        for name, k in self.nodes.items():
            est = k.get("estimate", {})
            if k["op"] in FOLDABLE:
                pe, simd = k["fold"]
                fold = "parallel" if est.get("parallel") else f"{pe} x {simd}"
                fold += ", BRAM" if not est.get("parallel") and k.get("memory") == "bram" else ""
                fold += ", thresholds" if k.get("thresholds") else ""
            elif k["op"] == "fifo":
                fold = f"depth {k['depth']}"
            else:
                fold = "-"
            rows.append((name, fold, f"{est.get('multipliers', '-')}",
                         f"{est.get('clocks_per_inference', 0):,}", f"{est.get('latency', '')}",
                         *(_res(est.get(r)) for r in ("luts", "ffs", "dsps", "brams")),
                         ", ".join(k.get("pipeline", [])) or "-"))
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
        e = self.estimate
        if e:
            lines += ["", f"Estimate: {e['clocks_per_inference']:,} clocks per inference "
                          f"(bottleneck {e['bottleneck']}) -> {e['fps']:,.0f} inferences/s at {clock:g} MHz; "
                          f"latency {e['latency_clocks']:,} clocks; {e['multipliers']:,} multipliers "
                          f"in linear stages"]
            if e.get("resources"):
                lines.append("Resources (estimated, whole network): " + resources_text(e, self.device))
        lines += [f"Note: {n}" for n in self.notes]
        return "\n".join(lines)

    def __repr__(self) -> str:
        e = self.estimate
        est = f", {e['fps']:,.0f} inferences/s estimated" if e else ""
        return f"<Plan '{self.model}' on {self.device.name}: {len(self.nodes)} stages with knobs{est}>"

    def _repr_html_(self) -> str:
        from digitalify.notebook import plan_html
        return plan_html(self)

    # ---- files ----------------------------------------------------------------

    def to_dict(self) -> dict:
        known = DEVICES.get(self.device.name)
        return {
            "digitalify_plan": PLAN_VERSION,
            "digitalify_version": get_version(),
            "model": self.model,
            "device": self.device.name if known == self.device else self.device.to_dict(),
            "objective": dict(self.objective),
            "nodes": {n: dict(k) for n, k in self.nodes.items()},
            "estimate": dict(self.estimate),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Plan:
        if data.get("digitalify_plan") != PLAN_VERSION:
            raise ValueError(f"Not a digitalify plan (version {PLAN_VERSION}): "
                             f"'digitalify_plan' is {data.get('digitalify_plan')!r}.")
        objective = dict(data.get("objective") or {})
        device = get_device(data.get("device"))
        objective.setdefault("fps", None)
        objective.setdefault("clock_mhz", device.clock_mhz)
        objective.setdefault("budget", None)
        nodes = {}
        for name, knobs in (data.get("nodes") or {}).items():
            op = knobs.get("op")
            if op not in KNOBS:
                raise ValueError(f"Plan stage '{name}': unknown op {op!r} (stages with knobs: {sorted(KNOBS)}).")
            extra = set(knobs) - set(KNOBS[op]) - {"op", "estimate"}
            if extra:
                raise ValueError(f"Plan stage '{name}' ({op}): unknown knob(s) {sorted(extra)}; "
                                 f"valid: {list(KNOBS[op])}.")
            nodes[name] = dict(knobs)
        return cls(str(data.get("model", "")), device, objective, nodes,
                   dict(data.get("estimate") or {}), list(data.get("notes") or []))

    def save(self, path) -> None:
        """Write the plan as JSON, or YAML for a ``.yaml`` / ``.yml`` path."""
        data = self.to_dict()
        with open(path, "w", encoding="utf-8") as fh:
            if _is_yaml(path):
                fh.write(_yaml().safe_dump(data, sort_keys=False, default_flow_style=None))
            else:
                fh.write(_compact_json(data) + "\n")

    @classmethod
    def load(cls, path) -> Plan:
        with open(path, encoding="utf-8") as fh:
            data = _yaml().safe_load(fh) if _is_yaml(path) else json.load(fh)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def make_plan(model, device=None, fps: float | None = None, clock_mhz: float | None = None,
              keep=None, fixed: dict | None = None, name: str | None = None, budget=None) -> Plan:
    """
    Choose the knobs of every stage of *model* for *device*.

    Parameters
    ----------
    model : path | onnx.ModelProto | ModelWrapper
        The QONNX network (an ``IRGraph`` is accepted when no ``thresholds``
        knob is fixed, since that choice is made at import).
    device : str | Device, optional
        Part, board or family (see :func:`digitalify.get_device`); default
        ``xc7a200t``.
    fps : float, optional
        Target inferences per second.  Each linear stage is folded to the
        fewest multipliers that keep up with it, balanced to the slowest
        stage when the target cannot be met.  ``None``: the highest
        throughput that fits the budget (every linear stage fully parallel
        when the whole network fits).
    budget : float | dict, optional
        Resources the network may use: a fraction of the device for every
        resource (``0.5``), or ``{"luts": ..., "ffs": ..., "dsps": ...,
        "brams": ...}`` with counts or fractions (values up to 1 are
        fractions of the device).  Default: the whole device when ``fps`` is
        not given, no limit with ``fps`` (a note says if the estimate does
        not fit the device).  The throughput is lowered until the estimated
        resources fit.
    clock_mhz : float, optional
        Clock the throughput is computed at; default: the device's nominal
        clock (200 MHz on 7-series, 300 on UltraScale(+), 350 on Versal).
    keep : Plan | path, optional
        A plan the user edited: every knob that differs from what the planner
        suggests for that plan's own device and objective is kept fixed.
    fixed : dict, optional
        ``{stage_name: {knob: value}}`` knobs to keep as given.

    Pipeline registers are chosen per stage: every register the stage can
    use, with as many product registers as the device's DSP width needs.
    Threshold requantisation follows the ``"auto"`` rule of
    :func:`digitalify.from_qonnx`.
    """
    from digitalify.frontend.qonnx_importer import from_qonnx

    dev = get_device(device)
    clock = float(clock_mhz) if clock_mhz else dev.clock_mhz
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}.")
    if clock <= 0:
        raise ValueError(f"clock_mhz must be positive, got {clock_mhz}.")

    caps = normalize_budget(budget, dev)
    fixed = {n: dict(k) for n, k in (fixed or {}).items()}
    if keep is not None:
        for n, k in edits(model, keep, name=name).items():
            fixed.setdefault(n, {}).update(k)

    thr = {n: k["thresholds"] for n, k in fixed.items() if "thresholds" in k}
    if isinstance(model, IRGraph):
        if thr:
            raise ValueError("Fixing 'thresholds' needs the QONNX model, not an imported IRGraph.")
        ir = model
    else:
        ir = from_qonnx(model, name=name, thresholds=thr or "auto")

    plan = Plan(ir.name, dev, {"fps": float(fps) if fps else None, "clock_mhz": clock, "budget": caps})
    for node in ir.nodes:
        if node.op_type not in KNOBS:
            continue
        knobs = {"op": node.op_type}
        if node.op_type == "linear":
            out_f, in_f = (int(d) for d in node.attrs["weight"].shape)
            knobs["fold"] = [out_f, in_f]
            knobs["pipeline"] = _linear_pipeline(node, dev)
            knobs["thresholds"] = node.attrs.get("thresholds") is not None
            knobs["memory"] = "lut"                             # chosen after folding
        elif node.op_type == "lstm":
            knobs["fold"] = [int(d) for d in node.attrs["weight"].shape]
        elif node.op_type == "fifo":
            knobs["depth"] = int(node.attrs.get("lag", 0))      # sized after folding
        elif node.op_type == "pool":
            knobs["pipeline"] = ["pool"] if node.attrs["window"] >= 3 else []
        for k, v in fixed.get(node.name, {}).items():
            if k not in KNOBS[node.op_type]:
                raise ValueError(f"Stage '{node.name}' ({node.op_type}) has no knob '{k}'; "
                                 f"valid: {list(KNOBS[node.op_type])}.")
            knobs[k] = list(v) if isinstance(v, (tuple, list)) else v
        _validate_knobs(node.name, node, knobs)
        plan.nodes[node.name] = knobs
    unknown = sorted(set(fixed) - set(plan.nodes))
    if unknown:
        raise ValueError(f"Fixed knobs for {unknown}, which are not stages with knobs of '{ir.name}' "
                         f"({list(plan.nodes)}).")

    fixed_fold = {n for n, k in fixed.items() if "fold" in k}
    fixed_depth = {n for n, k in fixed.items() if "depth" in k}
    fixed_memory = {n for n, k in fixed.items() if "memory" in k}
    _fold_for_throughput(ir, plan, fixed_fold)
    limit = caps if caps else (None if fps else device_caps(dev))
    if limit:
        _fold_for_resources(ir, plan, fixed_fold, limit, fixed_depth, fixed_memory)
    _size_fifos(ir, plan, fixed_depth)
    _assign_memory(ir, plan, fixed_memory, limit or {})
    _size_fifos(ir, plan, fixed_depth)          # block RAM adds latency to its stage
    _check_flow(ir, plan, fixed_depth)
    _estimate(ir, plan)
    return plan


def edits(model, plan, name: str | None = None) -> dict:
    """Knobs of *plan* (a :class:`Plan` or a path) that differ from what the
    planner suggests for the plan's own device and objective: the user's
    changes, ``{stage_name: {knob: value}}``."""
    plan = plan if isinstance(plan, Plan) else Plan.load(plan)
    obj = plan.objective
    base = make_plan(model, plan.device, obj.get("fps"), obj.get("clock_mhz"), name=name,
                     budget=obj.get("budget"))
    thr = {n: {"thresholds": k["thresholds"]} for n, k in plan.nodes.items()
           if n in base.nodes and "thresholds" in k and k["thresholds"] != base.nodes[n].get("thresholds")}
    if thr:     # the thresholds choice changes the stage, so compare the rest against that
        base = make_plan(model, plan.device, obj.get("fps"), obj.get("clock_mhz"), fixed=thr, name=name,
                         budget=obj.get("budget"))
    out = {n: dict(k) for n, k in thr.items()}
    for n, knobs in plan.nodes.items():
        if n not in base.nodes:
            continue
        for k in KNOBS.get(knobs.get("op"), ()):
            if k in knobs and k != "thresholds" and _norm(knobs[k]) != _norm(base.nodes[n].get(k)):
                out.setdefault(n, {})[k] = knobs[k]
    return out


def _norm(v):
    return list(v) if isinstance(v, (tuple, list)) else v


def _linear_pipeline(node, dev: Device) -> list[str]:
    from digitalify.operators.linear import LinearOperator
    rq = node.attrs.get("requant") is not None
    thr = node.attrs.get("thresholds") is not None
    stages = ["products", "tree", "acc"]
    if rq:
        depth = LinearOperator.auto_mult_depth(node, dev)
        stages += ["mult" if depth == 1 else f"mult:{depth}", "round"]
    elif thr:
        stages.append("mult")
    return stages


def _validate_knobs(name: str, node, knobs: dict) -> None:
    op = node.op_type
    if op == "fifo":
        d = knobs.get("depth")
        if not isinstance(d, int) or isinstance(d, bool) or d < 0:
            raise ValueError(f"Stage '{name}': depth must be a non-negative integer, got {d!r}.")
    try:
        p = normalize_pipeline(list(knobs.get("pipeline", [])))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Stage '{name}': bad pipeline {knobs.get('pipeline')!r}: {exc}") from None
    wrong = sorted(set(p.stages) - set(STAGES_OF[op]))
    if wrong:
        raise ValueError(f"Stage '{name}' ({op}) cannot use pipeline stage(s) {wrong}; "
                         f"valid: {list(STAGES_OF[op])}.")
    if op in FOLDABLE:
        if knobs.get("memory", "lut") not in MEMORIES:
            raise ValueError(f"Stage '{name}': memory must be one of {list(MEMORIES)}, "
                             f"got {knobs.get('memory')!r}.")
        fold = knobs.get("fold")
        if not (isinstance(fold, (list, tuple)) and len(fold) == 2 and all(isinstance(v, int) for v in fold)):
            raise ValueError(f"Stage '{name}': fold must be [PE, SIMD], got {fold!r}.")
        out_f, in_f = node.attrs["weight"].shape
        pe, simd = fold
        if pe < 1 or out_f % pe or simd < 1 or in_f % simd:
            raise ValueError(f"Stage '{name}': fold (PE={pe}, SIMD={simd}) must divide "
                             f"(out_features={out_f}, in_features={in_f}).")
        if op == "linear" and knobs.get("thresholds") not in (True, False):
            raise ValueError(f"Stage '{name}': thresholds must be true or false, "
                             f"got {knobs.get('thresholds')!r}.")


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _stage_clocks(node, fold=None) -> int:
    """Steady-state clocks per inference of one stage: one beat per clock,
    ``(out/PE)·(in/SIMD)`` clocks per beat for a folded linear stage, one
    time step per loop through the gate unit for an LSTM."""
    beats = max(node.in_pixels, node.out_pixels)
    if node.op_type == "attention":
        from digitalify.operators.transformer import AttentionOperator
        return int(AttentionOperator().inference_clocks(node))
    if node.op_type == "layernorm":
        from digitalify.operators.transformer import LayerNormOperator
        return int(beats * LayerNormOperator().beat_clocks(node))
    if node.op_type == "lstm":
        from digitalify.operators.recurrent import LSTMOperator
        return int(beats * LSTMOperator(None, tuple(fold) if fold is not None else None).step_clocks(node))
    if node.op_type == "linear" and fold is not None:
        out_f, in_f = node.attrs["weight"].shape
        beats *= (out_f // fold[0]) * (in_f // fold[1])
    return int(beats)


def _clock_floor(ir: IRGraph, plan: Plan, fixed_fold: set):
    """(clocks, node) of the slowest stage that folding cannot speed up."""
    def cost(n):
        return _stage_clocks(n, plan.fold_of(n.name) if n.name in fixed_fold else None)
    slow = max(ir.nodes, key=cost)
    return cost(slow), slow


def _fold_for_throughput(ir: IRGraph, plan: Plan, fixed_fold: set) -> None:
    fps = plan.objective["fps"]
    if fps is None:
        return
    budget = int(plan.objective["clock_mhz"] * 1e6 // fps)
    floor, slow = _clock_floor(ir, plan, fixed_fold)
    if floor > budget:
        plan.notes.append(f"target {fps:,.0f}/s not reachable at {plan.objective['clock_mhz']:g} MHz: "
                          f"'{slow.name}' needs {floor:,} clocks per inference (budget {budget:,}); "
                          f"the other stages are balanced to it.")
        budget = floor
    _fold_to(ir, plan, fixed_fold, budget)


def _fold_to(ir: IRGraph, plan: Plan, fixed_fold: set, budget: int | None) -> None:
    """Fold every free linear stage to the fewest multipliers that take at
    most *budget* clocks per inference (``None``: fully parallel)."""
    for node in ir.nodes:
        if node.op_type not in FOLDABLE or node.name in fixed_fold:
            continue
        out_f, in_f = (int(d) for d in node.attrs["weight"].shape)
        best = (out_f, in_f)
        if budget is not None:
            for pe in _divisors(out_f):
                for simd in _divisors(in_f):
                    if _stage_clocks(node, (pe, simd)) > budget:
                        continue
                    # fewest multipliers; then fewer PEs (one requantiser per PE)
                    if (pe * simd, pe) < (best[0] * best[1], best[0]):
                        best = (pe, simd)
        plan.nodes[node.name]["fold"] = list(best)


def _fold_for_resources(ir: IRGraph, plan: Plan, fixed_fold: set, caps: dict,
                        fixed_depth: set = frozenset(), fixed_memory: set = frozenset()) -> None:
    """Lower the throughput until the estimated resources fit *caps*: the
    smallest clocks-per-inference budget whose plan fits (binary search over
    the budgets the folds can reach)."""
    from digitalify.cost import estimate_resources

    def fits() -> bool:
        _size_fifos(ir, plan, fixed_depth)
        _assign_memory(ir, plan, fixed_memory, caps)
        tot = estimate_resources(ir, plan)["total"]
        return all(tot[r] <= cap for r, cap in caps.items())

    if fits():
        return
    floor, _ = _clock_floor(ir, plan, fixed_fold)
    current = max(_stage_clocks(n, plan.fold_of(n.name)) for n in ir.nodes)
    cands = {floor}
    for node in ir.nodes:
        if node.op_type in FOLDABLE and node.name not in fixed_fold:
            out_f, in_f = (int(d) for d in node.attrs["weight"].shape)
            cands |= {_stage_clocks(node, (pe, simd)) for pe in _divisors(out_f) for simd in _divisors(in_f)}
    cands = sorted(c for c in cands if c > current and c >= floor)
    lo, hi, found = 0, len(cands) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        _fold_to(ir, plan, fixed_fold, cands[mid])
        if fits():
            found, hi = cands[mid], mid - 1
        else:
            lo = mid + 1
    clock = plan.objective["clock_mhz"]
    what = "the budget " + budget_text(caps) if plan.objective.get("budget") else "the device"
    if found is None:
        if cands:
            _fold_to(ir, plan, fixed_fold, cands[-1])
        return                           # _estimate notes that it does not fit
    _fold_to(ir, plan, fixed_fold, found)
    fps = plan.objective.get("fps")
    if fps:
        plan.notes.append(f"target {fps:,.0f}/s lowered to {clock * 1e6 / found:,.0f}/s to fit {what}.")


def _assign_memory(ir: IRGraph, plan: Plan, fixed_memory: set, caps: dict) -> None:
    """Choose where folded stages keep their weights.  Starting from LUT
    ROMs, the ROMs that save the most LUTs per block-RAM tile move to block
    RAM while that lowers the larger of the LUT and block-RAM shares of the
    budget (``caps``, completed with the device), or while the LUTs exceed
    it.  A ROM that saves fewer than ``MIN_LUTS_PER_BRAM`` LUTs per tile
    stays in LUTs, and block RAM never exceeds its cap."""
    from digitalify.cost import estimate_resources, load_model

    model = load_model(plan.device)
    free = [n for n in ir.nodes if n.op_type == "linear" and n.name not in fixed_memory]
    for node in free:
        plan.nodes[node.name]["memory"] = "lut"
    cands = []
    for node in free:
        if tuple(plan.fold_of(node.name)) == tuple(node.attrs["weight"].shape):
            continue
        lut = model.stage(node, plan)
        plan.nodes[node.name]["memory"] = "bram"
        bram = model.stage(node, plan)
        plan.nodes[node.name]["memory"] = "lut"
        gain, tiles = lut["luts"] - bram["luts"], bram["brams"] - lut["brams"]
        if tiles > 0 and gain >= MIN_LUTS_PER_BRAM * tiles:
            cands.append((gain / tiles, gain, tiles, node.name))
    if not cands:
        return
    total = estimate_resources(ir, plan, model)["total"]
    caps = {**device_caps(plan.device), **caps}
    cap_l, cap_b = max(caps["luts"], 1), caps["brams"]
    luts, brams = total["luts"], total["brams"]
    for _, gain, tiles, name in sorted(cands, reverse=True):
        if brams + tiles > cap_b:
            continue
        before = max(luts / cap_l, brams / cap_b)
        after = max((luts - gain) / cap_l, (brams + tiles) / cap_b)
        if luts > cap_l or after < before:
            plan.nodes[name]["memory"] = "bram"
            luts, brams = luts - gain, brams + tiles


def _handler_of(plan: Plan):
    from digitalify.operators.registry import OPERATOR_REGISTRY

    def handler(node):
        return OPERATOR_REGISTRY[node.op_type](plan.pipeline_of(node.name), plan.fold_of(node.name),
                                               plan.device, plan.memory_of(node.name))
    return handler


def suggest_fifo_depths(ir: IRGraph, handler_of) -> dict:
    """Suggested depth of every ``fifo`` stage when each stage is built by
    ``handler_of(node)``: the beats a branch holds while the join waits for
    the others at the network's steady-state rate (data dependencies plus
    the latency difference of the branches, see :mod:`digitalify.ir.dag`),
    plus ``FIFO_MARGIN``; 0 where the branch never has to wait."""
    from digitalify.ir.dag import fifo_depths, schedule, scheduled_depths, smoothing_depths

    if not any(n.op_type == "fifo" for n in ir.nodes):
        return {}
    clocks = max(_stage_clocks(n, handler_of(n).folding) for n in ir.nodes)
    per_beat = max(1.0, clocks / ir.in_pixels)
    depths = fifo_depths(ir, lambda n: handler_of(n).node_latency(n) + 1, per_beat)
    service = {n.name: _stage_clocks(n, handler_of(n).folding) / max(n.in_pixels, n.out_pixels)
               for n in ir.nodes if n.op_type in FOLDABLE + SCHEDULED}
    sched = schedule(ir, service, float(clocks))
    depths.update(smoothing_depths(ir, service, float(clocks), sched[0]))
    for name, d in scheduled_depths(ir, service, float(clocks), sched).items():
        depths[name] = max(depths.get(name, 0), d)
    return {name: d + FIFO_MARGIN if d > 0 else 0 for name, d in depths.items()}


def _size_fifos(ir: IRGraph, plan: Plan, fixed_depth: set) -> None:
    suggested = suggest_fifo_depths(ir, _handler_of(plan))
    for name, depth in suggested.items():
        if name not in fixed_depth:
            plan.nodes[name]["depth"] = int(depth)


#: Rounds of :func:`_check_flow` (each one simulates the network's handshakes).
FLOW_ROUNDS = 12
#: Smallest growth (words) of a FIFO that :func:`_check_flow` tries to give back.
FLOW_GIVE_BACK = 16


def _check_flow(ir: IRGraph, plan: Plan, fixed_depth: set) -> None:
    """Check the FIFO depths with a clock-by-clock model of the handshakes
    (:mod:`digitalify.ir.flowsim`) and deepen those that hold the network
    back.

    The depths of :func:`suggest_fifo_depths` come from models of one join
    or one window chain at a time.  A long branch of folded stages and
    upsamplings, or a broadcast whose other reader is full, can still stall
    a stage with no slack.  While the simulated clocks per inference exceed
    the slowest stage's, every FIFO that was full, and every absent one
    (depth 0) whose producer was held up, gets deeper.  The fastest depths
    found are kept, and the FIFOs deepened by ``FLOW_GIVE_BACK`` words or
    more go back to their first depths, a group at a time, wherever the
    network keeps that rate without the extra words."""
    from digitalify.ir.flowsim import simulate_flow

    fifos = [n for n in ir.nodes if n.op_type == "fifo" and n.name not in fixed_depth]
    if not fifos:
        return
    handler_of = _handler_of(plan)
    period = max(_stage_clocks(n, handler_of(n).folding) for n in ir.nodes)

    def run():
        depths = {n: int(k["depth"]) for n, k in plan.nodes.items() if k["op"] == "fifo"}
        r = simulate_flow(ir, handler_of, depths)
        return r, (r.interval or 0) <= period

    first = {n.name: int(plan.nodes[n.name]["depth"]) for n in fifos}

    def depths_now():
        return {n.name: int(plan.nodes[n.name]["depth"]) for n in fifos}

    def set_depths(d):
        for name, v in d.items():
            plan.nodes[name]["depth"] = v

    r, ok = run()
    best = (r.interval or 0, depths_now())
    for _ in range(FLOW_ROUNDS):
        if ok:
            break
        grow = [n.name for n in fifos
                if r.full.get(n.name, 0) > 0
                or (plan.nodes[n.name]["depth"] == 0 and r.held.get(n.input_names[0], 0) > 0)]
        if not grow:
            break
        for name in grow:
            d = int(plan.nodes[name]["depth"])
            plan.nodes[name]["depth"] = max(d + d // 2, d + FIFO_MARGIN + 2)
        r, ok = run()
        if (r.interval or 0) < best[0]:
            best = (r.interval or 0, depths_now())
    set_depths(best[1])
    target = max(period, best[0])

    def holds():
        r_ = simulate_flow(ir, handler_of, {n: int(k["depth"]) for n, k in plan.nodes.items()
                                            if k["op"] == "fifo"})
        return (r_.interval or 0) <= target

    def give_back(names):
        """Back to the first depths, a group at a time: the whole group if
        the network keeps its rate, otherwise each half."""
        keep = {n: plan.nodes[n]["depth"] for n in names}
        set_depths({n: first[n] for n in names})
        if holds():
            return
        set_depths(keep)
        if len(names) > 1:
            give_back(names[:len(names) // 2])
            give_back(names[len(names) // 2:])

    grown = sorted((n for n in first if plan.nodes[n]["depth"] >= first[n] + FLOW_GIVE_BACK),
                   key=lambda n: plan.nodes[n]["depth"] - first[n])
    if grown:
        give_back(grown)
    if best[0] > period:
        plan.notes.append(f"the FIFOs leave the network at {best[0]:,.0f} clocks per inference in a "
                          f"clock-by-clock simulation of its handshakes, above the {period:,} of its "
                          "slowest stage.")


def _estimate(ir: IRGraph, plan: Plan) -> None:
    from digitalify.cost import RESOURCES, estimate_resources
    from digitalify.ir.dag import arrival

    res = estimate_resources(ir, plan)
    clock = plan.objective["clock_mhz"]
    handler_of = _handler_of(plan)
    lats = {n.name: 0 if n.op_type == "fifo" and not plan.nodes[n.name]["depth"]    # wired through
            else handler_of(n).node_latency(n) + 1 for n in ir.nodes}               # core + skid buffer
    latency = int(arrival(ir, lambda n: lats[n.name])[ir.nodes[-1].name])
    worst, mults = None, 0
    for node in ir.nodes:
        fold = plan.fold_of(node.name)
        clocks = _stage_clocks(node, fold)
        lat = lats[node.name]
        if worst is None or clocks > worst[1]:
            worst = (node.name, clocks)
        if node.name in plan.nodes:
            est = {"clocks_per_inference": clocks, "latency": lat}
            if node.op_type in FOLDABLE:
                out_f, in_f = (int(d) for d in node.attrs["weight"].shape)
                est["multipliers"] = fold[0] * fold[1]
                est["parallel"] = tuple(fold) == (out_f, in_f)
                mults += est["multipliers"]
            elif node.op_type == "fifo":
                depth, lag = plan.nodes[node.name]["depth"], int(node.attrs.get("lag", 0))
                if depth < lag:
                    plan.notes.append(f"fifo '{node.name}': depth {depth} is below {lag}, the beats its "
                                      f"branch must hold while '{node.attrs.get('join')}' waits for the "
                                      "others: the network can deadlock.")
            est.update(res["stages"][node.name])
            plan.nodes[node.name]["estimate"] = est
    fps = clock * 1e6 / worst[1]
    total = res["total"]
    caps = device_caps(plan.device)
    plan.estimate = {"clocks_per_inference": worst[1], "fps": round(fps, 1), "bottleneck": worst[0],
                     "latency_clocks": latency, "multipliers": mults, "resources": total,
                     "utilization": {r: round(100 * total[r] / caps[r], 1) if caps[r] else None
                                     for r in RESOURCES}}
    limit = plan.objective.get("budget") or caps
    over = [r for r in RESOURCES if r in limit and total[r] > limit[r]]
    if over:
        what = "the budget" if plan.objective.get("budget") else "the device"
        plan.notes.append("estimated " + ", ".join(f"{r} {total[r]:,.0f} > {limit[r]:,.0f}" for r in over)
                          + f": the network does not fit {what} (lower the target or fold more stages).")
    target = plan.objective.get("fps")
    if target and fps < target * (1 - 1e-9) and not any(n.startswith("target") for n in plan.notes):
        plan.notes.append(f"target {target:,.0f}/s missed: {fps:,.0f}/s with these knobs "
                          f"(bottleneck '{worst[0]}').")


# ---------------------------------------------------------------------------
# Resource budgets
# ---------------------------------------------------------------------------

_DEVICE_FIELD = {"luts": "luts", "ffs": "ffs", "dsps": "dsps", "brams": "brams"}


def device_caps(dev: Device) -> dict:
    """Resources of *dev*: ``{"luts", "ffs", "dsps", "brams"}``."""
    return {r: float(getattr(dev, f)) for r, f in _DEVICE_FIELD.items()}


def normalize_budget(budget, dev: Device) -> dict | None:
    """``0.5`` / ``{"luts": 0.5, "dsps": 100}`` → absolute ``{resource: count}``."""
    if budget is None:
        return None
    caps = device_caps(dev)
    if isinstance(budget, (int, float)):
        budget = {r: float(budget) for r in caps}
    if not isinstance(budget, dict):
        raise ValueError(f"budget must be a fraction of the device or a dict, got {budget!r}.")
    out = {}
    for r, v in budget.items():
        key = {"lut": "luts", "ff": "ffs", "flip_flops": "ffs", "dsp": "dsps", "bram": "brams"}.get(r, r)
        if key not in caps:
            raise ValueError(f"Unknown resource '{r}' in budget; valid: {list(caps)}.")
        v = float(v)
        if v < 0:
            raise ValueError(f"budget for {key} must not be negative, got {v}.")
        out[key] = round(v * caps[key], 1) if 0 < v <= 1 else v
    return out


def budget_text(caps: dict) -> str:
    return ", ".join(f"{v:,.0f} {r}" for r, v in caps.items())


def _res(v) -> str:
    if v is None:
        return "-"
    return f"{v:,.0f}" if float(v).is_integer() or v >= 10 else f"{v:g}"


def resources_text(estimate: dict, dev: Device) -> str:
    tot, util = estimate["resources"], estimate.get("utilization") or {}
    names = {"luts": "LUT", "ffs": "FF", "dsps": "DSP", "brams": "BRAM"}
    return ", ".join(f"{_res(tot[r])} {names[r]}" + (f" ({util[r]:g}%)" if util.get(r) is not None else "")
                     for r in names)


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def _is_yaml(path) -> bool:
    return os.fspath(path).lower().endswith((".yaml", ".yml"))


def _yaml():
    try:
        import yaml
    except ImportError:
        raise ImportError("YAML plans need PyYAML (pip install pyyaml); or use a .json path.") from None
    return yaml


def _compact_json(data, indent: int = 0) -> str:
    """JSON with one line per stage knob: short lists stay on one line."""
    pad = "  " * (indent + 1)
    if isinstance(data, dict) and data:
        items = [f"{pad}{json.dumps(k)}: {_compact_json(v, indent + 1)}" for k, v in data.items()]
        return "{\n" + ",\n".join(items) + "\n" + "  " * indent + "}"
    return json.dumps(data)


def load_plan(plan) -> Plan:
    """A :class:`Plan`, a path to a saved plan, or a plan dict → :class:`Plan`."""
    if isinstance(plan, Plan):
        return plan
    if isinstance(plan, dict):
        return Plan.from_dict(plan)
    return Plan.load(plan)
