"""
Jupyter interface: plan, inspect, edit, build and simulate a network.

>>> import digitalify
>>> ui = digitalify.interface("model.onnx", device="kv260", fps=20_000)
>>> ui                     # last line of a cell: shows the editor

The editor shows the device and the target, one row of knobs per stage
(folding, weight memory, pipeline registers, thresholds; the depth of the FIFOs in front
of the branch joins) and the plan's estimates, which update at every
change.  "Re-plan" applies a new device / target and keeps
the knobs changed by hand; "Build VHDL", "Simulate" and "Save plan" act on
the plan as shown.  Everything the buttons do is also a method
(:meth:`PlanEditor.replan`, :meth:`build`, :meth:`simulate`, :meth:`save`),
and ``ui.plan`` is the :class:`~digitalify.Plan` being edited.
"""

from __future__ import annotations

import html

from digitalify.device import get_device, list_devices
from digitalify.ir.graph import IRGraph
from digitalify.operators.base import normalize_pipeline
from digitalify.planner import Plan, _res, budget_text, load_plan, make_plan, resources_text

LINEAR_FLAGS = ("products", "tree", "acc", "mult", "round")


def plan_html(plan: Plan) -> str:
    """HTML table of a plan's knobs and estimates (``Plan._repr_html_``)."""
    obj = plan.objective
    target = f"{obj['fps']:,.0f} inferences/s" if obj.get("fps") else "maximum throughput"
    if obj.get("budget"):
        target += ", budget " + budget_text(obj["budget"])
    head = (f"<b>{html.escape(plan.model)}</b> on <b>{html.escape(str(plan.device))}</b><br>"
            f"Target: {target} at {obj['clock_mhz']:g} MHz")
    rows = []
    bott = plan.estimate.get("bottleneck")
    for name, k in plan.nodes.items():
        est = k.get("estimate", {})
        if k["op"] in ("linear", "lstm"):
            fold = "parallel" if est.get("parallel") else f"{k['fold'][0]} &times; {k['fold'][1]}"
            if not est.get("parallel") and k.get("memory") == "bram":
                fold += ", weights in BRAM"
            thr = "yes" if k.get("thresholds", k["op"] == "lstm") else "no"
        elif k["op"] == "fifo":
            fold, thr = (f"depth {k['depth']}" if k["depth"] else "none (wired)"), "&ndash;"
        else:
            fold, thr = "&ndash;", "&ndash;"
        style = ' style="font-weight:bold"' if name == bott else ""
        rows.append(f"<tr{style}><td>{name}</td><td>{k['op']}</td><td>{fold}</td>"
                    f"<td>{est.get('multipliers', '&ndash;')}</td>"
                    f"<td style='text-align:right'>{est.get('clocks_per_inference', 0):,}</td>"
                    f"<td style='text-align:right'>{est.get('latency', '')}</td>"
                    + "".join(f"<td style='text-align:right'>{_res(est.get(r))}</td>"
                              for r in ("luts", "ffs", "dsps", "brams"))
                    + f"<td>{thr}</td>"
                    f"<td>{html.escape(', '.join(k.get('pipeline', [])) or '-')}</td></tr>")
    table = ("<table><tr><th>stage</th><th>op</th><th>fold (PE &times; SIMD)</th><th>mults</th>"
             "<th>clocks / inference</th><th>latency</th><th>LUT</th><th>FF</th><th>DSP</th><th>BRAM</th>"
             "<th>thresholds</th><th>pipeline</th></tr>"
             + "".join(rows) + "</table>")
    e = plan.estimate
    foot = ""
    if e:
        foot = (f"<p><b>{e['fps']:,.0f} inferences/s</b> ({e['clocks_per_inference']:,} clocks per "
                f"inference, bottleneck <b>{e['bottleneck']}</b>), latency {e['latency_clocks']:,} clocks, "
                f"{e['multipliers']:,} multipliers in linear stages</p>")
        if e.get("resources"):
            from digitalify.cost import load_model
            foot += (f"<p>Resources (estimated): <b>{html.escape(resources_text(e, plan.device))}</b>"
                     f"<br><small>{html.escape(_model_note(load_model(plan.device)))}</small></p>")
    notes = "".join(f"<p style='color:#b36b00'>&#9888; {html.escape(n)}</p>" for n in plan.notes)
    return f"<div>{head}{table}{foot}{notes}</div>"


def _model_note(model) -> str:
    err = model.error.get("luts")
    acc = f"; typical error {err['median'] * 100:.0f}% on LUTs" if err else ""
    return f"Resource model: {model.source}{acc}."


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


class PlanEditor:
    """Widget editor of a :class:`~digitalify.Plan` (see the module docstring).

    Parameters
    ----------
    model : path | onnx.ModelProto | ModelWrapper
        The QONNX network.
    plan : Plan | path, optional
        Start from this plan instead of planning from ``device`` / ``fps``.
    device, fps, clock_mhz, name, budget
        As in :func:`digitalify.plan`.
    """

    def __init__(self, model, plan=None, device=None, fps=None, clock_mhz=None, name=None, budget=None):
        import ipywidgets as w

        if isinstance(model, IRGraph):
            raise TypeError("The editor needs the QONNX model (the thresholds knob re-imports it).")
        self.model, self.name = model, name
        self.plan = load_plan(plan) if plan is not None else make_plan(
            model, device=device, fps=fps, clock_mhz=clock_mhz, name=name, budget=budget)
        self._ir = None
        self._busy = False

        dev = self.plan.device
        self.device_w = w.Combobox(value=dev.name, options=list_devices(), description="Device",
                                   ensure_option=False)
        self.fps_w = w.FloatText(value=self.plan.objective.get("fps") or 0.0,
                                 description="Inferences/s", tooltip="0 = maximum throughput")
        self.clock_w = w.FloatText(value=self.plan.objective["clock_mhz"], description="Clock MHz")
        self.budget_w = w.BoundedFloatText(value=_budget_pct(self.plan), min=0, max=100, step=5,
                                           description="Budget %",
                                           tooltip="Share of every resource of the device (0 = no limit "
                                                   "with a target, whole device without)")
        replan = w.Button(description="Re-plan", button_style="primary",
                          tooltip="New device / target; keeps the knobs changed by hand")
        replan.on_click(lambda _: self._guard(self.replan))
        self.out_dir_w = w.Text(value="vhdl_out", description="Output dir")
        build = w.Button(description="Build VHDL", icon="microchip")
        build.on_click(lambda _: self._guard(lambda: self._report(self.build(self.out_dir_w.value))))
        sim = w.Button(description="Simulate (GHDL)", icon="play")
        sim.on_click(lambda _: self._guard(lambda: self._report(self.simulate())))
        self.path_w = w.Text(value="plan.json", description="Plan file")
        save = w.Button(description="Save plan", icon="save")
        save.on_click(lambda _: self._guard(lambda: self._report(self.save(self.path_w.value))))

        self.rows_box = w.VBox()
        self.summary_w = w.HTML()
        self.message_w = w.HTML()
        self.widget = w.VBox([
            w.HBox([self.device_w, self.fps_w, self.clock_w, self.budget_w, replan]),
            w.HTML("<b>Knobs per stage</b> (changes update the estimates)"),
            self.rows_box,
            self.summary_w,
            w.HBox([self.out_dir_w, build, sim]),
            w.HBox([self.path_w, save]),
            self.message_w,
        ])
        self._rebuild_rows()
        self._refresh()

    # ---- notebook display ------------------------------------------------------

    def _ipython_display_(self):
        from IPython.display import display
        display(self.widget)

    # ---- actions ------------------------------------------------------------------

    def replan(self, device=None, fps=None, clock_mhz=None, budget=None) -> Plan:
        """Plan again for a new device / target / budget (the widget values by
        default), keeping every knob changed by hand."""
        device = device or self.device_w.value
        fps = fps if fps is not None else (self.fps_w.value or None)
        clock_mhz = clock_mhz or self.clock_w.value or None
        if budget is None and self.budget_w.value:
            budget = self.budget_w.value / 100
        self.plan = make_plan(self.model, device=get_device(device), fps=fps, clock_mhz=clock_mhz,
                              keep=self.plan, name=self.name, budget=budget)
        self._busy = True
        try:
            self.device_w.value = self.plan.device.name
            self.fps_w.value = self.plan.objective.get("fps") or 0.0
            self.clock_w.value = self.plan.objective["clock_mhz"]
            self.budget_w.value = _budget_pct(self.plan)
        finally:
            self._busy = False
        self._ir = None
        self._rebuild_rows()
        self._refresh()
        return self.plan

    def build(self, output_dir: str | None = None) -> dict[str, str]:
        """VHDL of the plan as shown (written to *output_dir* when given)."""
        from digitalify import convert
        return convert(self.model, output_dir=output_dir, name=self.name, plan=self.plan)

    def simulate(self, **kwargs):
        """GHDL simulation of the plan as shown (``digitalify.simulate`` options)."""
        from digitalify import simulate
        return simulate(self.model, name=self.name, plan=self.plan, **kwargs)

    def save(self, path) -> str:
        self.plan.save(path)
        return f"Plan saved to {path}"

    # ---- knob rows -------------------------------------------------------------------

    def ir(self) -> IRGraph:
        """The network as imported with the plan's thresholds choices."""
        if self._ir is None:
            from digitalify import from_qonnx
            self._ir = from_qonnx(self.model, name=self.name, thresholds=self.plan.thresholds_map())
        return self._ir

    def _rebuild_rows(self):
        import ipywidgets as w
        ir = self.ir()
        self.knob_widgets = {}
        rows = []
        for name, knobs in self.plan.nodes.items():
            node = ir.get_node(name)
            p = normalize_pipeline(list(knobs.get("pipeline", [])))
            ws = {}
            label = w.HTML(f"<code>{name}</code>", layout=w.Layout(width="90px"))
            if knobs["op"] == "linear":
                out_f, in_f = (int(d) for d in node.attrs["weight"].shape)
                beats = max(node.in_pixels, node.out_pixels)
                options = sorted(((pe, s) for pe in _divisors(out_f) for s in _divisors(in_f)),
                                 key=lambda f: (-f[0] * f[1], f[0]))
                ws["fold"] = w.Dropdown(
                    options=[(("parallel" if f == (out_f, in_f) else f"{f[0]} x {f[1]}")
                              + f"  ({f[0] * f[1]} mult, {beats * (out_f // f[0]) * (in_f // f[1]):,} clk)", f)
                             for f in options],
                    value=tuple(knobs["fold"]), layout=w.Layout(width="260px"))
                for flag in LINEAR_FLAGS:
                    ws[flag] = w.Checkbox(value=flag in p.stages, description=flag, indent=False,
                                          layout=w.Layout(width="80px"))
                ws["tree_every"] = w.BoundedIntText(value=p.tree_every, min=1, max=16, description="every",
                                                    layout=w.Layout(width="110px"))
                ws["mult_depth"] = w.BoundedIntText(value=p.mult_depth or 1, min=1, max=6, description="regs",
                                                    layout=w.Layout(width="110px"))
                ws["thresholds"] = w.Checkbox(value=bool(knobs["thresholds"]), description="thresholds",
                                              indent=False, layout=w.Layout(width="100px"))
                ws["memory"] = w.Dropdown(options=[("weights: LUT", "lut"), ("weights: BRAM", "bram")],
                                          value=knobs.get("memory") or "lut", layout=w.Layout(width="140px"),
                                          tooltip="Where a folded stage keeps its weights")
                row = [label, ws["fold"], ws["memory"], *(ws[f] for f in LINEAR_FLAGS[:2]), ws["tree_every"],
                       *(ws[f] for f in LINEAR_FLAGS[2:4]), ws["mult_depth"], ws["round"], ws["thresholds"]]
            elif knobs["op"] == "lstm":
                from digitalify.planner import _stage_clocks
                out_f, in_f = (int(d) for d in node.attrs["weight"].shape)
                options = sorted(((pe, s) for pe in _divisors(out_f) for s in _divisors(in_f)),
                                 key=lambda f: (-f[0] * f[1], f[0]))
                ws["fold"] = w.Dropdown(
                    options=[(("parallel" if f == (out_f, in_f) else f"{f[0]} x {f[1]}")
                              + f"  ({f[0] * f[1]} mult, {_stage_clocks(node, f):,} clk)", f)
                             for f in options],
                    value=tuple(knobs["fold"]), layout=w.Layout(width="260px"))
                row = [label, ws["fold"], w.HTML(f"<small>LSTM, {node.attrs['hidden']} hidden units: "
                                                 "fold of the gate unit</small>")]
            elif knobs["op"] == "fifo":
                lag = int(node.attrs.get("lag", 0))
                ws["depth"] = w.BoundedIntText(value=int(knobs["depth"]), min=0, max=1 << 20,
                                               description="depth", layout=w.Layout(width="160px"))
                before = node.attrs.get("join") or node.attrs.get("feeds") or node.attrs.get("border", "")
                hint = (f"minimum {lag} (below: deadlock); 0 = no FIFO" if "join" in node.attrs
                        else "keeps the producer going during a padding border or a replayed row; 0 = no FIFO"
                        if "border" in node.attrs
                        else "smooths bursts for a folded stage; 0 = no FIFO")
                row = [label, w.HTML(f"FIFO before <code>{before}</code>", layout=w.Layout(width="260px")),
                       ws["depth"], w.HTML(f"<small>{hint}</small>")]
            elif knobs["op"] in ("attention", "layernorm"):
                from digitalify.planner import _stage_clocks
                what = (f"{node.attrs['heads']}-head attention over {node.attrs['tokens']} steps"
                        if knobs["op"] == "attention" else f"layer norm of {node.out_features} values")
                row = [label, w.HTML(what, layout=w.Layout(width="260px")),
                       w.HTML(f"<small>fixed schedule: {_stage_clocks(node):,} clocks per inference "
                              "(no knobs)</small>")]
            else:
                ws["pool"] = w.Checkbox(value="pool" in p.stages, description="pool register",
                                        indent=False)
                row = [label, w.HTML(f"pool of {node.attrs['window']}", layout=w.Layout(width="260px")),
                       ws["pool"]]
            for widget in ws.values():
                widget.observe(lambda change, n=name: self._knob_changed(n), names="value")
            self.knob_widgets[name] = ws
            rows.append(w.HBox(row))
        self.rows_box.children = rows

    def _knobs_from_widgets(self, name: str) -> dict:
        ws, knobs = self.knob_widgets[name], dict(self.plan.nodes[name])
        if knobs["op"] == "linear":
            knobs["fold"] = list(ws["fold"].value)
            stages = []
            for flag in LINEAR_FLAGS:
                if ws[flag].value:
                    n = ws["tree_every"].value if flag == "tree" else ws["mult_depth"].value if flag == "mult" else 1
                    stages.append(f"{flag}:{n}" if n > 1 else flag)
            knobs["pipeline"] = stages
            knobs["thresholds"] = bool(ws["thresholds"].value)
            knobs["memory"] = ws["memory"].value
        elif knobs["op"] == "lstm":
            knobs["fold"] = list(ws["fold"].value)
        elif knobs["op"] == "fifo":
            knobs["depth"] = int(ws["depth"].value)
        elif knobs["op"] == "pool":
            knobs["pipeline"] = ["pool"] if ws["pool"].value else []
        return knobs

    def _knob_changed(self, name: str):
        if self._busy:
            return
        old = self.plan.nodes[name]
        new = self._knobs_from_widgets(name)
        self.plan.nodes[name] = new
        if new.get("thresholds") != old.get("thresholds"):
            self._ir = None                      # the stage changes: import again
        self._refresh()

    def _refresh(self):
        try:
            self.plan.check(self.ir())
            self.message_w.value = ""
        except ValueError as exc:
            self.message_w.value = f"<p style='color:#c00'>{html.escape(str(exc))}</p>"
        self.summary_w.value = plan_html(self.plan)

    # ---- helpers -----------------------------------------------------------------------

    def _guard(self, action):
        try:
            action()
        except Exception as exc:                 # shown in the notebook, not raised into the void
            self.message_w.value = f"<p style='color:#c00'>{html.escape(type(exc).__name__)}: " \
                                   f"{html.escape(str(exc))}</p>"

    def _report(self, result):
        if isinstance(result, dict):
            text = f"{len(result)} VHDL files" + (f" written to {self.out_dir_w.value}" if self.out_dir_w.value else "")
        elif hasattr(result, "summary"):
            text = result.summary()
        else:
            text = str(result)
        self.message_w.value = f"<p>{html.escape(text)}</p>"


def _budget_pct(plan: Plan) -> float:
    """The budget as one share of the device (the largest share), in %."""
    from digitalify.planner import device_caps
    budget = plan.objective.get("budget")
    if not budget:
        return 0.0
    caps = device_caps(plan.device)
    return round(max(100 * v / caps[r] for r, v in budget.items() if caps.get(r)), 1)


def interface(model, plan=None, device=None, fps=None, clock_mhz=None, name=None,
              budget=None) -> PlanEditor:
    """Open the notebook editor for *model* (see :class:`PlanEditor`)."""
    return PlanEditor(model, plan=plan, device=device, fps=fps, clock_mhz=clock_mhz, name=name,
                      budget=budget)
