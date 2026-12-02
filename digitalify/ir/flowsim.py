"""
Clock-by-clock model of the handshakes of a planned network.

The generated VHDL moves a beat when valid and ready are both '1'; what a
stage does with the data does not change *when* beats move.  This module
replays only the control: per stage the counters of the core, its pipeline
registers (frozen with the clock enable) and the two-register skid buffer;
the broadcast of a stream to several readers; the FIFOs; the network input
offered one beat per clock and the output always ready.  It reproduces the
clocks per inference of a GHDL simulation without backpressure, so the
planner can check FIFO depths against stalls that its per-chain models do
not see (a long branch of folded stages and upsamplings, a fork whose other
reader is full).

:func:`simulate_flow` returns the clock of the first output beat of every
inference and, per stage, the clocks it spent held up by a full output.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from digitalify.ir.dag import stage_need
from digitalify.ir.graph import IRGraph

#: Stages that take an input beat only for the output beats that need a new
#: one, and emit the others on their own (border, replayed rows, pixels).
_EMITTERS = ("pad", "upsample", "unflatten")
_JOINS = ("add", "concat")
#: Stages with a fixed schedule: they load beats while idle, then compute
#: (their handler's ``schedule``).
_BLOCKS = ("attention", "layernorm")


@dataclass
class FlowResult:
    """``starts``: clock of the first beat of every output tensor;
    ``held[name]``: clocks a stage had a beat its readers did not take;
    ``full[name]``: clocks a FIFO was full."""
    starts: list[int]
    held: dict[str, int] = field(default_factory=dict)
    full: dict[str, int] = field(default_factory=dict)

    @property
    def interval(self) -> float | None:
        """Steady-state clocks per inference: the mean interval between
        output tensors after the first one (which carries the start-up)."""
        if len(self.starts) < 3:
            return float(self.starts[-1] - self.starts[-2]) if len(self.starts) == 2 else None
        return (self.starts[-1] - self.starts[1]) / (len(self.starts) - 2)


class _Stage:
    __slots__ = ("name", "kind", "srcs", "lat", "pipe", "main_v", "skid_v", "pos", "n_pos", "takes",
                 "emits", "busy", "left", "items", "count", "depth", "ov", "readers", "done", "links",
                 "ready", "took", "out_ok", "offsets", "last_offset", "banks", "n_full")


def simulate_flow(ir: IRGraph, handler_of, depths: dict[str, int], n_frames: int = 4,
                  max_clocks: int | None = None) -> FlowResult:
    """Control-only simulation of *n_frames* inferences offered back to back.

    *handler_of(node)* gives the stage's VHDL handler (its folding and
    latency), *depths* the depth of every ``fifo`` stage (0: wired through).
    """
    # ---- build: FIFOs of depth 0 are wires --------------------------------
    alias: dict[str, str] = {}
    stages: list[_Stage] = []
    by_name: dict[str, _Stage] = {}

    def resolve(name):
        while name in alias:
            name = alias[name]
        return name

    for node in ir.nodes:
        if node.op_type == "fifo" and int(depths.get(node.name, 0)) <= 0:
            alias[node.name] = node.input_names[0]
            continue
        s = _Stage()
        s.name = node.name
        s.srcs = [resolve(x) for x in node.input_names]
        op = node.op_type
        s.pos = 0
        s.main_v = s.skid_v = False
        s.busy, s.left, s.items = False, 0, 1
        s.count, s.depth, s.ov = 0, 0, False
        s.lat = 1
        h = handler_of(node)
        if op == "fifo":
            s.kind = "fifo"
            s.depth = int(depths[node.name])
        elif op in _JOINS:
            s.kind = "join"
        elif op in _EMITTERS:
            s.kind = "emit"
            need = stage_need(node)
            seen = np.maximum.accumulate(np.concatenate([[-1], need]))[:-1]
            s.takes = (need > seen).tolist()
            s.n_pos = len(need)
        elif op in _BLOCKS:
            s.kind = "block"                         # loads beats while idle, then runs a fixed schedule
            s.n_pos, offs, s.banks = h.schedule(node)
            s.offsets = set(offs)
            s.last_offset = max(offs)
            s.n_full = 0
        elif op == "lstm":
            s.kind = "folded"                        # one step per loop through the gate unit
            s.items = h.step_clocks(node)
            s.lat = 1
        elif op == "linear" and h.folding is not None and tuple(h.fold(node)) != tuple(node.attrs["weight"].shape):
            s.kind = "folded"
            out_f, in_f = node.attrs["weight"].shape
            pe, simd = h.fold(node)
            s.items = (out_f // pe) * (in_f // simd)
            s.lat = max(1, h.node_latency(node) - s.items)
        else:
            s.kind = "stream"
            need = stage_need(node)
            mask = np.zeros(node.in_pixels, dtype=bool)
            mask[need[need >= 0]] = True
            s.emits = mask.tolist()
            s.n_pos = node.in_pixels
            if op in ("linear", "pool"):
                s.lat = max(1, h.node_latency(node))
        s.pipe = [False] * s.lat
        s.readers, s.done = [], []
        stages.append(s)
        by_name[s.name] = s
    for s in stages:
        for k, src in enumerate(s.srcs):
            if src in by_name:
                by_name[src].readers.append((s, k))
    for s in stages:
        s.done = [False] * len(s.readers)
        s.pipe = deque(s.pipe, maxlen=s.lat)
        # input k: (source stage or None for the network input, index among its readers)
        s.links = [(None, 0) if src == "__input__" else
                   (by_name[src], next(i for i, (r, kk) in enumerate(by_name[src].readers) if r is s and kk == k))
                   for k, src in enumerate(s.srcs)]
        s.ready = [False] * len(s.srcs)
        s.took = [False] * len(s.srcs)
        s.out_ok = True
    last = by_name[resolve(ir.nodes[-1].name)]
    out_per = ir.out_pixels
    in_total = ir.in_pixels * n_frames
    if not max_clocks:
        from digitalify.planner import _stage_clocks
        slowest = max(_stage_clocks(n, handler_of(n).folding) for n in ir.nodes)
        max_clocks = 50 * (in_total + ir.out_pixels * n_frames) + 100_000 + 3 * (n_frames + 2) * slowest
    in_readers = [(s, k) for s in stages for k, (src, _) in enumerate(s.links) if src is None]
    fifos = [s for s in stages if s.kind == "fifo"]
    cores = [s for s in stages if s.kind != "fifo"]

    fed = 0
    got = 0
    starts: list[int] = []
    held = {s.name: 0 for s in stages}
    full = {s.name: 0 for s in fifos}

    def offered(link):
        src, i = link
        if src is None:
            return fed < in_total
        if not (src.ov if src.kind == "fifo" else src.main_v):
            return False
        return not src.done[i]

    for clk in range(max_clocks):
        # ---- ready of every stage input (registered state; joins: valids) --
        for s in fifos:
            s.ready[0] = s.count < s.depth
        for s in cores:
            ce = not s.skid_v
            kind = s.kind
            if kind == "stream":
                s.ready[0] = ce
            elif kind == "emit":
                s.ready[0] = ce and s.takes[s.pos]
            elif kind == "folded":
                s.ready[0] = ce and (not s.busy or s.left == 1)
            elif kind == "block":
                s.ready[0] = ce and (s.n_full < 2 if s.banks == 2 else not s.busy)
            else:                                            # join
                vs = [offered(link) for link in s.links]
                for k in range(len(vs)):
                    s.ready[k] = ce and all(vs[m] for m in range(len(vs)) if m != k)

        # ---- transfers; a beat leaves once every reader has it ------------------
        for s in stages:
            for k, link in enumerate(s.links):
                s.took[k] = s.ready[k] and offered(link)
        for s in stages:
            s.out_ok = all(d or r.ready[k] for d, (r, k) in zip(s.done, s.readers)) if s.readers else True
        input_taken = fed < in_total and all(r.ready[k] for r, k in in_readers)

        # ---- state updates ------------------------------------------------------
        for s in stages:
            v_out = s.ov if s.kind == "fifo" else s.main_v
            if v_out and s.readers:
                if s.out_ok:
                    s.done = [False] * len(s.readers)
                else:
                    s.done = [d or r.ready[k] for d, (r, k) in zip(s.done, s.readers)]
                    held[s.name] += 1
            if s is last and v_out:
                if got % out_per == 0:
                    starts.append(clk)
                got += 1
            if s.kind == "fifo":
                rd = s.count > 0 and (not s.ov or s.out_ok)
                if s.count >= s.depth:
                    full[s.name] += 1
                if rd:
                    s.ov = True
                elif s.out_ok:
                    s.ov = False
                s.count += int(s.took[0]) - int(rd)
                continue
            ce = not s.skid_v
            core_valid = s.pipe[-1]
            # skid buffer
            if s.out_ok or not s.main_v:
                if s.skid_v:
                    s.main_v, s.skid_v = True, False
                else:
                    s.main_v = core_valid
            elif core_valid and not s.skid_v:
                s.skid_v = True
            if not ce:
                continue
            new = False
            kind = s.kind
            if kind == "stream":
                if s.took[0]:
                    new = s.emits[s.pos]
                    s.pos = s.pos + 1 if s.pos + 1 < s.n_pos else 0
            elif kind == "emit":
                if not s.takes[s.pos] or s.took[0]:
                    new = True
                    s.pos = s.pos + 1 if s.pos + 1 < s.n_pos else 0
            elif kind == "folded":
                if s.busy:
                    s.left -= 1
                    if s.left == 0:
                        new = True
                        s.busy = False
                if s.took[0]:
                    s.busy, s.left = True, s.items
            elif kind == "block" and s.banks == 2:
                # the computation reads the registered state: a bank filled on this
                # clock starts next clock, a bank freed on this clock loads next clock
                if s.busy:
                    s.left += 1
                    new = s.left in s.offsets
                    if s.left == s.last_offset:
                        s.busy = False
                        s.n_full -= 1
                elif s.n_full > 0:
                    s.busy, s.left = True, 0
                if s.took[0]:
                    s.pos += 1
                    if s.pos == s.n_pos:
                        s.pos = 0
                        s.n_full += 1
            elif kind == "block":
                if s.busy:
                    s.left += 1
                    new = s.left in s.offsets
                    if s.left == s.last_offset:
                        s.busy = False
                elif s.took[0]:
                    s.pos += 1
                    if s.pos == s.n_pos:
                        s.pos, s.busy, s.left = 0, True, 0
            else:                                            # join
                new = all(s.took)
            s.pipe.appendleft(new)
        if input_taken:
            fed += 1
        if got >= out_per * n_frames:
            break
    return FlowResult(starts, held, full)
