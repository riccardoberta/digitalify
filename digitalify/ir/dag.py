"""
Branches, joins and bursts: the FIFOs of a dataflow graph.

Three kinds of ``fifo`` stage are inserted after import (:func:`insert_fifos`),
with depths chosen by the plan:

* in front of every input of a join, so that branches can wait for each
  other without deadlock (:func:`fifo_depths`, below);
* in front of every linear stage on an image, so that a folded stage keeps
  working through the gaps of a bursty input (:func:`smoothing_depths`);
* in front of every pad and upsample, so that the stage before it keeps
  working while the pad emits a border or the upsample replays a row
  (same function, and :func:`scheduled_depths`).

:func:`schedule` follows every stage beat by beat; the planner also checks
the depths with a clock-by-clock model of the handshakes
(:mod:`digitalify.ir.flowsim`).

Joins

When a stream feeds several branches that meet again at an ``add`` or a
``concat`` (a residual block, an inception module), the join takes one beat
from every input at a time.  A branch that needs many input beats before it
produces its first output (a 3x3 convolution waits for two rows through its
line buffers) holds the others back: the broadcast stalls as soon as the
short branch is full, and the long branch never gets the beats it waits for.
Each join input therefore goes through a ``fifo`` stage deep enough to hold
the beats that arrive before their partners can.

The depth comes from the data dependencies of every stage (*need*: the last
input beat a stage must have seen to produce output beat ``j``), composed
from the network input, plus the latency difference of the branches for full
throughput:

    N_s(j)   = last network-input beat output beat j of stream s depends on
    T_s(j)   = N_s(j) + A_s / cpb      (A_s: clocks of latency along the
                                         path, cpb: clocks per input beat)
    depth_k  = max_j #{i : T_k(i) < max_m T_m(j)} - j

``#{...} - j`` counts the beats input ``k`` has produced and the join has
not consumed yet while the slowest input waits for the network-input beat
it needs for beat ``j`` (``T`` is extended over successive inferences).
With ``A = 0`` the formula gives the smallest depth that cannot deadlock
(:func:`fifo_depths` with ``latency=None``).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from digitalify.ir.graph import IRGraph
from digitalify.ir.node import IRNode

#: Join stages: one beat from every input at a time.
JOIN_OPS = ("add", "concat")


def stage_need(node: IRNode) -> np.ndarray:
    """``need[j]``: index of the last input beat output beat ``j`` of *node*
    depends on (-1: none, e.g. a padding border before the first pixel)."""
    op = node.op_type
    if op in ("global_pool", "flatten"):
        return np.full(node.out_pixels, node.in_pixels - 1, dtype=np.int64)
    if op == "pad":
        t, l, b, r = node.attrs["pads"]
        h, w, _ = node.input_shape
        inside = np.zeros((h + t + b, w + l + r), dtype=np.int64)
        inside[t:t + h, l:l + w] = 1
        return np.cumsum(inside.reshape(-1)) - 1
    if op == "swg":
        kh, kw = node.attrs["kernel"]
        dh, dw = node.attrs.get("dilation", (1, 1))
        sh, sw = node.attrs["stride"]
        _, w, _ = node.input_shape
        ho, wo, _ = node.output_shape
        oy, ox = np.meshgrid(np.arange(ho), np.arange(wo), indexing="ij")
        return ((oy * sh + (kh - 1) * dh) * w + ox * sw + (kw - 1) * dw).reshape(-1).astype(np.int64)
    if op == "crop":
        y0, x0 = node.attrs["begin"]
        _, w, _ = node.input_shape
        ho, wo, _ = node.output_shape
        oy, ox = np.meshgrid(np.arange(ho), np.arange(wo), indexing="ij")
        return ((oy + y0) * w + ox + x0).reshape(-1).astype(np.int64)
    if op == "upsample":
        sh, sw = node.attrs["scale"]
        _, w, _ = node.input_shape
        ho, wo, _ = node.output_shape
        oy, ox = np.meshgrid(np.arange(ho), np.arange(wo), indexing="ij")
        return ((oy // sh) * w + ox // sw).reshape(-1).astype(np.int64)
    if op == "unflatten":
        return np.zeros(node.out_pixels, dtype=np.int64)
    if node.in_pixels != node.out_pixels:
        raise ValueError(f"No beat dependency rule for '{node.name}' ({op}).")
    return np.arange(node.out_pixels, dtype=np.int64)


def network_need(ir: IRGraph) -> dict[str, np.ndarray]:
    """``N_s`` for the network input and every node (see the module docstring)."""
    need = {"__input__": np.arange(ir.in_pixels, dtype=np.int64)}
    for node in ir.nodes:
        local = stage_need(node)
        n = np.full(len(local), -1, dtype=np.int64)
        for src in node.input_names:
            ns = need[src]
            n = np.maximum(n, np.where(local >= 0, ns[np.maximum(local, 0)], -1))
        need[node.name] = n
    return need


def arrival(ir: IRGraph, latency: Callable[[IRNode], float]) -> dict[str, float]:
    """Clocks from the network input to the output register of every stage
    along its slowest path (``latency(node)``: the stage's own clocks)."""
    t = {"__input__": 0.0}
    for node in ir.nodes:
        t[node.name] = max(t[s] for s in node.input_names) + float(latency(node))
    return t


def joins(ir: IRGraph) -> list[IRNode]:
    return [n for n in ir.nodes if n.op_type in JOIN_OPS]


def fifo_depths(ir: IRGraph, latency: Callable[[IRNode], float] | None = None,
                clocks_per_beat: float = 1.0) -> dict[str, int]:
    """Depth of every ``fifo`` stage in front of a join.

    ``latency=None``: the smallest depths that cannot deadlock.  Otherwise
    also the latency difference of the branches, so that the join does not
    stall the network at ``clocks_per_beat`` clocks per network-input beat.
    """
    need = network_need(ir)
    arr = arrival(ir, latency) if latency is not None else None
    by_name = {n.name: n for n in ir.nodes}
    period = ir.in_pixels                  # network-input beats per inference
    out: dict[str, int] = {}
    for join in joins(ir):
        times = []
        for src in join.input_names:
            # the FIFO itself does not count: measure from its source
            node = by_name.get(src)
            base = node.input_names[0] if node is not None and node.op_type == "fifo" else src
            t = need[base].astype(float)
            if arr is not None:
                t = t + arr[base] / clocks_per_beat
            times.append(t)
        # successive inferences follow one another: repeat the pattern until
        # the latest beat of the first inference is covered
        frames = int(np.ceil((max(t.max() for t in times) + 1) / period)) + 1
        ext = [np.concatenate([t + f * period for f in range(frames)]) for t in times]
        n = len(times[0])
        latest = np.max([t[:n] for t in ext], axis=0)
        for src, t in zip(join.input_names, ext):
            node = by_name.get(src)
            if node is None or node.op_type != "fifo":
                continue
            # beats input k has produced before the slowest input can produce
            # beat j (it waits for later input), minus the j already consumed
            held = np.searchsorted(t, latest, side="left") - np.arange(n)
            out[src] = int(max(0, held.max()))
    return out


#: Smoothing FIFOs hold at most this many beats in the skid buffers already.
SKID_BEATS = 2


#: Stages a burst passes through unchanged in rate (one beat per clock).
_WINDOW_CHAIN = ("pad", "crop", "swg", "pool", "relu", "requant", "lut", "fifo")


def _local_chain(ir: IRGraph, fifo: IRNode):
    """The window chain in front of *fifo*: ``(producer, need, dense, frame, border)``.

    *producer* is the stage whose stream feeds the chain (``"__input__"``
    for the network input).  The chain advances one beat per clock on its
    longest stream (the padded image): ``need[j]`` is the beat of that dense
    stream beat ``j`` entering the FIFO waits for, ``dense[i]`` the producer
    beat dense beat ``i`` waits for (-1: a padding border, none), *frame*
    the producer beats per inference and *border* the border FIFO in front
    of the chain's pad (None: no pad)."""
    def compose(idx, node):
        local = stage_need(node)
        return np.where(idx >= 0, local[np.maximum(idx, 0)], -1)

    by_name = {n.name: n for n in ir.nodes}
    chain, cur = [], fifo.input_names[0]     # chain[i] feeds chain[i - 1]; the last reads the producer
    while cur in by_name and by_name[cur].op_type in _WINDOW_CHAIN and len(by_name[cur].input_names) == 1:
        chain.append(by_name[cur])
        cur = by_name[cur].input_names[0]
    frame = by_name[cur].out_pixels if cur in by_name else ir.in_pixels
    n_out = chain[0].out_pixels if chain else frame
    need = np.arange(n_out, dtype=np.int64)
    border = next((n.name for n in chain if "border" in n.attrs), None)
    if not chain:
        return cur, need, np.arange(frame, dtype=np.int64), frame, border
    # the dense stream is the longest chain input (the padded image; of equal
    # ones, the nearest to the producer, so that a crop's dropped beats count)
    k = max(range(len(chain)), key=lambda i: (chain[i].in_pixels, i))
    for node in chain[:k + 1]:
        need = compose(need, node)
    to_prod = np.arange(chain[k].in_pixels, dtype=np.int64)
    for node in chain[k + 1:]:
        to_prod = compose(to_prod, node)
    return cur, need, to_prod, frame, border


def _frame_period(need: np.ndarray, dense: np.ndarray, ready: np.ndarray, p: float, c: float,
                  depth: int, period: float, frames: int = 4, border: int = 0) -> float:
    """Steady-state clocks per inference of a folded stage (``c`` clocks per
    beat) behind a FIFO of *depth* beats, fed through a window chain that
    advances one dense beat per clock; real dense beats wait for their
    producer beat, which comes at most every ``p`` clocks and exists from
    ``f · period + ready[i]`` (the network input it depends on, accepted
    one beat per clock).  The producer holds ``SKID_BEATS`` + *border*
    beats the chain has not taken (a border FIFO in front of the pad)."""
    n, nd, frame = len(need), len(dense), len(ready)
    held = depth + SKID_BEATS                 # beats between the chain and the stage
    ahead = SKID_BEATS + border               # beats between the producer and the chain
    emit = np.zeros(n * frames)
    start = np.zeros(n * frames)
    made = np.full(frame * (frames + 1), np.inf)       # producer beat q emitted at
    used = np.full(frame * (frames + 1), np.inf)       # producer beat q taken by the chain at
    produced = taken = -1
    t_dense, done = -np.inf, -1
    for j in range(n * frames):
        f, local = divmod(j, n)
        target = f * nd + need[local]
        e_prev = emit[j - 1] if j else -np.inf
        if target > done:
            # the chain moves again once the previous window has left it
            t_dense = max(t_dense, e_prev)
            while done < target:
                done += 1
                fd, ld = divmod(done, nd)
                q = dense[ld]
                t_dense += 1
                if q >= 0:
                    q += fd * frame
                    while produced < q:
                        # the producer holds `ahead` beats: it waits for the chain
                        produced += 1
                        fi, li = divmod(produced, frame)
                        t = fi * period + ready[li]
                        if produced:
                            t = max(t, made[produced - 1] + p)
                        if produced >= ahead:
                            t = max(t, used[produced - ahead])
                        made[produced] = t
                    t_dense = max(t_dense, made[q])
                    # beats a crop drops are taken on the way to beat q
                    used[taken + 1:q + 1] = np.minimum(used[taken + 1:q + 1], t_dense)
                    taken = max(taken, q)
        e = max(t_dense, e_prev + 1)
        if j >= held:
            e = max(e, start[j - held])       # a FIFO slot frees when the stage takes a beat
        emit[j] = e
        start[j] = e if j == 0 else max(e, start[j - 1] + c)
    last = [start[(k + 1) * n - 1] for k in range(frames)]
    return last[-1] - last[-2]


def _peak_period(by_name: dict, name: str, service: dict[str, float]) -> float:
    """Clocks per beat at which stage *name* can produce after a stall: a
    linear stage at its own service time; any other stage (a join, a pool,
    an elementwise stage) no faster than the slowest linear stage it waits
    for, found back through its inputs; the network input one beat per clock."""
    if name not in by_name:
        return 1.0
    node = by_name[name]
    if node.op_type in ("linear", "lstm", "attention", "layernorm"):
        return float(service.get(name, 1))
    p = max([_peak_period(by_name, s, service) for s in node.input_names] + [1.0])
    if node.out_pixels > node.in_pixels:     # upsample, unflatten: several beats per input beat
        p = max(1.0, p * node.in_pixels / node.out_pixels)
    return p


def smoothing_depths(ir: IRGraph, service: dict[str, float], period: float,
                     emit: dict | None = None) -> dict[str, int]:
    """Depth of every smoothing ``fifo`` (in front of a linear stage on an
    image): the beats that must wait so that the linear stage, folded to
    ``service[name]`` clocks per beat, keeps the network's *period* (clocks
    per inference) although its input arrives in bursts.

    A sliding window emits nothing on the padding border and on the rows
    and columns a stride skips, then emits a row of windows as fast as the
    border is generated; a folded stage behind it idles in the gaps unless
    windows wait for it.  :func:`_frame_period` follows the chain beat by
    beat (producer at its peak rate, see :func:`_peak_period`); the depth is
    the smallest that keeps the period.

    While the pad emits a run of border beats (a causal or dilated 1-D
    convolution: ``(kernel - 1) · dilation`` of them at the start of every
    sequence), the chain takes nothing from its producer; a producer that is
    itself the bottleneck stalls and never makes the time up.  The *border*
    FIFO in front of the pad lets it keep going: its depth (also returned)
    is the smallest that keeps the period, and the smoothing FIFO behind
    the window then holds the windows that wait meanwhile.

    *emit* (from :func:`schedule`): when the producer's beats come later than
    its network input allows (it waits for folded stages, joins or an
    upsampling before it), the chain is fed at those times."""
    by_name = {n.name: n for n in ir.nodes}
    net = None
    out: dict[str, int] = {}
    for node in ir.nodes:
        if node.op_type == "fifo" and "border" in node.attrs:
            out.setdefault(node.name, 0)
        if node.op_type != "fifo" or "feeds" not in node.attrs:
            continue
        c = float(service.get(node.attrs["feeds"], 1))
        producer, need, dense, frame, border = _local_chain(ir, node)
        if c <= 1 or len(need) <= 1:
            out[node.name] = 0
            continue
        net = net if net is not None else network_need(ir)
        ready = np.maximum(net[producer], 0).astype(float)
        if emit is not None and producer in emit:
            frames = len(emit[producer]) // frame
            last = emit[producer][(frames - 1) * frame:] - (frames - 1) * period
            ready = np.maximum(ready, last)
        p = _peak_period(by_name, producer, service)
        if producer in by_name:          # nor faster than its average rate: what comes before
            p = max(p, period / frame)   # it has no slack to make up for a stall
        key = (hash(need.tobytes()), hash(dense.tobytes()), hash(ready.tobytes()), p, c, period,
               border is not None)
        if key not in _SMOOTH_CACHE:
            def fp(depth, b):
                return _frame_period(need, dense, ready, p, c, depth, period, border=b)

            def smallest(ok, hi):
                lo = 0
                while lo < hi:
                    mid = (lo + hi) // 2
                    if ok(mid):
                        hi = mid
                    else:
                        lo = mid + 1
                return lo

            b_hi = frame if border is not None else 0
            goal = max(period, fp(len(need), b_hi)) * (1 + 1e-6) + 1
            b = smallest(lambda v: fp(len(need), v) <= goal, b_hi)
            depth = smallest(lambda v: fp(v, b) <= goal, len(need))
            if len(_SMOOTH_CACHE) > 4096:
                _SMOOTH_CACHE.clear()
            _SMOOTH_CACHE[key] = (depth, b)
        depth, b = _SMOOTH_CACHE[key]
        out[node.name] = depth
        if border is not None:
            out[border] = max(out.get(border, 0), b)
    return out


_SMOOTH_CACHE: dict = {}


#: Stages that take an input beat only when they emit the output beat that
#: first needs it, and emit beats of their own in between (a padding border,
#: the replayed rows of an upsampling, the pixels of a vector); joins, which
#: take one beat from every input at once.
_EMIT_TAKES = ("pad", "upsample", "unflatten") + JOIN_OPS


def schedule(ir: IRGraph, service: dict[str, float], period: float, frames: int = 3):
    """Beat-level schedule of the whole graph when no stage is ever held up
    by the next one (every FIFO deep enough): ``(emit, take)``.

    ``emit[name][b]`` is the clock at which stage *name* emits beat ``b``
    (*frames* inferences one after another), ``take[(name, k)][b]`` the clock
    at which it takes beat ``b`` of its input ``k``.  The network input
    arrives one beat per clock from the start of every inference (every
    *period* clocks); a linear stage starts a
    beat once its input beat is there and the previous one is done
    (``service[name]`` clocks per beat), every other stage emits at most one
    beat per clock."""
    n_in = ir.in_pixels
    emit = {"__input__": np.concatenate([f * period + np.arange(n_in, dtype=float) for f in range(frames)])}
    take: dict = {}
    for node in ir.nodes:
        local = stage_need(node)
        n_src = node.in_pixels
        need = np.concatenate([np.where(local >= 0, local + f * n_src, -1) for f in range(frames)])
        srcs = [emit[s] for s in node.input_names]
        e = np.empty(len(need))
        prev = -np.inf
        if node.op_type == "attention":
            from digitalify.operators.transformer import AttentionOperator
            beats, offs, _ = AttentionOperator().schedule(node)      # two banks
            avail = srcs[0]
            start = np.empty(len(avail))
            ends: list[float] = []
            for f in range(len(avail) // beats):
                for b in range(beats):
                    j = f * beats + b
                    start[j] = max(avail[j], start[j - 1] + 1 if j else -np.inf,
                                   ends[f - 2] + 1 if f >= 2 and b == 0 else -np.inf)
                d = max(start[f * beats + beats - 1] + 1, ends[-1] + 1 if ends else -np.inf)
                e[f * beats:(f + 1) * beats] = d + np.asarray(offs, dtype=float) + 1
                ends.append(d + offs[-1])
            take[(node.name, 0)] = start
        elif node.op_type in ("linear", "lstm", "layernorm"):
            c = float(service.get(node.name, 1))
            avail = srcs[0][need]
            start = np.empty(len(need))
            for j in range(len(need)):
                prev = start[j] = max(avail[j], prev + c)
            e = start + c
            take[(node.name, 0)] = start
        elif node.op_type in _EMIT_TAKES:
            avail = np.max([s[np.maximum(need, 0)] for s in srcs], axis=0)
            took = np.full(n_src * frames, np.inf)
            last = -1
            for j in range(len(need)):
                t = prev + 1
                if need[j] > last:                   # the first output beat that needs this input beat
                    t = max(t, avail[j] + 1)
                    took[last + 1:need[j] + 1] = t - 1
                    last = need[j]
                prev = e[j] = t
            for k in range(len(srcs)):
                take[(node.name, k)] = took
        else:                                        # streaming: takes every beat as it comes
            a = srcs[0]
            took = np.empty(len(a))
            for i in range(len(a)):
                prev = took[i] = max(a[i], prev + 1)
            take[(node.name, 0)] = took
            prev = -np.inf
            for j in range(len(need)):
                prev = e[j] = max(prev + 1, took[need[j]] + 1 if need[j] >= 0 else -np.inf)
        emit[node.name] = e
    return emit, take


def scheduled_depths(ir: IRGraph, service: dict[str, float], period: float,
                     emit_take=None) -> dict[str, int]:
    """Depth of the join FIFOs and of the border FIFOs in front of an
    ``upsample`` from :func:`schedule`: the beats that have entered the FIFO
    and that its consumer has not taken yet, at most.  Unlike
    :func:`fifo_depths`, the branches lag behind by the time their folded
    stages take, not only by their latency."""
    emit, take = emit_take or schedule(ir, service, period)
    by_name = {n.name: n for n in ir.nodes}
    out: dict[str, int] = {}
    for node in ir.nodes:
        for k, src in enumerate(node.input_names):
            f = by_name.get(src)
            if f is None or f.op_type != "fifo":
                continue
            upsample = "border" in f.attrs and node.op_type == "upsample"
            if not ("join" in f.attrs or upsample):
                continue
            t_in, t_out = emit[src], take[(node.name, k)]      # the FIFO itself: one clock later
            held = np.searchsorted(t_in, t_out, side="left") - np.arange(len(t_out))
            depth = int(max(0, held.max()))
            out[src] = max(0, depth - SKID_BEATS) if upsample else depth
    return out


def insert_fifos(ir: IRGraph) -> None:
    """Insert ``fifo`` stages (in place):

    * in front of every join input (attribute ``join``); its ``lag`` is the
      smallest depth that cannot deadlock;
    * in front of every linear stage on an image (attribute ``feeds``,
      ``lag`` 0): a smoothing buffer, used when the stage is folded and its
      input arrives in bursts (:func:`smoothing_depths`);
    * in front of every pad and upsample (attribute ``border``, ``lag`` 0),
      so that the producer keeps going while the pad emits a border or the
      upsample replays a row (same function, :func:`scheduled_depths`).

    The depths are plan knobs; depth 0 removes the FIFO.  Join FIFOs are
    named ``fifo_<k>``, smoothing FIFOs ``smooth_<k>``, border FIFOs
    ``border_<k>``."""
    nodes, count = [], {"fifo": 0, "smooth": 0, "border": 0}

    def fifo(src, shape, dtype, attrs):
        prefix = "fifo" if "join" in attrs else "border" if "border" in attrs else "smooth"
        node = IRNode(f"{prefix}_{count[prefix]}", "fifo", [src], tuple(shape), tuple(shape), dtype, dtype,
                      {"lag": 0, **attrs})
        count[prefix] += 1
        nodes.append(node)
        return node.name

    for node in ir.nodes:
        if node.op_type in JOIN_OPS:
            node.input_names = [fifo(src, node.input_shapes[i], node.input_dtypes[i], {"join": node.name})
                                for i, src in enumerate(node.input_names)]
        elif node.op_type == "linear" and node.in_pixels > 1:
            node.input_names = [fifo(node.input_names[0], node.input_shape, node.input_dtype,
                                     {"feeds": node.name})]
        elif node.op_type in ("pad", "upsample"):
            node.input_names = [fifo(node.input_names[0], node.input_shape, node.input_dtype,
                                     {"border": node.name})]
        nodes.append(node)
    ir.nodes = nodes
    for name, depth in fifo_depths(ir).items():
        ir.get_node(name).attrs["lag"] = depth
