"""
Resource model: LUT, FF, DSP and BRAM of every stage, before synthesis.

Each stage is described by a few structural quantities computed from the IR
and the plan's knobs (:func:`stage_features`): bits of constant products and
adder-tree terms, variable multipliers, weight-ROM size, line buffers,
registered bits of every pipeline register, ...  LUTs and FFs are a linear
combination of them, with coefficients fitted on Vivado's per-stage
utilisation of real syntheses (:mod:`digitalify.calibration`, :func:`fit`);
DSPs and block RAMs follow the inference rules observed in those syntheses:

* a product of two variables goes to DSP blocks when the product of the
  operand widths exceeds ``dsp_min_product`` (constant products, as in fully
  parallel stages, stay in LUTs); blocks per product from the unsigned
  operand widths and the device's DSP multiplier;
* a line buffer of at least ``bram_min_bits`` goes to block RAM (with
  several line buffers, only the one read through the window register
  does; the others are LUTRAM); the line buffer of an upsampling stays in
  LUTRAM; weight ROMs stay in LUTs;
* a branch FIFO uses block RAM or LUTRAM by :func:`fifo_in_bram`, which the
  generator imposes with ``ram_style``.

>>> from digitalify.cost import estimate_resources
>>> est = estimate_resources(ir, plan)
>>> est["total"]          # {"luts": ..., "ffs": ..., "dsps": ..., "brams": ...}

One model per device family is shipped in ``digitalify/cost_models``; a
family without its own calibration uses the closest one (LUT6 fabric in all
of them) and says so in ``model.source``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from digitalify.device import Device, get_device

RESOURCES = ("luts", "ffs", "dsps", "brams")
MODELS_DIR = Path(__file__).resolve().parent / "cost_models"

#: RAMB18 aspect ratios (depth, width); a RAMB36 is two of them.
_RAMB18 = ((16384, 1), (8192, 2), (4096, 4), (2048, 9), (1024, 18), (512, 36))


# ---------------------------------------------------------------------------
# Structural features
# ---------------------------------------------------------------------------

def csd_digits(v: int) -> int:
    """Non-zero digits of *v* in canonical signed-digit form: the shift-add
    terms of a product by the constant *v*."""
    v, n = abs(int(v)), 0
    while v:
        if v & 1:
            n += 1
            v = (v + 1) >> 1 if v & 2 else v >> 1      # ...11 -> -1 then carry; ...01 -> +1
        else:
            v >>= 1
    return n


def bram_tiles(depth: int, width: int) -> float:
    """36 Kb block RAM tiles for a depth x width memory (RAMB18 = 0.5)."""
    best = min(math.ceil(depth / d) * math.ceil(width / w) for d, w in _RAMB18)
    return best / 2


#: RAMB36 aspect ratios (depth, width), simple dual port up to 72 bits.
_RAMB36 = ((32768, 1), (16384, 2), (8192, 4), (4096, 9), (2048, 18), (1024, 36), (512, 72))


def rom_tiles(depth: int, width: int) -> float:
    """36 Kb tiles of a block-RAM ROM: Vivado does not split a ROM's depth
    over several primitives when one aspect ratio holds it whole; it takes
    the cheapest RAMB18 (0.5) or RAMB36 shape that does."""
    if width <= 0:
        return 0.0
    whole = ([math.ceil(width / w) * 0.5 for d, w in _RAMB18 if d >= depth]
             + [math.ceil(width / w) * 1.0 for d, w in _RAMB36 if d >= depth])
    return min(whole) if whole else bram_tiles(depth, width)


def rom_words(W, pe: int, simd: int) -> np.ndarray:
    """The weight-ROM words of a folded stage: word ``nf * SF + sf`` holds
    ``W[nf*PE + pe][sf*SIMD + simd]`` for every ``(pe, simd)``."""
    out_f, in_f = W.shape
    nf, sf = out_f // pe, in_f // simd
    return np.asarray(W).reshape(nf, pe, sf, simd).transpose(0, 2, 1, 3).reshape(nf * sf, pe * simd)


_ROM_WIDTH: dict = {}


def rom_bits(W, pe: int, simd: int, wb: int) -> int:
    """Bit columns of a folded stage's ROM that synthesis keeps: constant
    columns become logic constants and identical columns are shared, so
    only the distinct varying ones are stored (block-sparse depthwise
    matrices and shallow ROMs have many of the others)."""
    key = (W.shape, hash(np.asarray(W).tobytes()), pe, simd, wb)
    if key not in _ROM_WIDTH:
        words = rom_words(W, pe, simd).astype(np.int64)
        bits = ((words[..., None] >> np.arange(wb)) & 1).reshape(words.shape[0], -1)
        varying = bits[:, (bits != bits[0]).any(axis=0)]
        if len(_ROM_WIDTH) > 4096:
            _ROM_WIDTH.clear()
        _ROM_WIDTH[key] = int(np.unique(varying, axis=1).shape[1]) if varying.size else 0
    return _ROM_WIDTH[key]


def lut_rom(depth: int, width: int) -> float:
    """LUT6 count of a depth x width memory in distributed logic / LUTRAM."""
    return width * math.ceil(depth / 64) * (1 + (depth > 64) * 0.25)


@dataclass
class Rules:
    """Inference thresholds of the synthesis tool (chosen on the calibration data)."""
    dsp_min_product: int = 64       # variable a x b product -> DSP when a * b exceeds this
    bram_min_bits: int = 640        # line buffer -> block RAM from this size


def lutram(depth: int, width: int) -> float:
    """LUTs of a simple dual-port LUTRAM (one LUT per bit up to 16 words,
    then a RAM32/64 pair per bit)."""
    return width * (1 if depth <= 16 else 2 * math.ceil(depth / 64))


def fifo_lutram(depth: int, width: int) -> float:
    """LUTs of a FIFO memory in LUTRAM: one write and one read port map to
    RAM32M primitives, 6 bits x 32 words per 4 LUTs (measured: 0.67 LUT per
    bit per 32 words, a little less beyond 64 words)."""
    return width * (2 / 3) * math.ceil(depth / 32)


def fifo_in_bram(depth: int, width: int) -> bool:
    """Memory of a branch FIFO: block RAM when it is deeper than one LUTRAM
    (64 words) and holds at least half a RAMB18, LUTRAM otherwise.  The
    generator forces the choice with ``ram_style``, so the model matches."""
    return depth > 64 and depth * width >= 9216


def _is_dsp(a: int, b: int, rules: Rules) -> bool:
    return min(a, b) > 2 and a * b > rules.dsp_min_product


def stage_features(node, plan=None, device=None, rules: Rules | None = None) -> dict[str, float]:
    """Structural quantities of one stage (keys are model feature names;
    ``dsps`` and ``brams`` are the counts from the inference rules)."""
    from digitalify.operators.registry import OPERATOR_REGISTRY

    rules = rules or Rules()
    dev = get_device(device if device is not None else (plan.device if plan else None))
    op = node.op_type
    fold = plan.fold_of(node.name) if plan is not None else None
    pipe = plan.pipeline_of(node.name) if plan is not None else None
    handler = OPERATOR_REGISTRY[op](pipe, fold, dev, plan.memory_of(node.name) if plan is not None else None)
    xb, yb = node.input_dtype.bits, node.output_dtype.bits
    out_bits = node.out_features * yb
    f = {f"is_{op}": 1.0, "skid_bits": float(out_bits), "dsps": 0.0, "brams": 0.0}

    if op == "linear":
        f.update(_linear_features(node, handler, dev, rules))
    elif op == "lstm":
        from digitalify.operators.recurrent import gate_node
        a = node.attrs
        f.update(_linear_features(gate_node(node), handler._gates(node), dev, rules))
        hid = int(a["hidden"])
        gb, cb, tb = a["gate_dtype"].bits + 1, a["cell_dtype"].bits + 1, a["tanh_dtype"].bits + 1
        yb = node.output_dtype.bits
        prods = ((gb, cb), (gb, gb), (gb, tb))                               # f·c, i·g, o·tanh(c)
        f["dsps"] += hid * sum(_dsp_blocks(p, q, dev) for p, q in prods if _is_dsp(p, q, rules))
        f["cell_mul_bits"] = float(hid * sum(p * q for p, q in prods if not _is_dsp(p, q, rules)))
        f["cell_reg_bits"] = float(hid * (4 * gb + 2 * cb + (gb + cb) + 2 * gb + (gb + tb) + yb))
        tables = hid * lut_rom(len(a["tanh_table"]), tb - 1)                 # tanh(c), one per unit
        if a.get("gate_mode") == "requant":                                  # gate code tables
            tables += len(a["gates"]) * hid * lut_rom(np.asarray(a["gate_tables"]).shape[1], gb - 1)
        f["table_lut"] = f.get("table_lut", 0.0) + tables
        # per unit: rq(f·c), rq(i·g) and their saturating sum, rq(o·tanh(c)): adders, rounding, clipping
        f["cell_logic_bits"] = float(hid * (2 * (gb + cb) + 2 * cb + (gb + tb) + yb))
    elif op == "attention":
        f.update(_attention_features(node, handler, dev, rules))
    elif op == "layernorm":
        f.update(_layernorm_features(node, handler, dev, rules))
    elif op == "swg":
        kh, kw = node.attrs["kernel"]
        dh, dw = node.attrs.get("dilation", (1, 1))
        h, w, ch = node.input_shape
        pix = ch * xb
        n_lb = (kh - 1) * dh                     # rows the dilated window spans
        to_bram = n_lb >= 1 and w * pix >= rules.bram_min_bits
        f["brams"] = bram_tiles(w, pix) if to_bram else 0.0
        f["lb_lut"] = (n_lb - to_bram) * lutram(w, pix)
        f["lb_bits"] = float(n_lb * w * pix)
        f["win_bits"] = float(kh * kw * pix)                     # window registers read as taps
        if dw > 1:                                               # the columns between taps: a delay
            f["win_delay_bits"] = float(kh * (kw - 1) * (dw - 1) * pix)   # line (shift registers)
    elif op == "crop":
        f["crop_bits"] = float(node.in_features * xb)
    elif op == "pool":
        k = int(node.attrs["window"])
        ch = node.out_features
        f["pool_bits"] = float((k - 1) * ch * xb)
        f["reg_bits"] = float(out_bits + ("pool" in handler.pipeline) * math.ceil(k / 2) * ch * xb)
    elif op == "global_pool":
        f["gp_bits"] = float(node.out_features * (xb + math.ceil(math.log2(max(2, node.in_pixels)))))
    elif op == "flatten":
        f["buf_bits"] = float((node.in_pixels - 1) * node.in_features * xb)
    elif op == "unflatten":
        f["unflat_bits"] = float((node.out_pixels - 1) * node.out_features * xb)
    elif op == "upsample":
        sh, sw = node.attrs["scale"]
        mode = node.attrs["mode"]
        _, w, _ = node.input_shape
        in_bits = node.in_features * xb
        if mode != "zeros":
            lb = in_bits - (sw * node.out_features * xb if mode == "shuffle" else 0)   # rows dy > 0
            if sh > 1:                       # one input row; Vivado keeps it in LUTRAM
                f["lb_lut"] = lutram(w, lb)
                f["lb_bits"] = float(w * lb)
            f["up_bits"] = float((sw > 1) * in_bits + (mode == "shuffle") * in_bits)   # hold + slice mux
        else:
            f["up_bits"] = float(out_bits)
    elif op == "pad":
        f["mux_bits"] = float(node.in_features * xb)
    elif op == "lut":
        f["table_lut"] = float(node.in_features * lut_rom(2 ** xb, yb))
    elif op in ("relu", "requant"):
        f["elem_bits"] = float(node.in_features * xb)
        if op == "requant":
            # a dense constant factor (3 or more CSD digits, e.g. the 1/255 of a
            # softmax scale) on a wide input: Vivado uses a DSP block per channel
            mults = [int(m) for m in node.attrs["multiplier"]]
            mb = max(m.bit_length() for m in mults) + 1
            if max(csd_digits(m) for m in mults) >= 3 and _is_dsp(xb + 1, mb, rules):
                f["dsps"] = float(node.in_features * _dsp_blocks(xb + 1, mb, dev))
    elif op == "add":
        f.update(_add_features(node))
    elif op == "concat":
        f["reg_bits"] = float(out_bits)
    elif op == "fifo":
        depth = int(plan.nodes[node.name]["depth"]) if plan is not None and node.name in plan.nodes \
            else int(node.attrs.get("depth", node.attrs.get("lag", 0)))
        if depth <= 0:                                   # wired through: no hardware
            return {"dsps": 0.0, "brams": 0.0}
        f["skid_bits"] = 0.0                             # no skid buffer: its own output register
        f["reg_bits"] = float(out_bits)
        f["fifo_ctrl"] = float(3 * math.ceil(math.log2(depth + 1)))
        if fifo_in_bram(depth, out_bits):
            f["brams"] = bram_tiles(depth, out_bits)
        else:
            f["fifo_lut"] = fifo_lutram(depth, out_bits)
    return f


def _products(prods, dev: Device, rules: Rules) -> tuple[float, float]:
    """(DSP blocks, bits of LUT multipliers) of variable a x b products,
    given as (a, b, count)."""
    dsps = sum(n * _dsp_blocks(a, b, dev) for a, b, n in prods if _is_dsp(a, b, rules))
    luts = sum(n * a * b for a, b, n in prods if not _is_dsp(a, b, rules))
    return float(dsps), float(luts)


def _attention_features(node, handler, dev: Device, rules: Rules) -> dict[str, float]:
    """The attention stage: two banks of Q, K, V beats, a row of scores and
    of exponentials, the exp tables, dh products for Q·K and for P·V, the
    exp and probability products, the divider."""
    from digitalify.operators.transformer import _bits
    a = node.attrs
    t_len, dh = int(a["tokens"]), int(a["head_dim"])
    zb = node.input_dtype.bits + 1
    ew = int(a["exp_frac"]) + 1
    qb = handler._quotient_bits(a)
    sw = ew + _bits(t_len)
    sb = a["score_dtype"].bits
    pb = _bits(a["p_max"]) + 2
    acc_b = node.output_dtype.bits + 1
    d_out = int(a["heads"]) * dh
    dsps, mul = _products([(zb, zb, dh), (pb, zb, dh), (ew, ew, len(a["exp_tables"]) > 1), (ew, qb, 1)],
                          dev, rules)
    return {
        "dsps": dsps,
        "att_mem_bits": float(2 * t_len * node.in_features * (zb - 1)),
        "att_row_bits": float(t_len * (sb + ew)),
        "table_lut": float(sum(lut_rom(len(tab), ew) for tab in a["exp_tables"])),
        "att_mul_bits": mul,
        "att_reg_bits": float((d_out + dh) * acc_b + sb + 2 * ew + 2 * sw + qb + ew + qb),
        "att_logic_bits": float(2 * sw + ew + qb + _bits(a["score_dtype"].max - a["score_dtype"].min)
                                + dh * acc_b),
    }


def _layernorm_features(node, handler, dev: Device, rules: Rules) -> dict[str, float]:
    """The layernorm stage: the beat, Σx and Σx², the radicand, the
    square-root and division registers, the gain / offset ROM, four
    products (x², (Σx)², u·r, A·z)."""
    w = handler._widths(node)
    n = w["n"]
    xb = node.input_dtype.bits + 1
    dsps, mul = _products([(xb, xb, 1), (w["sx_b"], w["sx_b"], 1), (w["u_b"], w["qb"] + 1, 1),
                           (w["a_b"], w["z_b"], 1)], dev, rules)
    return {
        "dsps": dsps,
        "ln_mul_bits": mul,
        "ln_reg_bits": float(n * xb + w["sx_b"] + w["sq_b"] + 2 * w["root_b"] + 2 * (w["root_b"] + 2)
                             + w["qb"] + w["z_b"] + node.out_features * node.output_dtype.bits),
        "ln_logic_bits": float(2 * (w["root_b"] + 2) + w["qb"] + w["a_b"] + w["z_b"] + n * xb),
        "table_lut": float(lut_rom(n, w["a_b"] + w["b_b"])),
    }


def _add_features(node) -> dict[str, float]:
    a = node.attrs
    mult = np.asarray(a["mult"], dtype=np.int64)
    aw = a["acc_dtype"].bits
    c = node.out_features
    # shift-add terms per channel: one per non-zero CSD digit of each factor
    terms = sum(csd_digits(int(m)) for m in mult.reshape(-1))
    f = {"add_bits": float((terms - c) * aw), "reg_bits": float(c * node.output_dtype.bits)}
    rq = a.get("requant")
    if rq is not None:
        mults = [int(m) for m in rq["multiplier"]]
        mb = max(m.bit_length() for m in mults) + 1
        pw = max(aw + mb, max(int(v) for v in rq["shift"]) + 2)
        f["rq_bits"] = float(c * pw)
        f["rq_cmul_bits"] = float(sum(csd_digits(m) for m in mults) * aw)
    return f


def _linear_features(node, handler, dev: Device, rules: Rules) -> dict[str, float]:
    a = node.attrs
    W = np.asarray(a["weight"])
    out_f, in_f = W.shape
    xb, wb, yb = node.input_dtype.bits, a["weight_dtype"].bits, node.output_dtype.bits
    sb, ab = a["sum_dtype"].bits, a["acc_dtype"].bits
    pe, simd = handler.fold(node)
    folded = (pe, simd) != (out_f, in_f)
    rq, thr = a.get("requant"), a.get("thresholds")
    pipe = handler.pipeline
    f: dict[str, float] = {"dsps": 0.0, "brams": 0.0}
    lanes = pe                                   # requantisers / threshold units
    if rq is not None:
        mults = [int(m) for m in rq["multiplier"]]
        mb = max(m.bit_length() for m in mults) + 1
        pw = max(ab + mb, max(int(s) for s in rq["shift"]) + 2)
    if not folded:
        csd, wbits = _weight_digits(W)
        nnz = (W != 0).sum(axis=1)
        f["cmul_terms"] = float(csd.sum())
        terms = float(csd.sum())
        if node.input_dtype.signed:          # sign-extended adders over the full sum width
            f["cmul_signed_bits"] = terms * sb
        else:
            f["cmul_unsigned_bits"] = terms * xb
        f["cmul_area"] = terms * xb * wb
        f["acc_bits"] = float(out_f * ab)
        if "products" in pipe:
            f["reg_bits"] = f.get("reg_bits", 0.0) + float(((W != 0) * (xb + wbits)).sum())
        for level in handler._mac_cuts(in_f):
            if level == 0:
                continue
            f["reg_bits"] = f.get("reg_bits", 0.0) + float(np.ceil(nnz / 2 ** level).sum() * sb)
        if rq is not None:
            f["rq_cmul_bits"] = float(sum(csd_digits(m) for m in mults) * ab)
    else:
        nf, sf = out_f // pe, in_f // simd
        # multiplier lanes whose weights are all zero are removed by synthesis
        active = (W.reshape(nf, pe, sf, simd) != 0).any(axis=(0, 2))
        n_mul = int(active.sum())
        f["vmul_n"] = float(n_mul)
        if _is_dsp(xb, wb, rules):
            f["dsps"] += n_mul * _dsp_blocks(xb, wb, dev)
            f["vmul_dsp"] = float(n_mul)
        else:
            f["vmul_bits"] = float(n_mul * xb * wb)
        f["tree_bits"] = float(np.maximum(active.sum(axis=1) - 1, 0).sum() * sb)
        f["acc_bits"] = float(pe * (sb + ab))                       # accumulators + finalisation
        in_bram = handler.memory(node) == "bram"
        if in_bram:
            f["brams"] += rom_tiles(nf * sf, rom_bits(W, pe, simd, wb))
        else:
            f["rom_lut"] = lut_rom(nf * sf, rom_bits(W, pe, simd, wb))
        f["xreg_bits"] = float(in_f * xb)
        f["rot_bits"] = float(in_f * xb) if sf > 1 else 0.0
        f["outbuf_bits"] = float(out_f * yb)
        f["fold_ctrl"] = float(math.ceil(math.log2(nf * sf + 1)))
        reg = pe * sb                                             # accumulators
        if in_bram:                                               # x slice beside the block RAM's
            reg += 2 * simd * xb                                  # read and output registers
        if "products" in pipe:
            reg += n_mul * (wb + xb)                              # ROM word + x slice (fabric)
        if "products" in pipe:
            reg += n_mul * (xb + wb)                              # products
        for level in handler._mac_cuts(simd):
            if level:
                reg += math.ceil(simd / 2 ** level) * pe * sb
        f["reg_bits"] = float(reg)
        if rq is not None and nf > 1:                             # MULT indexed by the neuron fold
            if _is_dsp(ab, mb, rules):
                f["dsps"] += lanes * _dsp_blocks(ab, mb, dev)
                f["rq_vmul_dsp"] = float(lanes)
            else:
                f["rq_vmul_bits"] = float(lanes * ab * mb)
        elif rq is not None:
            f["rq_cmul_bits"] = float(sum(csd_digits(m) for m in mults[:lanes]) * ab)
    # requantisation / thresholds tail, per lane
    tail = 0
    if rq is not None:
        f["rq_bits"] = float(lanes * pw)
        tail += lanes * (("mult" in pipe) * pw * (1 + handler._extra_product_registers(node))
                         + ("round" in pipe) * (pw + 2))
    if thr is not None:
        n = np.asarray(thr).shape[1]
        f["thr_bits"] = float(lanes * n * ab) * (nf_of(handler, node) if folded else 1)
        tail += lanes * ("mult" in pipe) * (2 ** n.bit_length() - 1)
    tail += lanes * ("acc" in pipe) * ab + out_f * yb               # acc register, output register
    f["reg_bits"] = f.get("reg_bits", 0.0) + float(tail)
    return f


_DIGITS: dict = {}


def _weight_digits(W: np.ndarray):
    """(CSD digits, signed bit width) of every weight (cached per matrix)."""
    key = (W.shape, hash(W.tobytes()))
    if key not in _DIGITS:
        if len(_DIGITS) > 256:
            _DIGITS.clear()
        flat = [int(v) for v in W.ravel()]
        csd = np.array([csd_digits(v) for v in flat], float).reshape(W.shape)
        bits = np.array([abs(v).bit_length() + 1 for v in flat], float).reshape(W.shape)
        _DIGITS[key] = (csd, bits)
    return _DIGITS[key]


def nf_of(handler, node) -> int:
    pe, _ = handler.fold(node)
    return node.attrs["weight"].shape[0] // pe


def _dsp_blocks(a: int, b: int, dev: Device) -> int:
    """DSP blocks for one a x b product of signed widths: the operands are
    split into the unsigned widths of the block's ports (24 x 17 for a 25 x 18
    multiplier), in the cheaper orientation."""
    da, db = (w - 1 for w in dev.dsp)
    a, b = a - 1, b - 1
    return min(math.ceil(a / da) * math.ceil(b / db), math.ceil(b / da) * math.ceil(a / db))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@dataclass
class CostModel:
    """LUT / FF coefficients per feature, DSP / BRAM inference rules, and
    the cross-validated error of the calibration."""

    family: str
    coefficients: dict = field(default_factory=dict)     # {"luts": {feature: c}, "ffs": {...}}
    rules: Rules = field(default_factory=Rules)
    error: dict = field(default_factory=dict)            # {"luts": relative error, ...}
    calibrated_on: str = ""
    source: str = ""

    def stage(self, node, plan, device=None) -> dict:
        f = stage_features(node, plan, device, self.rules)
        out = {r: max(0.0, sum(c * f.get(k, 0.0) for k, c in self.coefficients.get(r, {}).items()))
               for r in ("luts", "ffs")}
        out["dsps"], out["brams"] = f["dsps"], f["brams"]
        return {k: round(v, 1) for k, v in out.items()}

    def to_dict(self) -> dict:
        return {"family": self.family, "coefficients": self.coefficients,
                "rules": vars(self.rules), "error": self.error, "calibrated_on": self.calibrated_on}

    @classmethod
    def from_dict(cls, d: dict, source: str = "") -> CostModel:
        return cls(d["family"], d.get("coefficients", {}), Rules(**d.get("rules", {})),
                   d.get("error", {}), d.get("calibrated_on", ""), source)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)


_CACHE: dict[str, CostModel] = {}
_FALLBACK = {"ultrascale": "7series", "ultrascale_plus": "7series", "versal": "7series"}


def load_model(device=None) -> CostModel:
    """The shipped model for *device*'s family (or the closest calibrated one)."""
    dev = get_device(device)
    fam = dev.family
    if fam in _CACHE:
        return _CACHE[fam]
    for cand in (fam, _FALLBACK.get(fam)):
        path = MODELS_DIR / f"{cand}.json"
        if cand and path.exists():
            with open(path, encoding="utf-8") as fh:
                model = CostModel.from_dict(json.load(fh))
            model.source = (f"calibrated on {model.calibrated_on}" if cand == fam else
                            f"{fam} not calibrated yet: using the {cand} model ({model.calibrated_on})")
            _CACHE[fam] = model
            return model
    model = CostModel(fam, source="no calibrated model")
    _CACHE[fam] = model
    return model


def estimate_resources(ir, plan, model: CostModel | None = None) -> dict:
    """``{"stages": {name: {"luts", "ffs", "dsps", "brams"}}, "total": {...}}``
    for every stage of *ir* built with *plan*."""
    model = model or load_model(plan.device)
    stages = {n.name: model.stage(n, plan) for n in ir.nodes}
    total = {r: round(sum(s[r] for s in stages.values()), 1) for r in RESOURCES}
    return {"stages": stages, "total": total}


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def nnls(A: np.ndarray, b: np.ndarray, iters: int = 500) -> np.ndarray:
    """Non-negative least squares (Lawson-Hanson active set)."""
    m, n = A.shape
    x = np.zeros(n)
    passive = np.zeros(n, bool)
    w = A.T @ (b - A @ x)
    for _ in range(iters):
        if passive.all() or w[~passive].max(initial=0) <= 1e-10 * max(1.0, np.abs(w).max()):
            break
        j = np.argmax(np.where(passive, -np.inf, w))
        passive[j] = True
        while True:
            z = np.zeros(n)
            z[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            if (z[passive] > 0).all():
                x = z
                break
            neg = passive & (z <= 0)
            alpha = np.min(x[neg] / (x[neg] - z[neg]))
            x = x + alpha * (z - x)
            passive &= x > 1e-12
        w = A.T @ (b - A @ x)
    return x


def samples_table(data: dict, rules: Rules | None = None) -> list[dict]:
    """One row per synthesised stage: ``{"run", "case", "stage", "op",
    "features", "measured"}``, rebuilt from the plans in *data*."""
    from digitalify.calibration import build_case
    from digitalify.frontend.qonnx_importer import from_qonnx
    from digitalify.planner import Plan

    rows, models = [], {}
    for s in data["samples"]:
        if "stages" not in s:
            continue
        plan = Plan.from_dict(s["plan"])
        if s["case"] not in models:
            models[s["case"]] = build_case(s["case"])
        ir = from_qonnx(models[s["case"]], thresholds=plan.thresholds_map())
        plan.check(ir)
        for node in ir.nodes:
            meas = s["stages"].get(node.name)
            if meas is None:
                continue
            rows.append({"run": s["run"], "case": s["case"], "stage": node.name, "op": node.op_type,
                         "features": stage_features(node, plan, rules=rules),
                         "measured": {"luts": meas["luts"] or 0, "ffs": meas["flip_flops"] or 0,
                                      "dsps": meas["dsps"] or 0, "brams": meas["brams"] or 0.0}})
    return rows


def _fit_resource(rows, resource: str) -> dict:
    names = sorted({k for r in rows for k in r["features"] if k not in ("dsps", "brams")})
    A = np.array([[r["features"].get(k, 0.0) for k in names] for r in rows])
    b = np.array([r["measured"][resource] for r in rows], float)
    # relative weighting: large stages must not drown small ones
    wgt = 1.0 / np.sqrt(np.maximum(b, 50.0))
    x = nnls(A * wgt[:, None], b * wgt)
    return {k: round(float(c), 4) for k, c in zip(names, x) if c > 0}


def _predict(coef: dict, features: dict) -> float:
    return sum(c * features.get(k, 0.0) for k, c in coef.items())


def fit(data: dict, rules: Rules | None = None) -> CostModel:
    """Fit LUT / FF coefficients on calibration *data* (from
    :func:`digitalify.calibration.collect`) and measure the error of the
    whole-network totals by leaving each network out of the fit in turn."""
    rules = rules or Rules()
    rows = samples_table(data, rules)
    coefs = {r: _fit_resource(rows, r) for r in ("luts", "ffs")}
    model = CostModel(data["family"], coefs, rules,
                      calibrated_on=f"{data['device']}, {len({r['run'] for r in rows})} syntheses, "
                                    f"{len(rows)} stages ({data.get('created', '')})")
    model.error = cross_validate(rows, rules)
    return model


def cross_validate(rows: list[dict], rules: Rules) -> dict:
    """Median and worst relative error of each network's totals, every
    network predicted by a model fitted without it."""
    cases = sorted({r["case"] for r in rows})
    errs = {r: [] for r in RESOURCES}
    for case in cases:
        train = [r for r in rows if r["case"] != case]
        coefs = {r: _fit_resource(train, r) for r in ("luts", "ffs")}
        for run in sorted({r["run"] for r in rows if r["case"] == case}):
            test = [r for r in rows if r["run"] == run]
            for res in RESOURCES:
                meas = sum(r["measured"][res] for r in test)
                pred = sum(_predict(coefs[res], r["features"]) if res in coefs else r["features"][res]
                           for r in test)
                if meas >= (1 if res in ("dsps", "brams") else 100):
                    errs[res].append(abs(pred - meas) / meas)
    return {res: {"median": round(float(np.median(e)), 3), "max": round(float(np.max(e)), 3),
                  "runs": len(e)} for res, e in errs.items() if e}


def calibrate(data, save: bool = True) -> CostModel:
    """Fit a model on calibration *data* (a dict or the path of a file from
    :func:`digitalify.calibration.collect`) and, with *save*, install it as
    the model of that device family (``digitalify/cost_models/<family>.json``)."""
    if not isinstance(data, dict):
        from digitalify.calibration import load
        data = load(data)
    model = fit(data)
    if save:
        model.save(MODELS_DIR / f"{model.family}.json")
        _CACHE.pop(model.family, None)
        for fam, base in _FALLBACK.items():
            if base == model.family:
                _CACHE.pop(fam, None)
    return model
