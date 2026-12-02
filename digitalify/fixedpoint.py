"""
Fixed-point algorithms for softmax and layer normalisation.

Neither has an exact integer form (exp and sqrt are irrational), so the
hardware computes the real-valued result with guard bits, sized here so that
its error stays below ``TIE_LSB`` output LSBs.  The output code is then the
correctly rounded one unless the real value lies within ``TIE_LSB`` of a
rounding boundary: about 2·TIE_LSB ≈ 2e-9 of the values in a model with no
special structure.  (float32 has the same ambiguity at about 1e-5 of an LSB,
which is why ``verify`` checks such models against a float64 execution.)

The functions ``softmax_codes`` and ``layernorm_codes`` are the bit-exact
specification of the VHDL; the ``*_params`` functions derive their constants.
All integers are Python ints: some exceed 64 bits.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np

from digitalify.quant import shift_round

#: Largest error of a softmax / layernorm output, in output LSBs, before rounding.
TIE_LSB = Fraction(1, 2 ** 30)

#: Bits of the exponent index per exp table (tables of 2^EXP_CHUNK_BITS entries).
EXP_CHUNK_BITS = 8


def _log2_up(v) -> int:
    """Smallest integer n with 2**n >= v (v > 0)."""
    v = Fraction(v)
    n = math.ceil(math.log2(float(v))) if v > 0 else 0
    while Fraction(2) ** n < v:
        n += 1
    while n > -1000 and Fraction(2) ** (n - 1) >= v:
        n -= 1
    return n


def _exp_neg(x: Fraction, frac_bits: int) -> int:
    """round(exp(-x) · 2^frac_bits), x >= 0, correctly rounded."""
    getcontext().prec = 80
    v = (-(Decimal(x.numerator) / Decimal(x.denominator))).exp() * (Decimal(2) ** frac_bits)
    return int(v.to_integral_value())


# ---------------------------------------------------------------------------
# Softmax
# ---------------------------------------------------------------------------

def softmax_params(sigma: Fraction, d_max: int, t_len: int, p_scale: Fraction) -> dict:
    """Constants of the softmax of a row of *t_len* integer scores S whose
    real values are ``sigma · S``, quantised with scale *p_scale*.

    With ``d = max(S) - S >= 0`` (at most *d_max*):

        E[j]  = expo(d[j]) ≈ exp(-sigma · d[j]) · 2^FE      (E = 2^FE at d = 0)
        R     = N // Σ_j E[j],      N = round(2^(FE+G) / p_scale)
        code  = clip(R_mode(E[j] · R / 2^(FE+G)))

    ``expo`` multiplies one table entry per EXP_CHUNK_BITS-bit chunk of d
    (``exp_tables[k][c] = round(exp(-sigma · c · 2^(k·B)) · 2^FE)``, rounding
    each product back to FE fractional bits) and is 0 from ``exp_cut`` on.

    Error of E·R / 2^(FE+G) against the real value, in output LSBs:
    ``Q·K·(T+2)·2^-FE + 2^-G`` (Q = 1/p_scale, K tables), kept below TIE_LSB.
    """
    sigma, p_scale = Fraction(sigma), Fraction(p_scale)
    q = 1 / p_scale
    g = _log2_up(2 / TIE_LSB)                       # 2^-G <= TIE/2
    fe = 8
    while True:
        # exp(-sigma·d)·2^FE < 1/2 from d_cut on: those terms are 0
        d_cut = math.floor((fe + 1) * math.log(2) / float(sigma)) + 2
        cut = min(d_cut, d_max + 1)
        nbits = max(1, (cut - 1).bit_length())
        b = min(EXP_CHUNK_BITS, nbits)
        k = -(-nbits // b)
        if q * k * (t_len + 2) / Fraction(2) ** fe <= TIE_LSB / 2:
            break
        fe += 1
    tables = []
    for i in range(k):
        n = min(1 << b, ((cut - 1) >> (i * b)) + 1)
        tables.append([_exp_neg(sigma * (c << (i * b)), fe) for c in range(n)])
    return {
        "exp_frac": fe,
        "exp_chunk": b,
        "exp_tables": tables,
        "exp_cut": cut,
        "recip_num": round(q * 2 ** (fe + g)),
        "recip_frac": g,
    }


def expo(d: int, a: dict) -> int:
    """The fixed-point exp(-sigma · d) of :func:`softmax_params`."""
    d = int(d)
    if d >= a["exp_cut"]:
        return 0
    fe, b = a["exp_frac"], a["exp_chunk"]
    mask = (1 << b) - 1
    tables = a["exp_tables"]
    e = tables[0][d & mask]
    for k in range(1, len(tables)):
        e = (e * tables[k][(d >> (k * b)) & mask] + (1 << (fe - 1))) >> fe
    return e


def softmax_codes(scores, a: dict) -> np.ndarray:
    """Softmax codes of integer *scores* (..., T) along the last axis."""
    s = np.asarray(scores, dtype=np.int64)
    d = s.max(axis=-1, keepdims=True) - s
    e = np.vectorize(lambda v: expo(v, a), otypes=[object])(d)
    tot = e.sum(axis=-1, keepdims=True)
    r = np.vectorize(lambda t: a["recip_num"] // t, otypes=[object])(tot)
    sh = a["exp_frac"] + a["recip_frac"]
    mode = a["p_rounding"]
    codes = np.vectorize(lambda v: shift_round(v, sh, mode), otypes=[object])(e * r)
    return np.clip(codes.astype(np.int64), a["p_min"], a["p_max"])


# ---------------------------------------------------------------------------
# Layer normalisation
# ---------------------------------------------------------------------------

def layernorm_params(eps: Fraction, s_x: Fraction, n: int, x_lo: int, x_hi: int,
                     a: list, b: list) -> dict:
    """Constants of ``code[i] = R(a[i] · z[i] + b[i])`` with ``z`` the
    normalised integer vector x (*n* elements in [x_lo, x_hi], real values
    ``s_x · x``) and ``a = gamma / s_y``, ``b = beta / s_y``:

        Sx = Σ x,  Sq = Σ x²,  u[i] = n·x[i] - Sx,  W = n·Sq - Sx²
        z[i] = u[i] / sqrt(W + E),     E = eps · n² / s_x²

    computed as

        Y    = W·2^FV + round(E·2^FV)
        r    = num // isqrt(Y · 2^(2·KS))    (0 when W = 0),  num = 2^(RB + FV/2 + KS)
        z[i] = floor(u[i] · r / 2^ZS)         ≈ z · 2^(RB-ZS),  |z| <= sqrt(n)
        V[i] = A[i] · z[i] + B[i],   A = round(a·2^FA),  B = round(b·2^(FA+RB-ZS))
        code = clip(R_mode(V[i] / 2^(FA+RB-ZS)))

    (W = 0 makes every u[i] = 0.)  r ≈ 2^RB / sqrt(W + E) with relative error
    δ; the error of V / 2^(FA+RB-ZS) is at most
    ``sqrt(n)·(|a|·δ + 2^-(FA+1)) + |a|·2^(ZS-RB) + 2^-(FA+RB-ZS+1)``,
    kept below TIE_LSB.
    """
    eps, s_x = Fraction(eps), Fraction(s_x)
    e_var = eps * n * n / (s_x * s_x)
    a = [Fraction(v) for v in a]
    b = [Fraction(v) for v in b]
    a_max = max(max(abs(v) for v in a), Fraction(1, 2 ** 20))
    sqrt_n = Fraction(math.isqrt(n) + 1)
    fa = _log2_up(sqrt_n * 4 / TIE_LSB)                     # sqrt(n)·2^-(FA+1) <= TIE/8
    delta = TIE_LSB / (4 * a_max * sqrt_n)                  # sqrt(n)·|a|·δ <= TIE/4
    fv = _log2_up(4 / delta)                                # δ1 = 2^-(FV+2)
    fv += fv & 1
    ks = max(0, _log2_up(4 / delta) - fv // 2)              # δ2 = 2^-(FV/2+KS)
    w_max = n * n * max(x_lo * x_lo, x_hi * x_hi)
    rb = _log2_up(Fraction(math.isqrt(int(w_max + e_var) + 1) + 1) * 4 / delta)    # δ3
    zs = max(0, rb - _log2_up(8 * a_max / TIE_LSB))                                # |a|·2^(ZS-RB) <= TIE/8
    return {
        "var_frac": fv,
        "var_eps": round(e_var * 2 ** fv),
        "sqrt_shift": ks,
        "recip_num": 1 << (rb + fv // 2 + ks),
        "recip_bits": rb,
        "z_shift": zs,
        "scale_frac": fa,
        "gain": [round(v * 2 ** fa) for v in a],
        "offset": [round(v * 2 ** (fa + rb - zs)) for v in b],
    }


def layernorm_codes(x, a: dict) -> np.ndarray:
    """Layer-normalised codes of integer vectors *x* (..., n) along the last axis."""
    x = np.asarray(x, dtype=np.int64)
    n = x.shape[-1]
    flat = x.reshape(-1, n)
    out = np.empty(flat.shape, dtype=np.int64)
    zs = a["z_shift"]
    sh = a["scale_frac"] + a["recip_bits"] - zs
    mode = a["rounding"]
    for row in range(flat.shape[0]):
        v = [int(t) for t in flat[row]]
        sx = sum(v)
        w = n * sum(t * t for t in v) - sx * sx
        y = (w << a["var_frac"]) + a["var_eps"]
        r = a["recip_num"] // math.isqrt(y << (2 * a["sqrt_shift"])) if w else 0
        for i, t in enumerate(v):
            code = shift_round(a["gain"][i] * (((n * t - sx) * r) >> zs) + a["offset"][i], sh, mode)
            out[row, i] = min(max(code, a["q_min"]), a["q_max"])
    return out.reshape(x.shape)
