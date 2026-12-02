"""
VHDL handlers for the transformer stages ``attention`` and ``layernorm``.

Both run a fixed schedule of clocks (no data-dependent timing), so their
rate is exact: see :meth:`AttentionOperator.inference_clocks` and
:meth:`LayerNormOperator.beat_clocks`.  Their arithmetic is the fixed-point
algorithm of ``digitalify.fixedpoint`` (Python's ``softmax_codes`` /
``layernorm_codes`` are the bit-exact specification).

attention
---------
The stage stores the T beats of an inference (the quantised Q, K, V of every
token) in one of two banks (the next inference loads into the other one
meanwhile), then for every query token i and head h:

    SCORE   S[j] = Σ_c q[i,c]·k[j,c] and the running max, one key per clock
    EXP     E[j] = expo(max - S[j]), one table product per clock (K per key),
            and their sum
    DIV     R = N // ΣE, one quotient bit per clock
    PROB    P[j] = clip(R(E[j]·R / 2^(FE+G))), acc[c] += P[j]·v[j,c]: 2 clocks per key
    STORE   the head's dh outputs

and emits token i's output beat after its last head.

layernorm
---------
Per beat (n elements): Σx and Σx² (one element per clock), W = n·Σx² - (Σx)²,
an integer square root and a division (one bit per clock each), then two
clocks per element for z = (u·r) >> ZS and V = A·z + B, rounded and clipped.
"""

from __future__ import annotations

import math

from digitalify.ir.node import IRNode
from digitalify.operators.base import ROUND_UP_CONDITION, VHDLOperator


def _bits(v: int) -> int:
    """Bits of the unsigned value *v* (at least 1)."""
    return max(1, int(v).bit_length())


def _sbits(lo: int, hi: int) -> int:
    """Bits of a signed type holding [lo, hi]."""
    return max(_bits(hi) + 1, _bits(-lo - 1) + 1 if lo < 0 else 1)


def _round_lines(rounding: str, sh: int, indent: str) -> list[str]:
    """Rounding of variable ``p`` shifted right by *sh* into ``q`` (``grd``,
    ``stk`` variables of p's type), as ``shift_round``."""
    if sh == 0:
        return [f"{indent}q := p;"]
    lines = [f"{indent}q   := shift_right(p, {sh});",
             f"{indent}grd := p and shift_left(to_signed(1, p'length), {sh - 1});",
             f"{indent}stk := p and (shift_left(to_signed(1, p'length), {sh - 1}) - 1);"]
    cond = ROUND_UP_CONDITION[rounding]
    if cond:
        lines.append(f"{indent}if {cond} then q := q + 1; end if;")
    return lines


# ---------------------------------------------------------------------------
# attention
# ---------------------------------------------------------------------------

class AttentionOperator(VHDLOperator):
    """Handler for ``attention`` IRNodes."""

    @staticmethod
    def _quotient_bits(a: dict) -> int:
        return max(1, _bits(a["recip_num"]) - a["exp_frac"])

    def row_clocks(self, node: IRNode) -> int:
        """Clocks for one query token and one head."""
        a = node.attrs
        t, k = a["tokens"], len(a["exp_tables"])
        return t + t * k + self._quotient_bits(a) + 2 * t + 1

    def inference_clocks(self, node: IRNode) -> int:
        """Clocks per inference when the stage is the bottleneck: per token H
        rows and the output beat, plus the clock that starts the next bank
        (the T input beats of the next inference load meanwhile)."""
        a = node.attrs
        return a["tokens"] * (a["heads"] * self.row_clocks(node) + 1) + 1

    def node_latency(self, node: IRNode) -> int:
        return self.inference_clocks(node)

    def schedule(self, node: IRNode) -> tuple[int, list[int], int]:
        """``(beats, offsets, banks)``: the stage loads *beats* input beats
        into one of *banks* buffers; the computation on a full bank starts
        the clock after it fills (or after the previous one ends) and sets
        the output register *offsets* clocks after its start; the bank is
        free again after the last offset.  With one bank, beats load only
        while the stage is idle and the offsets count from the last one."""
        a = node.attrs
        step = a["heads"] * self.row_clocks(node) + 1
        return a["tokens"], [(i + 1) * step for i in range(a["tokens"])], 2

    def describe(self, node: IRNode) -> str:
        a = node.attrs
        return (f"{a['heads']} heads x {a['head_dim']}, {a['tokens']} tokens, exp {a['exp_frac']} "
                f"fractional bits ({len(a['exp_tables'])} tables), "
                f"{self.inference_clocks(node)} clocks per inference")

    def core(self, node: IRNode) -> tuple[list[str], str]:
        a = node.attrs
        bl = self.bit_literal
        t_len, heads, dh = int(a["tokens"]), int(a["heads"]), int(a["head_dim"])
        f_in = node.input_shape[2]
        d_out = heads * dh
        it = node.input_dtype
        zb = it.bits
        fe, g = int(a["exp_frac"]), int(a["recip_frac"])
        chunk = int(a["exp_chunk"])
        tables = [[int(v) for v in tab] for tab in a["exp_tables"]]
        n_tab = len(tables)
        ew = fe + 1                                       # E <= 2^FE
        sw = ew + _bits(t_len)                            # Σ E
        qb = self._quotient_bits(a)
        n_val = int(a["recip_num"])
        sb = a["score_dtype"].bits
        s_lo, s_hi = a["score_dtype"].min, a["score_dtype"].max
        db = _bits(s_hi - s_lo)
        pb = _bits(a["p_max"])
        pw = ew + qb
        sh = fe + g
        ob = node.output_dtype.bits
        acc_b = ob + 1
        sum_b = 2 * (zb + 1) + _bits(dh)

        def idx_const(name, values):
            return (f"    constant {name} : idx_t(0 to {len(values) - 1}) := "
                    + self.aggregate([str(int(v)) for v in values]) + ";")

        decl = [
            f"    constant T_LEN : natural := {t_len};",
            f"    constant H     : natural := {heads};",
            f"    constant DH    : natural := {dh};",
            "    type idx_t is array(natural range <>) of natural;",
            idx_const("QI", a["q_index"]),
            idx_const("KI", a["k_index"]),
            idx_const("VI", a["v_index"]),
            idx_const("OI", a["out_index"]),
            f"    type zmem_t is array(0 to 2 * T_LEN - 1) of std_logic_vector({f_in * zb - 1} downto 0);",
            f"    type srow_t is array(0 to T_LEN - 1) of signed({sb - 1} downto 0);",
            f"    type erow_t is array(0 to T_LEN - 1) of unsigned({ew - 1} downto 0);",
            f"    type acc_t  is array(0 to DH - 1) of signed({acc_b - 1} downto 0);",
            f"    type obuf_t is array(0 to {d_out - 1}) of signed({acc_b - 1} downto 0);",
        ]
        for k, tab in enumerate(tables):
            decl.append(f"    type tab{k}_t is array(0 to {len(tab) - 1}) of unsigned({ew - 1} downto 0);")
            decl.append(f"    constant TAB{k} : tab{k}_t := " + self.aggregate([bl(v, ew) for v in tab]) + ";")
        decl += [
            f"    constant CUT   : unsigned({db} downto 0) := {bl(min(int(a['exp_cut']), (1 << db)), db + 1)};",
            f"    constant HALF  : unsigned({2 * ew - 1} downto 0) := {bl(1 << (fe - 1), 2 * ew)};",
            f"    constant NLOW  : unsigned({qb - 1} downto 0) := {bl(n_val & ((1 << qb) - 1), qb)};",
            f"    constant RTOP  : unsigned({sw} downto 0) := {bl(n_val >> qb, sw + 1)};",
            "    signal zmem  : zmem_t;",
            "    signal srow  : srow_t;",
            "    signal erow  : erow_t;",
            "    signal acc   : acc_t;",
            "    signal obuf  : obuf_t;",
            f"    signal mx    : signed({sb - 1} downto 0);",
            f"    signal ereg  : unsigned({ew - 1} downto 0);",
            f"    signal esum  : unsigned({sw - 1} downto 0);",
            f"    signal drm   : unsigned({sw} downto 0);",
            f"    signal rq    : unsigned({qb - 1} downto 0);",
            f"    signal pr    : unsigned({pw - 1} downto 0);",
            "    signal phase : natural range 0 to 6 := 0;     -- wait, score, exp, div, prob, store, emit",
            "    signal lb, cb : natural range 0 to 1 := 0;    -- bank being loaded / computed",
            "    signal full  : std_logic_vector(0 to 1) := \"00\";",
            "    signal ti, i, j : natural range 0 to T_LEN - 1 := 0;",
            "    signal hd    : natural range 0 to H - 1 := 0;",
            f"    signal k     : natural range 0 to {max(n_tab, 2) - 1} := 0;",
            f"    signal bi    : natural range 0 to {qb - 1} := 0;",
            "    signal sub   : std_logic := '0';",
            "    -- element f of a stored beat, as a signed value one bit wider",
            f"    function zv(w : std_logic_vector; f : natural) return signed is",
            "    begin",
            (f"        return resize(signed(w((f + 1) * {zb} - 1 downto f * {zb})), {zb + 1});" if it.signed else
             f"        return signed('0' & w((f + 1) * {zb} - 1 downto f * {zb}));"),
            "    end function zv;",
        ]

        # EXP: one table product per clock
        exp_cases = []
        for k, tab in enumerate(tables):
            idx = (f"to_integer(resize(shift_right(dd, {k * chunk}), {chunk}))" if k * chunk < db + 1
                   else "0")
            if k == 0:
                val = "TAB0(ix)"
            else:
                val = f"resize(shift_right(ereg * TAB{k}(ix) + HALF, {fe}), {ew})"
            exp_cases += [f"                    when {k} =>",
                          f"                        ix := {idx};",
                          f"                        if ix > {len(tab) - 1} then ix := 0; end if;",
                          f"                        ev := {val};"]

        out_pack = "\n".join(
            f"                    {self.element('core_data', str(f), ob)} <= "
            f"std_logic_vector(obuf(OI({f}))({ob - 1} downto 0));" for f in range(d_out))
        rnd = _round_lines(a["p_rounding"], sh, "                        ")
        body = (
            "    in_ready <= '1' when full(lb) = '0' and ce = '1' else '0';\n\n"
            "    run : process(clk)\n"
            f"        variable sc   : signed({sum_b - 1} downto 0);\n"
            f"        variable ds   : signed({max(db + 2, sb + 1) - 1} downto 0);\n"
            f"        variable dd   : unsigned({db} downto 0);\n"
            f"        variable ev   : unsigned({ew - 1} downto 0);\n"
            "        variable ix   : natural;\n"
            f"        variable tr   : unsigned({sw} downto 0);\n"
            f"        variable p, q, grd, stk : signed({pw} downto 0);\n"
            f"        variable code : signed({pb + 1} downto 0);\n"
            f"        variable av   : signed({acc_b - 1} downto 0);\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                phase <= 0;\n"
            "                ti <= 0; lb <= 0; cb <= 0;\n"
            "                full <= \"00\";\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                -- loader: the T beats of the next inference go to the other bank\n"
            "                if full(lb) = '0' and in_valid = '1' then\n"
            "                    zmem(lb * T_LEN + ti) <= in_data;\n"
            "                    if ti = T_LEN - 1 then\n"
            "                        ti <= 0;\n"
            "                        full(lb) <= '1';\n"
            "                        lb <= 1 - lb;\n"
            "                    else\n"
            "                        ti <= ti + 1;\n"
            "                    end if;\n"
            "                end if;\n"
            "                case phase is\n"
            "                when 0 =>                                   -- wait for a full bank\n"
            "                    if full(cb) = '1' then\n"
            "                        i <= 0; hd <= 0; j <= 0;\n"
            "                        phase <= 1;\n"
            "                    end if;\n"
            "                when 1 =>                                   -- scores of query i, head h\n"
            "                    sc := (others => '0');\n"
            "                    for c in 0 to DH - 1 loop\n"
            "                        sc := sc + zv(zmem(cb * T_LEN + i), QI(hd * DH + c))"
            " * zv(zmem(cb * T_LEN + j), KI(hd * DH + c));\n"
            "                    end loop;\n"
            f"                    srow(j) <= resize(sc, {sb});\n"
            f"                    if j = 0 or resize(sc, {sb}) > mx then mx <= resize(sc, {sb}); end if;\n"
            "                    if j = T_LEN - 1 then\n"
            "                        j <= 0; k <= 0; esum <= (others => '0');\n"
            "                        phase <= 2;\n"
            "                    else\n"
            "                        j <= j + 1;\n"
            "                    end if;\n"
            "                when 2 =>                                   -- E[j] = expo(max - S[j])\n"
            "                    ds := resize(mx, ds'length) - resize(srow(j), ds'length);\n"
            f"                    dd := unsigned(ds({db} downto 0));\n"
            "                    case k is\n"
            + "\n".join(exp_cases) + "\n"
            "                    when others => ev := (others => '0');\n"
            "                    end case;\n"
            f"                    if k = {n_tab - 1} then\n"
            "                        if dd >= CUT then ev := (others => '0'); end if;\n"
            "                        erow(j) <= ev;\n"
            "                        esum <= esum + ev;\n"
            "                        k <= 0;\n"
            "                        if j = T_LEN - 1 then\n"
            "                            j <= 0; drm <= RTOP; bi <= " + str(qb - 1) + ";\n"
            "                            phase <= 3;\n"
            "                        else\n"
            "                            j <= j + 1;\n"
            "                        end if;\n"
            "                    else\n"
            "                        ereg <= ev;\n"
            "                        k <= k + 1;\n"
            "                    end if;\n"
            "                when 3 =>                                   -- R = N // ΣE, bit by bit\n"
            "                    tr := shift_left(drm, 1);\n"
            "                    tr(0) := NLOW(bi);\n"
            "                    if tr >= resize(esum, tr'length) then\n"
            "                        drm <= tr - resize(esum, tr'length);\n"
            "                        rq(bi) <= '1';\n"
            "                    else\n"
            "                        drm <= tr;\n"
            "                        rq(bi) <= '0';\n"
            "                    end if;\n"
            "                    if bi = 0 then\n"
            "                        j <= 0; sub <= '0';\n"
            "                        phase <= 4;\n"
            "                    else\n"
            "                        bi <= bi - 1;\n"
            "                    end if;\n"
            "                when 4 =>                                   -- P[j], acc += P[j]·v[j]\n"
            "                    if sub = '0' then\n"
            f"                        pr <= resize(erow(j) * rq, {pw});\n"
            "                        sub <= '1';\n"
            "                    else\n"
            "                        p := signed('0' & pr);\n"
            + "\n".join(rnd) + "\n"
            f"                        if q > {a['p_max']} then code := to_signed({a['p_max']}, code'length);\n"
            f"                        elsif q < {a['p_min']} then code := to_signed({a['p_min']}, code'length);\n"
            "                        else code := resize(q, code'length);\n"
            "                        end if;\n"
            "                        for c in 0 to DH - 1 loop\n"
            "                            av := resize(code * zv(zmem(cb * T_LEN + j), VI(hd * DH + c)), av'length);\n"
            "                            if j = 0 then acc(c) <= av; else acc(c) <= acc(c) + av; end if;\n"
            "                        end loop;\n"
            "                        sub <= '0';\n"
            "                        if j = T_LEN - 1 then\n"
            "                            j <= 0;\n"
            "                            phase <= 5;\n"
            "                        else\n"
            "                            j <= j + 1;\n"
            "                        end if;\n"
            "                    end if;\n"
            "                when 5 =>                                   -- the head's outputs\n"
            "                    for c in 0 to DH - 1 loop\n"
            "                        obuf(hd * DH + c) <= acc(c);\n"
            "                    end loop;\n"
            "                    if hd = H - 1 then\n"
            "                        hd <= 0;\n"
            "                        phase <= 6;\n"
            "                    else\n"
            "                        hd <= hd + 1;\n"
            "                        phase <= 1;\n"
            "                    end if;\n"
            "                when others =>                              -- token i's output beat\n"
            + out_pack + "\n"
            "                    core_valid <= '1';\n"
            "                    if i = T_LEN - 1 then\n"
            "                        i <= 0;\n"
            "                        full(cb) <= '0';\n"
            "                        cb <= 1 - cb;\n"
            "                        phase <= 0;\n"
            "                    else\n"
            "                        i <= i + 1;\n"
            "                        phase <= 1;\n"
            "                    end if;\n"
            "                end case;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process run;\n\n"
        )
        return decl, body


# ---------------------------------------------------------------------------
# layernorm
# ---------------------------------------------------------------------------

class LayerNormOperator(VHDLOperator):
    """Handler for ``layernorm`` IRNodes."""

    @staticmethod
    def _widths(node: IRNode) -> dict:
        a = node.attrs
        n = node.input_shape[2]
        lo, hi = node.input_dtype.min, node.input_dtype.max
        m2 = max(lo * lo, hi * hi)
        w_max = n * n * m2
        x_max = ((w_max << a["var_frac"]) + a["var_eps"]) << (2 * a["sqrt_shift"])
        root_b = (_bits(x_max) + 1) // 2
        qb = a["recip_bits"] + 1
        u_max = n * (hi - lo)
        z_max = ((math.isqrt(n) + 1) << (a["recip_bits"] + 1 - a["z_shift"])) + 1
        gains, offs = [int(v) for v in a["gain"]], [int(v) for v in a["offset"]]
        return {
            "n": n, "sx_b": _sbits(n * min(lo, 0), n * max(hi, 0)), "sq_b": _bits(n * m2),
            "w_b": _bits(w_max) + 1, "x_b": _bits(x_max), "root_b": root_b, "qb": qb,
            "u_b": _sbits(-u_max, u_max), "z_b": _sbits(-z_max, z_max),
            "a_b": _sbits(min(gains + [0]), max(gains + [0])),
            "b_b": _sbits(min(offs + [0]), max(offs + [0])),
        }

    def beat_clocks(self, node: IRNode) -> int:
        """Clocks per input beat: load, n sums, W, the root, the division, 2n outputs."""
        w = self._widths(node)
        return 1 + w["n"] + 1 + w["root_b"] + w["qb"] + 2 * w["n"]

    def node_latency(self, node: IRNode) -> int:
        return self.beat_clocks(node)

    def schedule(self, node: IRNode) -> tuple[int, list[int], int]:
        """See :meth:`AttentionOperator.schedule`: one beat at a time, one bank."""
        return 1, [self.beat_clocks(node) - 1], 1

    def describe(self, node: IRNode) -> str:
        w = self._widths(node)
        return f"{w['n']} elements, {self.beat_clocks(node)} clocks per beat"

    def core(self, node: IRNode) -> tuple[list[str], str]:
        a = node.attrs
        bl = self.bit_literal
        w = self._widths(node)
        n = w["n"]
        it = node.input_dtype
        xb = it.bits
        ob = node.output_dtype.bits
        fv, ks = int(a["var_frac"]), int(a["sqrt_shift"])
        zs = int(a["z_shift"])
        sh = int(a["scale_frac"]) + int(a["recip_bits"]) - zs
        root_b, qb = w["root_b"], w["qb"]
        xsq_b = 2 * root_b
        vb = w["a_b"] + w["z_b"] + 1
        vb = max(vb, w["b_b"]) + 1
        prod_b = w["u_b"] + qb + 1
        decl = [
            f"    constant N_EL : natural := {n};",
            f"    type x_t is array(0 to N_EL - 1) of signed({xb} downto 0);",
            f"    type a_t is array(0 to N_EL - 1) of signed({w['a_b'] - 1} downto 0);",
            f"    type b_t is array(0 to N_EL - 1) of signed({w['b_b'] - 1} downto 0);",
            "    constant GAIN : a_t := " + self.aggregate([bl(int(v), w["a_b"]) for v in a["gain"]]) + ";",
            "    constant OFFS : b_t := " + self.aggregate([bl(int(v), w["b_b"]) for v in a["offset"]]) + ";",
            f"    constant VEPS : unsigned({xsq_b - 1} downto 0) := {bl(int(a['var_eps']) << (2 * ks), xsq_b)};",
            "    signal xr    : x_t;",
            f"    signal sx    : signed({w['sx_b'] - 1} downto 0);",
            f"    signal sq    : unsigned({w['sq_b'] - 1} downto 0);",
            f"    signal xsq   : unsigned({xsq_b - 1} downto 0);     -- the radicand",
            f"    signal srem  : unsigned({root_b + 1} downto 0);",
            f"    signal root  : unsigned({root_b - 1} downto 0);",
            f"    signal drem  : unsigned({root_b} downto 0);",
            f"    signal r     : unsigned({qb - 1} downto 0);",
            f"    signal zt    : signed({w['z_b'] - 1} downto 0);",
            "    signal phase : natural range 0 to 5 := 0;     -- load, sums, W, sqrt, div, out",
            "    signal i     : natural range 0 to N_EL - 1 := 0;",
            f"    signal bi    : natural range 0 to {max(root_b, qb) - 1} := 0;",
            "    signal sub   : std_logic := '0';",
        ]
        load = "\n".join(
            f"                        xr({e}) <= " + (
                f"resize(signed({self.element('in_data', str(e), xb)}), {xb + 1});" if it.signed else
                f"signed('0' & {self.element('in_data', str(e), xb)});") for e in range(n))
        rnd = _round_lines(a["rounding"], sh, "                        ")
        half_root = fv // 2 + ks - 1
        body = (
            "    in_ready <= '1' when phase = 0 and ce = '1' else '0';\n\n"
            "    run : process(clk)\n"
            f"        variable wv   : signed({w['w_b'] + 1} downto 0);\n"
            f"        variable rt   : unsigned({root_b + 1} downto 0);\n"
            f"        variable trial: unsigned({root_b + 1} downto 0);\n"
            f"        variable dt   : unsigned({root_b} downto 0);\n"
            f"        variable u    : signed({w['u_b'] - 1} downto 0);\n"
            f"        variable pz   : signed({prod_b - 1} downto 0);\n"
            f"        variable p, q, grd, stk : signed({vb - 1} downto 0);\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                phase <= 0;\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                case phase is\n"
            "                when 0 =>\n"
            "                    if in_valid = '1' then\n"
            + load + "\n"
            "                        sx <= (others => '0'); sq <= (others => '0'); i <= 0;\n"
            "                        phase <= 1;\n"
            "                    end if;\n"
            "                when 1 =>                                   -- Σx, Σx²\n"
            "                    sx <= sx + resize(xr(i), sx'length);\n"
            "                    sq <= sq + resize(unsigned(abs(xr(i) * xr(i))), sq'length);\n"
            "                    if i = N_EL - 1 then\n"
            "                        i <= 0;\n"
            "                        phase <= 2;\n"
            "                    else\n"
            "                        i <= i + 1;\n"
            "                    end if;\n"
            "                when 2 =>                                   -- W = n·Σx² - (Σx)²\n"
            "                    wv := resize(resize(signed('0' & sq), wv'length) * N_EL, wv'length)"
            " - resize(sx * sx, wv'length);\n"
            f"                    xsq <= shift_left(resize(unsigned(wv), xsq'length), {fv + 2 * ks}) + VEPS;\n"
            "                    srem <= (others => '0'); root <= (others => '0');\n"
            f"                    bi <= {root_b - 1};\n"
            "                    phase <= 3;\n"
            "                when 3 =>                                   -- root = isqrt(radicand)\n"
            "                    rt := shift_left(srem, 2);\n"
            "                    rt(1 downto 0) := xsq(2 * bi + 1 downto 2 * bi);\n"
            "                    trial := shift_left(resize(root, trial'length), 2) + 1;\n"
            "                    if rt >= trial then\n"
            "                        srem <= rt - trial;\n"
            "                        root <= shift_left(root, 1) + 1;\n"
            "                    else\n"
            "                        srem <= rt;\n"
            "                        root <= shift_left(root, 1);\n"
            "                    end if;\n"
            "                    if bi = 0 then\n"
            f"                        drem <= {bl(1 << half_root, root_b + 1)};\n"
            f"                        bi <= {qb - 1};\n"
            "                        phase <= 4;\n"
            "                    else\n"
            "                        bi <= bi - 1;\n"
            "                    end if;\n"
            "                when 4 =>                                   -- r = 2^(RB+FV/2+KS) // root\n"
            "                    dt := shift_left(drem, 1);\n"
            "                    if root /= 0 and dt >= resize(root, dt'length) then\n"
            "                        drem <= dt - resize(root, dt'length);\n"
            "                        r(bi) <= '1';\n"
            "                    else\n"
            "                        drem <= dt;\n"
            "                        r(bi) <= '0';\n"
            "                    end if;\n"
            "                    if bi = 0 then\n"
            "                        i <= 0; sub <= '0';\n"
            "                        phase <= 5;\n"
            "                    else\n"
            "                        bi <= bi - 1;\n"
            "                    end if;\n"
            "                when others =>                              -- outputs\n"
            "                    if sub = '0' then\n"
            "                        u  := resize(resize(xr(i), u'length) * N_EL, u'length) - resize(sx, u'length);\n"
            f"                        pz := resize(u * signed('0' & r), pz'length);\n"
            f"                        zt <= resize(shift_right(pz, {zs}), zt'length);\n"
            "                        sub <= '1';\n"
            "                    else\n"
            "                        p := resize(GAIN(i) * zt, p'length) + resize(OFFS(i), p'length);\n"
            + "\n".join(rnd) + "\n"
            f"                        if q > {a['q_max']} then q := to_signed({a['q_max']}, q'length);\n"
            f"                        elsif q < {a['q_min']} then q := to_signed({a['q_min']}, q'length);\n"
            "                        end if;\n"
            f"                        {self.element('core_data', 'i', ob)} <= std_logic_vector(q({ob - 1} downto 0));\n"
            "                        sub <= '0';\n"
            "                        if i = N_EL - 1 then\n"
            "                            core_valid <= '1';\n"
            "                            phase <= 0;\n"
            "                        else\n"
            "                            i <= i + 1;\n"
            "                        end if;\n"
            "                    end if;\n"
            "                end case;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process run;\n\n"
        )
        return decl, body
