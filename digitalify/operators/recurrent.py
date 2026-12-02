"""
VHDL handler for the ``lstm`` stage (Brevitas ``QuantLSTM``, one layer and
one direction).

Every input beat is one time step ``x_t``; the stage emits ``h_t``.  It
holds the hidden state ``h`` and the cell state ``c`` (cleared at the start
of every sequence of ``T`` steps) and runs one step at a time:

    issue   [x_t, h] goes to the gate unit, a ``linear`` sub-entity
            (``<entity>_gates``) whose threshold activations give the
            quantised sigmoid / tanh of every gate directly;
    wait    for the gate codes i, f, g, o (CIFG: f = Q_ONE - i);
    P1      products f·c and i·g;
    P2      c = clip(rq(f·c) + rq(i·g));
    P3      tanh(c) from a table, product o·tanh(c);
    P4      h = rq(o·tanh(c)), the output beat.

The step is a loop through the gate unit, so the stage accepts one beat per
:meth:`LSTMOperator.step_clocks` clocks; folding the gate unit (``PE``,
``SIMD``) trades multipliers for clocks as in a ``linear`` stage.  ``rq`` is
``clip(R(p · MULT / 2^SHIFT))`` with the rounding mode of the target
quantiser (the factors are exact on every reachable product; see the
importer).  Results are bit-exact with ``digitalify.testing.reference``.
"""

from __future__ import annotations

import numpy as np

from digitalify.ir.node import IRNode
from digitalify.ir.types import IntType
from digitalify.operators.base import ROUND_UP_CONDITION, VHDLOperator
from digitalify.operators.linear import LinearOperator

#: Clocks of a step besides the gate unit and its skid buffer: issue, P1..P4.
STEP_OVERHEAD = 5


def gate_node(node: IRNode) -> IRNode:
    """The ``linear`` node of the gate unit of an ``lstm`` node."""
    a = node.attrs
    rows = a["weight"].shape[0]
    z = z_dtype(node)
    common = {"weight": a["weight"], "bias_exact": True, "weight_dtype": a["weight_dtype"],
              "sum_dtype": a["sum_dtype"], "relu": False}
    if a.get("gate_mode") == "requant":            # accumulator codes; the tables follow
        attrs = {**common, "bias": a["bias"], "bias_frac_bits": a["bias_frac_bits"],
                 "acc_dtype": a["acc_dtype"], "requant": a["requant"]}
        out = a["code_dtype"]
    else:                                          # gate codes by thresholds
        attrs = {**common, "bias": np.zeros(rows, dtype=np.int64), "bias_frac_bits": 0,
                 "acc_dtype": a["sum_dtype"], "requant": None, "thresholds": a["thresholds"],
                 "threshold_base": a["threshold_base"], "rounding": "ROUND"}
        out = a["gate_dtype"]
    return IRNode(
        name=f"{node.name}_gates", op_type="linear", input_names=[node.name],
        input_shape=(1, 1, a["weight"].shape[1]), output_shape=(1, 1, rows),
        input_dtype=z, output_dtype=out, attrs=attrs)


def z_dtype(node: IRNode) -> IntType:
    """Element type of the gate unit's input ``[x, h]``."""
    x, h = node.input_dtype, node.output_dtype
    return IntType.for_range(min(x.min, h.min), max(x.max, h.max))


class LSTMOperator(VHDLOperator):
    """Handler for ``lstm`` IRNodes."""

    def _gates(self, node: IRNode) -> LinearOperator:
        return LinearOperator(self.pipeline, self.folding, self.device, self.memory_choice)

    def fold(self, node: IRNode) -> tuple[int, int]:
        return self._gates(node).fold(gate_node(node))

    def step_clocks(self, node: IRNode) -> int:
        """Clocks per time step: the gate unit's latency (with its skid
        buffer) plus the steps of the cell update."""
        g = gate_node(node)
        return self._gates(node).node_latency(g) + 1 + STEP_OVERHEAD

    def node_latency(self, node: IRNode) -> int:
        return self.step_clocks(node)

    def describe(self, node: IRNode) -> str:
        pe, simd = self.fold(node)
        rows, cols = node.attrs["weight"].shape
        kind = "parallel" if (pe, simd) == (rows, cols) else f"folded PE={pe} SIMD={simd}"
        return (f"{node.attrs['hidden']} hidden units, gate unit {rows}x{cols} {kind}, "
                f"{self.step_clocks(node)} clocks per step")

    # ------------------------------------------------------------------

    @staticmethod
    def _rq_function(name: str, rq: dict, in_bits: int, out_bits: int) -> list[str]:
        m, n = int(rq["multiplier"]), int(rq["shift"])
        mb = m.bit_length() + 1
        pw = in_bits + mb
        bl = VHDLOperator.bit_literal
        lines = [
            f"    -- clip(R(v * {m} / 2^{n})) to [{rq['clip_min']}, {rq['clip_max']}], rounding {rq['rounding']}",
            f"    function {name}(v : signed) return signed is",
            f"        variable p, q, grd, stk : signed({pw - 1} downto 0);",
            "    begin",
            f"        p := resize(v, {in_bits}) * {bl(m, mb)};",
        ]
        if n == 0:
            lines.append("        q := p;")
        else:
            lines += [
                f"        q   := shift_right(p, {n});",
                f"        grd := p and {bl(1 << (n - 1), pw)};",
                f"        stk := p and {bl((1 << (n - 1)) - 1, pw)};",
            ]
            cond = ROUND_UP_CONDITION[rq["rounding"]]
            if cond:
                lines.append(f"        if {cond} then q := q + 1; end if;")
        lines += [
            f"        if q > {bl(rq['clip_max'], pw)} then return {bl(rq['clip_max'], out_bits)};",
            f"        elsif q < {bl(rq['clip_min'], pw)} then return {bl(rq['clip_min'], out_bits)};",
            "        end if;",
            f"        return resize(q, {out_bits});",
            f"    end function {name};",
        ]
        return lines

    def architecture(self, node: IRNode, entity: str) -> str:
        g = gate_node(node)
        sub = entity + "_gates"
        gates_src = self._gates(node).architecture(g, sub)
        return gates_src + "\n" + super().architecture(node, entity).replace("work.SUBENTITY", f"work.{sub}")

    def core(self, node: IRNode) -> tuple[list[str], str]:
        a = node.attrs
        hid = int(a["hidden"])
        _, t_len, c_in = node.input_shape
        g = gate_node(node)
        zt = g.input_dtype
        zb, xb, yb = zt.bits, node.input_dtype.bits, node.output_dtype.bits
        gb = a["gate_dtype"].bits + 1                  # gate codes as signed, one bit more
        cb = a["cell_dtype"].bits + 1
        tb = a["tanh_dtype"].bits + 1
        rows = g.output_shape[2]
        gate_bits = g.output_dtype.bits                  # element of the gate unit's output
        sub = "SUBENTITY"                              # replaced below by the entity name
        gates = list(a["gates"])
        bl = self.bit_literal
        table = [int(v) for v in a["tanh_table"]]

        decl = [
            f"    constant H     : natural := {hid};",
            f"    constant T_LEN : natural := {t_len};",
            f"    type gate_t is array(0 to H - 1) of signed({gb - 1} downto 0);",
            f"    type cell_t is array(0 to H - 1) of signed({cb - 1} downto 0);",
            f"    type p_fc_t is array(0 to H - 1) of signed({gb + cb - 1} downto 0);",
            f"    type p_ig_t is array(0 to H - 1) of signed({2 * gb - 1} downto 0);",
            f"    type p_oh_t is array(0 to H - 1) of signed({gb + tb - 1} downto 0);",
            f"    type hid_t  is array(0 to H - 1) of signed({yb} downto 0);",
            f"    type tanh_t is array(0 to {len(table) - 1}) of signed({tb - 1} downto 0);",
            "    constant TANH : tanh_t := " + self.aggregate([bl(v, tb) for v in table]) + ";",
            f"    constant CELL_LO : integer := {int(a['cell_lo'])};",
            "    signal gi, gf, gg, go : gate_t;",
            "    signal c_reg : cell_t := (others => (others => '0'));",
            "    signal h_reg : hid_t := (others => (others => '0'));",
            "    signal p_fc : p_fc_t;",
            "    signal p_ig : p_ig_t;",
            "    signal p_oh : p_oh_t;",
            "    signal phase : natural range 0 to 5 := 0;      -- idle, wait, P1, P2, P3, P4",
            "    signal t     : natural range 0 to T_LEN - 1 := 0;",
            "    signal g_in_valid, g_in_ready, g_out_valid, g_out_ready : std_logic;",
            f"    signal g_in_data  : std_logic_vector({(c_in + hid) * zb - 1} downto 0);",
            f"    signal g_out_data : std_logic_vector({rows * gate_bits - 1} downto 0);",
        ]
        decl += self._rq_function("rq_fc", a["rq_fc"], gb + cb, cb)
        decl += self._rq_function("rq_ig", a["rq_ig"], 2 * gb, cb)
        decl += self._rq_function("rq_h", a["rq_h"], gb + tb, yb + 1)

        # [x, h] packed in z elements
        def ext(src: str, dtype: IntType, k: str) -> str:
            sl = self.element(src, k, dtype.bits)
            if dtype.signed:
                return f"std_logic_vector(resize(signed({sl}), {zb}))"
            return f"std_logic_vector(resize(unsigned({sl}), {zb}))"

        pack = (
            f"    pack_x : for k in 0 to {c_in - 1} generate\n"
            f"        {self.element('g_in_data', 'k', zb)} <= {ext('in_data', node.input_dtype, 'k')};\n"
            "    end generate pack_x;\n"
            "    pack_h : for k in 0 to H - 1 generate\n"
            f"        g_in_data(({c_in} + k + 1) * {zb} - 1 downto ({c_in} + k) * {zb}) <= "
            f"std_logic_vector(resize(h_reg(k), {zb}));\n"
            "    end generate pack_h;\n\n"
        )

        tables = a.get("gate_tables") if a.get("gate_mode") == "requant" else None

        def code(gate: str, k: str) -> str:
            idx = gates.index(gate)
            if tables is not None:                       # accumulator code -> gate code
                return f"GT{idx}(to_integer(code({idx} * H + {k})) - ACC_LO)"
            return f"resize(code({idx} * H + {k}), {gb})"

        load = [
            "                    for k in 0 to H - 1 loop",
            f"                        gi(k) <= {code('input', 'k')};",
            f"                        gg(k) <= {code('cell', 'k')};",
            f"                        go(k) <= {code('output', 'k')};",
            (f"                        gf(k) <= {bl(int(a['q_one']), gb)} - {code('input', 'k')};" if a["cifg"]
             else f"                        gf(k) <= {code('forget', 'k')};"),
            "                    end loop;",
        ]
        cell_lo, cell_hi = a["rq_fc"]["clip_min"], a["rq_fc"]["clip_max"]
        signed_gates = g.output_dtype.signed
        if tables is not None:
            decl += [f"    type gtab_t is array(0 to {tables.shape[1] - 1}) of signed({gb - 1} downto 0);",
                     f"    constant ACC_LO : integer := {int(a['acc_lo'])};"]
            decl += [f"    constant GT{k} : gtab_t := " + self.aggregate([bl(int(v), gb) for v in row]) + ";"
                     for k, row in enumerate(tables)]
        code_fn = (f"    -- gate code r of the gate unit's output beat\n"
                   f"    impure function code(r : natural) return signed is\n"
                   f"    begin\n"
                   + (f"        return resize(signed(g_out_data((r + 1) * {gate_bits} - 1 downto r * {gate_bits})), {gb});\n"
                      if signed_gates else
                      f"        return resize(signed('0' & g_out_data((r + 1) * {gate_bits} - 1 downto r * {gate_bits})), {gb});\n")
                   + "    end function code;\n")
        body = (
            f"    gates : entity work.{sub}\n"
            "        port map (\n"
            "            clk       => clk,\n"
            "            rst       => rst,\n"
            "            in_valid  => g_in_valid,\n"
            "            in_ready  => g_in_ready,\n"
            "            in_data   => g_in_data,\n"
            "            out_valid => g_out_valid,\n"
            "            out_ready => g_out_ready,\n"
            "            out_data  => g_out_data\n"
            "        );\n\n"
            + pack +
            "    -- issue: x_t goes to the gate unit together with h\n"
            "    g_in_valid  <= in_valid when phase = 0 and ce = '1' else '0';\n"
            "    in_ready    <= g_in_ready when phase = 0 and ce = '1' else '0';\n"
            "    g_out_ready <= '1' when phase = 1 and ce = '1' else '0';\n\n"
            "    step : process(clk)\n"
            f"        variable fc, ig : signed({cb - 1} downto 0);\n"
            f"        variable cs : signed({cb} downto 0);\n"
            f"        variable c_new : signed({cb - 1} downto 0);\n"
            f"        variable hk : signed({yb} downto 0);\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                phase <= 0;\n"
            "                t     <= 0;\n"
            "                c_reg <= (others => (others => '0'));\n"
            "                h_reg <= (others => (others => '0'));\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                case phase is\n"
            "                when 0 =>\n"
            "                    if in_valid = '1' and g_in_ready = '1' then phase <= 1; end if;\n"
            "                when 1 =>\n"
            "                    if g_out_valid = '1' then\n"
            + "\n".join("    " + line for line in load) + "\n"
            "                        phase <= 2;\n"
            "                    end if;\n"
            "                when 2 =>\n"
            "                    for k in 0 to H - 1 loop\n"
            "                        p_fc(k) <= gf(k) * c_reg(k);\n"
            "                        p_ig(k) <= gi(k) * gg(k);\n"
            "                    end loop;\n"
            "                    phase <= 3;\n"
            "                when 3 =>\n"
            "                    for k in 0 to H - 1 loop\n"
            "                        fc := rq_fc(p_fc(k));\n"
            "                        ig := rq_ig(p_ig(k));\n"
            "                        cs := resize(fc, cs'length) + resize(ig, cs'length);\n"
            f"                        if cs > {cell_hi} then c_new := {bl(cell_hi, cb)};\n"
            f"                        elsif cs < {cell_lo} then c_new := {bl(cell_lo, cb)};\n"
            "                        else c_new := resize(cs, c_new'length);\n"
            "                        end if;\n"
            "                        c_reg(k) <= c_new;\n"
            "                    end loop;\n"
            "                    phase <= 4;\n"
            "                when 4 =>\n"
            "                    for k in 0 to H - 1 loop\n"
            "                        p_oh(k) <= go(k) * TANH(to_integer(c_reg(k)) - CELL_LO);\n"
            "                    end loop;\n"
            "                    phase <= 5;\n"
            "                when others =>\n"
            "                    for k in 0 to H - 1 loop\n"
            "                        hk := rq_h(p_oh(k));\n"
            f"                        {self.element('core_data', 'k', yb)} <= std_logic_vector(hk({yb - 1} downto 0));\n"
            "                        h_reg(k) <= hk;\n"
            "                    end loop;\n"
            "                    core_valid <= '1';\n"
            "                    phase <= 0;\n"
            "                    if t = T_LEN - 1 then\n"
            "                        t <= 0;\n"
            "                        c_reg <= (others => (others => '0'));\n"
            "                        h_reg <= (others => (others => '0'));\n"
            "                    else\n"
            "                        t <= t + 1;\n"
            "                    end if;\n"
            "                end case;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process step;\n\n"
        )
        decl.append(code_fn)
        return decl, body
