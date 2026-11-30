"""
Stages that join or buffer branches of a dataflow graph.

add     elementwise sum of K streams of the same shape:
        acc[c] = Σ_k MULT_k[c] · x_k[c]  (the input scales in a common unit),
        then ReLU and requantisation as in a linear stage.
concat  the beats of K streams side by side (channel axis).
fifo    first-in first-out buffer in front of a join input, deep enough
        for the branch to wait for the slower ones (see digitalify.ir.dag);
        block RAM or LUTRAM chosen by the resource model's rule.

A join takes one beat from every input on the same clock: input k is ready
when the stage advances and every other input has a beat.  The valid
signals come from registers (skid buffers, FIFO output registers, the
broadcast), so no combinational path runs from one branch to another.
"""

from __future__ import annotations

from digitalify.ir.node import IRNode
from digitalify.operators.base import VHDLOperator, stream_ports


class _JoinOperator(VHDLOperator):
    """Shared ports and handshake of the join stages."""

    def ports(self, node: IRNode) -> str:
        ins = [s[2] * d.bits for s, d in zip(node.input_shapes, node.input_dtypes)]
        return stream_ports(ins, node.out_features * node.output_dtype.bits)

    @staticmethod
    def handshake(k_inputs: int) -> str:
        lines = []
        for k in range(k_inputs):
            others = " and ".join(f"in{m}_valid" for m in range(k_inputs) if m != k)
            lines.append(f"    in{k}_ready <= ce and {others};")
        return "\n".join(lines) + "\n\n"

    @staticmethod
    def all_valid(k_inputs: int) -> str:
        return " and ".join(f"in{k}_valid" for k in range(k_inputs))


class AddOperator(_JoinOperator):
    """Handler for ``add`` IRNodes."""

    def describe(self, node: IRNode) -> str:
        rq = node.attrs.get("requant")
        k = len(node.input_names)
        return (f"{k} inputs, acc {node.attrs['acc_dtype']}" + (" + ReLU" if node.attrs.get("relu") else "")
                + (f", requantised ({rq['rounding']})" if rq else ""))

    def core(self, node: IRNode) -> tuple[list[str], str]:
        a = node.attrs
        mult = [[int(v) for v in row] for row in a["mult"]]
        k_in = len(mult)
        n = node.out_features
        aw = a["acc_dtype"].bits
        yb = node.output_dtype.bits
        rq = a.get("requant")
        decl = [f"    constant ACC_W : natural := {aw};"]
        terms = []
        for k, row in enumerate(mult):
            x = f"x{k}"
            if all(m == 1 for m in row):
                terms.append(f"resize({x}, ACC_W)")
                continue
            mb = max(m.bit_length() for m in row) + 1
            decl += [f"    type in_mult{k}_t is array(0 to {n - 1}) of signed({mb - 1} downto 0);",
                     f"    constant IN_MULT{k} : in_mult{k}_t := "
                     + self.aggregate([self.bit_literal(m, mb) for m in row]) + ";"]
            terms.append(f"resize({x} * IN_MULT{k}(c), ACC_W)")
        if rq is not None:
            decl += self.requant_decl(rq, aw, n, yb)
        stmts = [f"                for c in 0 to {n - 1} loop"]
        stmts += [f"                    {self.load_element(d, f'in{k}_data', 'c', f'x{k}')}"
                  for k, d in enumerate(node.input_dtypes)]
        stmts.append("                    acc := " + " + ".join(terms) + ";")
        if a.get("relu"):
            stmts.append("                    if acc < 0 then acc := (others => '0'); end if;")
        out = self.element("core_data", "c", yb)
        if rq is not None:
            stmts.append("                    p := resize(acc * MULT(c), P_W);")
            stmts += self.requant_round(rq, "c", " " * 20)
            stmts.append(f"                    {out} <= std_logic_vector(q({yb - 1} downto 0));")
        else:
            stmts.append(f"                    {out} <= std_logic_vector(acc({yb - 1} downto 0));")
        stmts.append("                end loop;")
        variables = "".join(f"        variable x{k} : signed({d.bits} downto 0);\n"
                            for k, d in enumerate(node.input_dtypes))
        variables += "        variable acc : signed(ACC_W - 1 downto 0);\n"
        if rq is not None:
            variables += "        variable p, q, grd, stk : signed(P_W - 1 downto 0);\n"
        body = (
            self.handshake(k_in)
            + "    add : process(clk)\n" + variables +
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "            elsif ce = '1' then\n"
            f"                core_valid <= {self.all_valid(k_in)};\n"
            + "".join(s + "\n" for s in stmts) +
            "            end if;\n"
            "        end if;\n"
            "    end process add;\n\n"
        )
        return decl, body


class ConcatOperator(_JoinOperator):
    """Handler for ``concat`` IRNodes."""

    def describe(self, node: IRNode) -> str:
        return " + ".join(str(s[2]) for s in node.input_shapes) + " channels"

    def core(self, node: IRNode) -> tuple[list[str], str]:
        yb = node.output_dtype.bits
        stmts, off = [], 0
        for k, (shape, d) in enumerate(zip(node.input_shapes, node.input_dtypes)):
            ch = shape[2]
            sl = self.element(f"in{k}_data", "c", d.bits)
            conv = "signed" if d.signed else "unsigned"
            val = sl if d.bits == yb and d.signed == node.output_dtype.signed else \
                f"std_logic_vector(resize({conv}({sl}), {yb}))"
            stmts += [f"                for c in 0 to {ch - 1} loop",
                      f"                    {self.element('core_data', f'{off} + c', yb)} <= {val};",
                      "                end loop;"]
            off += ch
        k_in = len(node.input_names)
        body = (
            self.handshake(k_in)
            + "    concat : process(clk)\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "            elsif ce = '1' then\n"
            f"                core_valid <= {self.all_valid(k_in)};\n"
            + "".join(s + "\n" for s in stmts) +
            "            end if;\n"
            "        end if;\n"
            "    end process concat;\n\n"
        )
        return [], body


class FIFOOperator(VHDLOperator):
    """Handler for ``fifo`` IRNodes; the depth is ``node.attrs["depth"]``
    (set by the generator from the plan)."""

    def node_latency(self, node: IRNode) -> int:
        return 1                    # write, then the output register (+1 counted as the "skid")

    @staticmethod
    def depth(node: IRNode) -> int:
        return int(node.attrs.get("depth", node.attrs.get("lag", 0)))

    def in_bram(self, node: IRNode) -> bool:
        from digitalify.cost import fifo_in_bram
        return fifo_in_bram(self.depth(node), node.out_features * node.output_dtype.bits)

    def describe(self, node: IRNode) -> str:
        return f"depth {self.depth(node)}, {'block RAM' if self.in_bram(node) else 'LUTRAM'}"

    def core(self, node: IRNode):                     # not used: own architecture
        raise NotImplementedError

    def architecture(self, node: IRNode, entity: str) -> str:
        depth = self.depth(node)
        if depth < 1:
            raise ValueError(f"FIFO '{node.name}' needs a depth of at least 1 (depth 0 is wired through).")
        w = node.out_features * node.output_dtype.bits
        style = "block" if self.in_bram(node) else "distributed"
        def inc(p):
            return "0" if depth == 1 else f"0 when {p} = DEPTH - 1 else {p} + 1"
        return (
            self.header(node, entity) + self.entity(node, entity)
            + f"architecture rtl of {entity} is\n\n"
            f"    constant DEPTH : positive := {depth};\n"
            f"    type mem_t is array(0 to DEPTH - 1) of std_logic_vector({w - 1} downto 0);\n"
            "    signal mem : mem_t;\n"
            "    attribute ram_style : string;\n"
            f"    attribute ram_style of mem : signal is \"{style}\";\n"
            "    signal wp, rp  : natural range 0 to DEPTH - 1 := 0;\n"
            "    signal count   : natural range 0 to DEPTH := 0;\n"
            "    signal ov      : std_logic := '0';\n"
            f"    signal od      : std_logic_vector({w - 1} downto 0) := (others => '0');\n"
            "    signal wr, rd  : std_logic;\n"
            "    signal wp_next, rp_next : natural range 0 to DEPTH - 1;\n"
            "\nbegin\n\n"
            "    -- in_ready from the occupancy register; the output register is\n"
            "    -- refilled from memory whenever it is empty or being read\n"
            "    in_ready  <= '1' when count < DEPTH else '0';\n"
            "    wr        <= '1' when in_valid = '1' and count < DEPTH else '0';\n"
            "    rd        <= '1' when count > 0 and (ov = '0' or out_ready = '1') else '0';\n"
            f"    wp_next   <= {inc('wp')};\n"
            f"    rp_next   <= {inc('rp')};\n"
            "    out_valid <= ov;\n"
            "    out_data  <= od;\n\n"
            "    fifo : process(clk)\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if wr = '1' then\n"
            "                mem(wp) <= in_data;\n"
            "            end if;\n"
            "            if rd = '1' then\n"
            "                od <= mem(rp);\n"
            "            end if;\n"
            "            if rst = '1' then\n"
            "                wp    <= 0;\n"
            "                rp    <= 0;\n"
            "                count <= 0;\n"
            "                ov    <= '0';\n"
            "            else\n"
            "                if wr = '1' then wp <= wp_next; end if;\n"
            "                if rd = '1' then\n"
            "                    rp <= rp_next;\n"
            "                    ov <= '1';\n"
            "                elsif out_ready = '1' then\n"
            "                    ov <= '0';\n"
            "                end if;\n"
            "                if wr = '1' and rd = '0' then\n"
            "                    count <= count + 1;\n"
            "                elsif wr = '0' and rd = '1' then\n"
            "                    count <= count - 1;\n"
            "                end if;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process fifo;\n\n"
            "end architecture rtl;\n"
        )
