"""
Spatial stages working on pixel streams (one beat = one pixel, raster order).

pad          emits Hp x Wp pixels: the input pixels surrounded by a border of
             a constant value (border beats need no input).
crop         passes the pixels inside a rectangle, drops the others.
swg          sliding window generator: KH-1 line buffers + a KH x KW window
             register (a dilated kernel: as many as the rows and columns it
             spans); for every accepted pixel that completes a window at a
             stride position, emits the window as one beat in (kh, kw, c) order.
pool         per-channel max / sum over a window beat.
global_pool  per-channel sum over all H·W beats of a tensor → one beat.
flatten      collects the H·W beats of a tensor into one beat (HWC order).
unflatten    emits one vector beat as H·W pixel beats.
upsample     every pixel becomes an SH x SW block of pixels (nearest
             neighbour, zero insertion or depth to space).
"""

from __future__ import annotations

from digitalify.ir.node import IRNode
from digitalify.operators.base import VHDLOperator


def _bits(flags) -> str:
    return '"' + "".join("1" if f else "0" for f in flags) + '"'


def _advance(r: str, c: str, rows: str, cols: str, indent: str) -> list[str]:
    """Raster-order counter update."""
    return [
        f"{indent}if {c} = {cols} - 1 then",
        f"{indent}    {c} <= 0;",
        f"{indent}    if {r} = {rows} - 1 then {r} <= 0; else {r} <= {r} + 1; end if;",
        f"{indent}else",
        f"{indent}    {c} <= {c} + 1;",
        f"{indent}end if;",
    ]


class PadOperator(VHDLOperator):
    """Handler for ``pad`` IRNodes."""

    def node_latency(self, node: IRNode) -> int:
        return 1

    def core(self, node: IRNode) -> tuple[list[str], str]:
        t, l, b, r = node.attrs["pads"]
        h, w, ch = node.input_shape
        hp, wp = h + t + b, w + l + r
        xb = node.input_dtype.bits
        value = int(node.attrs["value"]) & ((1 << xb) - 1)
        word = 0
        for c in range(ch):
            word |= value << (c * xb)
        decl = [
            f"    constant HP : natural := {hp};",
            f"    constant WP : natural := {wp};",
            f"    constant PAD_PIX : std_logic_vector({ch * xb - 1} downto 0) := "
            + '"' + format(word, f"0{ch * xb}b") + '";',
            f"    constant ROW_IN : std_logic_vector(0 to HP - 1) := {_bits(t <= y < t + h for y in range(hp))};",
            f"    constant COL_IN : std_logic_vector(0 to WP - 1) := {_bits(l <= x < l + w for x in range(wp))};",
            "    signal y : natural range 0 to HP - 1 := 0;",
            "    signal x : natural range 0 to WP - 1 := 0;",
            "    signal inside : std_logic;",
        ]
        adv = _advance("y", "x", "HP", "WP", " " * 20)
        body = (
            "    inside   <= ROW_IN(y) and COL_IN(x);\n"
            "    in_ready <= ce and inside;\n\n"
            "    pad : process(clk)\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                y <= 0;\n"
            "                x <= 0;\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                if inside = '0' or in_valid = '1' then\n"
            "                    core_valid <= '1';\n"
            "                    if inside = '1' then core_data <= in_data; else core_data <= PAD_PIX; end if;\n"
            + "\n".join(adv) + "\n"
            "                end if;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process pad;\n\n"
        )
        return decl, body


class CropOperator(VHDLOperator):
    """Handler for ``crop`` IRNodes: passes the input pixels inside a
    rectangle and drops the others."""

    def node_latency(self, node: IRNode) -> int:
        return 1

    def describe(self, node: IRNode) -> str:
        h, w, _ = node.output_shape
        return f"keeps {h}x{w} pixels from {tuple(node.attrs['begin'])}"

    def core(self, node: IRNode) -> tuple[list[str], str]:
        y0, x0 = node.attrs["begin"]
        h, w, _ = node.input_shape
        ho, wo, _ = node.output_shape
        decl = [
            f"    constant H : natural := {h};",
            f"    constant W : natural := {w};",
            f"    constant ROW_IN : std_logic_vector(0 to H - 1) := {_bits(y0 <= y < y0 + ho for y in range(h))};",
            f"    constant COL_IN : std_logic_vector(0 to W - 1) := {_bits(x0 <= x < x0 + wo for x in range(w))};",
            "    signal y : natural range 0 to H - 1 := 0;",
            "    signal x : natural range 0 to W - 1 := 0;",
        ]
        adv = _advance("y", "x", "H", "W", " " * 20)
        body = (
            "    in_ready <= ce;\n\n"
            "    crop : process(clk)\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                y <= 0;\n"
            "                x <= 0;\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                if in_valid = '1' then\n"
            "                    core_valid <= ROW_IN(y) and COL_IN(x);\n"
            "                    core_data  <= in_data;\n"
            + "\n".join(adv) + "\n"
            "                end if;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process crop;\n\n"
        )
        return decl, body


def swg_geometry(node: IRNode) -> tuple[int, int, int, int]:
    """``(kh, kw, eh, ew)``: kernel and extent of the (dilated) window."""
    kh, kw = node.attrs["kernel"]
    dh, dw = node.attrs.get("dilation", (1, 1))
    return kh, kw, (kh - 1) * dh + 1, (kw - 1) * dw + 1


class SWGOperator(VHDLOperator):
    """Handler for ``swg`` IRNodes (sliding window generator, no padding).

    A dilated KH x KW kernel spans EH x EW pixels: EH - 1 line buffers and
    EW columns of window registers, of which the window taps every
    dilation-th row and column."""

    def describe(self, node: IRNode) -> str:
        kh, kw, eh, _ = swg_geometry(node)
        dil = f", dilation {tuple(node.attrs['dilation'])}" if "dilation" in node.attrs else ""
        return f"kernel {kh}x{kw}, stride {node.attrs['stride']}{dil}, {eh - 1} line buffer(s)"

    def core(self, node: IRNode) -> tuple[list[str], str]:
        kh, kw, eh, ew = swg_geometry(node)
        dh, dw = node.attrs.get("dilation", (1, 1))
        sh, sw = node.attrs["stride"]
        h, w, ch = node.input_shape
        xb = node.input_dtype.bits
        row_ok = [y >= eh - 1 and (y - eh + 1) % sh == 0 for y in range(h)]
        col_ok = [x >= ew - 1 and (x - ew + 1) % sw == 0 for x in range(w)]
        decl = [
            f"    constant H     : natural := {h};",
            f"    constant W     : natural := {w};",
            f"    constant KH    : natural := {kh};",
            f"    constant KW    : natural := {kw};",
            f"    constant EW    : natural := {ew};",
            f"    constant PIX_W : natural := {ch * xb};",
            f"    constant ROW_OK : std_logic_vector(0 to H - 1) := {_bits(row_ok)};",
            f"    constant COL_OK : std_logic_vector(0 to W - 1) := {_bits(col_ok)};",
            "    subtype pix_t is std_logic_vector(PIX_W - 1 downto 0);",
            "    type win_t  is array(0 to KH * EW - 1) of pix_t;      -- index kh * EW + column",
            f"    type col_t  is array(0 to {eh - 1}) of pix_t;           -- col(i): row r - i",
            "    type line_t is array(0 to W - 1) of pix_t;",
            "    signal win : win_t := (others => (others => '0'));",
            "    signal r   : natural range 0 to H - 1 := 0;",
            "    signal c   : natural range 0 to W - 1 := 0;",
        ]
        decl += [f"    signal lb{i} : line_t;   -- row r - {i + 1}" for i in range(eh - 1)]
        if (dh, dw) != (1, 1):
            taps = ", ".join(str(r_ * ew + c_ * dw) for r_ in range(kh) for c_ in range(kw))
            decl += ["    type tap_t is array(0 to KH * KW - 1) of natural;",
                     f"    constant TAP : tap_t := ({taps});" if kh * kw > 1 else
                     f"    constant TAP : tap_t := (0 => {taps});"]

        stmts =["                    col(0) := in_data;"]
        stmts += [f"                    col({i}) := lb{i - 1}(c);" for i in range(1, eh)]
        stmts += ["                    lb0(c) <= in_data;"] if eh > 1 else []
        stmts += [f"                    lb{i}(c) <= col({i});" for i in range(1, eh - 1)]
        for r_ in range(kh):
            for c_ in range(ew - 1):
                stmts.append(f"                    win({r_ * ew + c_}) <= win({r_ * ew + c_ + 1});")
            stmts.append(f"                    win({r_ * ew + ew - 1}) <= col({(kh - 1 - r_) * dh});")
        stmts.append("                    core_valid <= ROW_OK(r) and COL_OK(c);")
        stmts += _advance("r", "c", "H", "W", " " * 20)

        body = (
            "    in_ready <= ce;\n\n"
            + ("    -- window element k (kh * KW + kw) is register TAP(k)\n" if (dh, dw) != (1, 1) else "")
            + "    pack : for k in 0 to KH * KW - 1 generate\n"
            + ("        core_data((k + 1) * PIX_W - 1 downto k * PIX_W) <= win(TAP(k));\n"
               if (dh, dw) != (1, 1) else
               "        core_data((k + 1) * PIX_W - 1 downto k * PIX_W) <= win(k);\n")
            + "    end generate pack;\n\n"
            "    swg : process(clk)\n"
            "        variable col : col_t;\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                r <= 0;\n"
            "                c <= 0;\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                if in_valid = '1' then\n"
            + "\n".join(stmts) + "\n"
            "                end if;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process swg;\n\n"
        )
        return decl, body


class PoolOperator(VHDLOperator):
    """Handler for ``pool`` IRNodes (per-channel max / sum over a window beat)."""

    def describe(self, node: IRNode) -> str:
        reg = ", tree register" if self._cut(node) else ""
        return f"{node.attrs['mode']} over {node.attrs['window']} pixels{reg}"

    @staticmethod
    def _sizes(k: int) -> list[int]:
        """Values per tree level: k, ceil(k/2), ..., 1."""
        sizes = [k]
        while sizes[-1] > 1:
            sizes.append((sizes[-1] + 1) // 2)
        return sizes

    def _cut(self, node: IRNode) -> int:
        """Tree level after which the "pool" register sits (0: none).  Only
        trees of depth 2 or more are cut, halfway."""
        depth = len(self._sizes(int(node.attrs["window"]))) - 1
        return (depth + 1) // 2 if "pool" in self.pipeline and depth >= 2 else 0

    def node_latency(self, node: IRNode) -> int:
        return 1 + bool(self._cut(node))

    @staticmethod
    def _level(n: int, mode: str, indent: str) -> list[str]:
        """One balanced tree level, in place on variable t: n values -> ceil(n/2)."""
        lines = []
        for i in range(n // 2):
            a, b = f"t({2 * i})", f"t({2 * i + 1})"
            if mode == "max":
                lines.append(f"if {b} > {a} then t({i}) := {b}; else t({i}) := {a}; end if;")
            else:
                lines.append(f"t({i}) := {a} + {b};")
        if n % 2:
            lines.append(f"t({n // 2}) := t({n - 1});")
        return [indent + line for line in lines]

    def core(self, node: IRNode) -> tuple[list[str], str]:
        """Per channel, a balanced max / sum tree over the K window pixels
        (ceil(log2 K) comparator or adder levels instead of K - 1 in a
        chain), optionally registered halfway ("pool").  The sums wrap at
        the tree width like the chain did, so the result is unchanged."""
        k = int(node.attrs["window"])
        ch = node.out_features
        xb = node.input_dtype.bits
        yb = node.output_dtype.bits
        vw = max(xb, yb) + 1
        mode = node.attrs["mode"]
        sizes = self._sizes(k)
        depth = len(sizes) - 1
        cut = self._cut(node)
        ind = " " * 20
        out = f"{ind}{self.element('core_data', 'c', yb)} <= std_logic_vector(t(0)({yb - 1} downto 0));"

        decl = [f"    type tree_t is array(0 to {k - 1}) of signed({vw - 1} downto 0);"]
        load = [f"{ind}for i in 0 to {k - 1} loop",
                f"{ind}    {self.load_element(node.input_dtype, 'in_data', f'i * {ch} + c', 'v')}",
                f"{ind}    t(i) := resize(v, {vw});",
                f"{ind}end loop;"]
        first = load + [line for lvl in range(1, (cut or depth) + 1)
                        for line in self._level(sizes[lvl - 1], mode, ind)]
        variables = (f"        variable v : signed({xb} downto 0);\n"
                     "        variable t : tree_t;\n")

        def process(label: str, valid_out: str, valid_in: str, stmts: list[str], var: str) -> str:
            return (
                f"    {label} : process(clk)\n" + var +
                "    begin\n"
                "        if rising_edge(clk) then\n"
                "            if rst = '1' then\n"
                f"                {valid_out} <= '0';\n"
                "            elsif ce = '1' then\n"
                f"                {valid_out} <= {valid_in};\n"
                f"                for c in 0 to {ch - 1} loop\n"
                + "\n".join(stmts) + "\n"
                "                end loop;\n"
                "            end if;\n"
                "        end if;\n"
                f"    end process {label};\n\n"
            )

        body = "    in_ready <= ce;\n\n"
        if not cut:
            body += process("pool", "core_valid", "in_valid", first + [out], variables)
            return decl, body
        n_mid = sizes[cut]
        decl += [f"    type mid_t is array(0 to {ch - 1}, 0 to {n_mid - 1}) of signed({vw - 1} downto 0);",
                 "    signal mid_r   : mid_t;",
                 "    signal valid_m : std_logic := '0';"]
        body += f"    -- Pipeline register after tree level {cut} of {depth}\n"
        body += process("pool_reg", "valid_m", "in_valid",
                        first + [f"{ind}for i in 0 to {n_mid - 1} loop mid_r(c, i) <= t(i); end loop;"],
                        variables)
        second = [f"{ind}for i in 0 to {n_mid - 1} loop t(i) := mid_r(c, i); end loop;"]
        second += [line for lvl in range(cut + 1, depth + 1)
                   for line in self._level(sizes[lvl - 1], mode, ind)]
        body += process("pool", "core_valid", "valid_m", second + [out],
                        "        variable t : tree_t;\n")
        return decl, body


class GlobalPoolOperator(VHDLOperator):
    """Handler for ``global_pool`` IRNodes (per-channel sum over all beats)."""

    def node_latency(self, node: IRNode) -> int:
        return node.in_pixels

    def core(self, node: IRNode) -> tuple[list[str], str]:
        n = node.in_pixels
        ch = node.out_features
        xb = node.input_dtype.bits
        yb = node.output_dtype.bits
        sw = max(xb, yb) + 1
        decl = [
            f"    constant N : natural := {n};    -- beats per tensor",
            f"    type acc_t is array(0 to {ch - 1}) of signed({sw - 1} downto 0);",
            "    signal acc : acc_t;",
            "    signal cnt : natural range 0 to N - 1 := 0;",
        ]
        body = (
            "    in_ready <= ce;\n\n"
            "    gpool : process(clk)\n"
            f"        variable v : signed({xb} downto 0);\n"
            f"        variable s : signed({sw - 1} downto 0);\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                cnt <= 0;\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                if in_valid = '1' then\n"
            f"                    for c in 0 to {ch - 1} loop\n"
            f"                        {self.load_element(node.input_dtype, 'in_data', 'c', 'v')}\n"
            f"                        if cnt = 0 then s := resize(v, {sw}); else s := acc(c) + v; end if;\n"
            "                        acc(c) <= s;\n"
            f"                        {self.element('core_data', 'c', yb)} <= std_logic_vector(s({yb - 1} downto 0));\n"
            "                    end loop;\n"
            "                    if cnt = N - 1 then\n"
            "                        core_valid <= '1';\n"
            "                        cnt <= 0;\n"
            "                    else\n"
            "                        cnt <= cnt + 1;\n"
            "                    end if;\n"
            "                end if;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process gpool;\n\n"
        )
        return decl, body


class FlattenOperator(VHDLOperator):
    """Handler for ``flatten`` IRNodes (H·W beats → one beat, HWC order)."""

    def node_latency(self, node: IRNode) -> int:
        return node.in_pixels

    def core(self, node: IRNode) -> tuple[list[str], str]:
        n = node.in_pixels
        pix = node.in_features * node.input_dtype.bits
        decl = [
            f"    constant N     : natural := {n};    -- beats per tensor",
            f"    constant PIX_W : natural := {pix};",
            "    signal buf : std_logic_vector((N - 1) * PIX_W - 1 downto 0);   -- beats 0 .. N-2",
            "    signal cnt : natural range 0 to N - 1 := 0;",
        ]
        shift = ("buf <= in_data;" if n == 2 else
                 "buf <= in_data & buf((N - 1) * PIX_W - 1 downto PIX_W);")
        body = (
            "    in_ready <= ce;\n\n"
            "    flat : process(clk)\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                cnt <= 0;\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                if in_valid = '1' then\n"
            "                    if cnt = N - 1 then\n"
            "                        core_data  <= in_data & buf;\n"
            "                        core_valid <= '1';\n"
            "                        cnt <= 0;\n"
            "                    else\n"
            f"                        {shift}\n"
            "                        cnt <= cnt + 1;\n"
            "                    end if;\n"
            "                end if;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process flat;\n\n"
        )
        return decl, body


class UnflattenOperator(VHDLOperator):
    """Handler for ``unflatten`` IRNodes: one vector beat → H·W pixel beats.

    Output element ``(p, c)`` is input element ``ORDER(p · C + c)`` (the
    vector reordered into pixel order by wiring); the pixels then leave a
    shift register one per clock."""

    def node_latency(self, node: IRNode) -> int:
        return 1

    def core(self, node: IRNode) -> tuple[list[str], str]:
        n = node.out_pixels
        b = node.input_dtype.bits
        pix = node.out_features * b
        order = [int(v) for v in node.attrs["order"]]
        decl = [
            f"    constant N     : natural := {n};    -- pixel beats per vector",
            f"    constant B     : natural := {b};",
            f"    constant PIX_W : natural := {pix};",
            f"    type order_t is array(0 to {len(order) - 1}) of natural;",
            "    constant ORDER : order_t := " + self.aggregate([str(v) for v in order]) + ";",
            "    signal ord : std_logic_vector(N * PIX_W - 1 downto 0);",
            "    signal buf : std_logic_vector((N - 1) * PIX_W - 1 downto 0);   -- pixels 1 .. N-1",
            "    signal cnt : natural range 0 to N - 1 := 0;",
        ]
        shift = ("" if n == 2 else
                 "                    buf((N - 2) * PIX_W - 1 downto 0) <= buf((N - 1) * PIX_W - 1 downto PIX_W);\n")
        body = (
            f"    wiring : for k in 0 to {len(order) - 1} generate\n"
            "        ord((k + 1) * B - 1 downto k * B) <= in_data((ORDER(k) + 1) * B - 1 downto ORDER(k) * B);\n"
            "    end generate wiring;\n\n"
            "    in_ready <= ce when cnt = 0 else '0';\n\n"
            "    unflat : process(clk)\n"
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                cnt <= 0;\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                if cnt = 0 then\n"
            "                    if in_valid = '1' then\n"
            "                        core_valid <= '1';\n"
            "                        core_data  <= ord(PIX_W - 1 downto 0);\n"
            "                        buf <= ord(N * PIX_W - 1 downto PIX_W);\n"
            "                        cnt <= 1;\n"
            "                    end if;\n"
            "                else\n"
            "                    core_valid <= '1';\n"
            "                    core_data  <= buf(PIX_W - 1 downto 0);\n"
            + shift +
            "                    if cnt = N - 1 then cnt <= 0; else cnt <= cnt + 1; end if;\n"
            "                end if;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process unflat;\n\n"
        )
        return decl, body


class UpsampleOperator(VHDLOperator):
    """Handler for ``upsample`` IRNodes: every input pixel becomes a block of
    SH x SW output pixels, in raster order (SH output rows per input row).

    mode ``nearest``  every pixel of the block is the input pixel;
    mode ``zeros``    the first pixel of the block is the input pixel, the
                      others are 0 (the zero insertion of a transposed
                      convolution);
    mode ``shuffle``  pixel (dy, dx) of the block is the slice
                      ``dy · SW + dx`` of the input beat (depth to space).

    The input is accepted at the first pixel of the block on the first
    output row; the other rows of the block are replayed from a line buffer
    (none for ``zeros``: they are 0)."""

    def describe(self, node: IRNode) -> str:
        sh, sw = node.attrs["scale"]
        return f"{node.attrs['mode']} x{sh}x{sw}"

    def core(self, node: IRNode) -> tuple[list[str], str]:
        sh, sw = node.attrs["scale"]
        mode = node.attrs["mode"]
        _, w, _ = node.input_shape
        xb = node.input_dtype.bits
        in_w = node.in_features * xb
        pix = node.out_features * xb
        lb_lo = sw * pix if mode == "shuffle" else 0          # the line buffer keeps rows dy > 0
        use_lb = sh > 1 and mode != "zeros"
        use_hold = sw > 1 and mode != "zeros"
        decl = [
            f"    constant W     : natural := {w};",
            f"    constant SH    : natural := {sh};",
            f"    constant SW    : natural := {sw};",
            f"    constant PIX_W : natural := {pix};",
            "    signal x  : natural range 0 to W - 1 := 0;",
            "    signal dx : natural range 0 to SW - 1 := 0;",
            "    signal dy : natural range 0 to SH - 1 := 0;",
            "    signal first : std_logic;",
        ]
        if use_lb:
            decl += [f"    type line_t is array(0 to W - 1) of std_logic_vector({in_w - 1} downto {lb_lo});",
                     "    signal lb : line_t;"]
            if lb_lo:
                decl.append(f"    constant ZERO_LO : std_logic_vector({lb_lo - 1} downto 0) := (others => '0');")
        if use_hold:
            decl.append(f"    signal hold : std_logic_vector({in_w - 1} downto 0);")

        ind = " " * 20
        if mode == "zeros":
            stmts = [f"{ind}if first = '1' then core_data <= in_data; else core_data <= (others => '0'); end if;"]
        else:
            stmts = [f"{ind}if dx = 0 then"]
            if use_lb:
                stmts += [f"{ind}    if dy = 0 then",
                          f"{ind}        v := in_data;",
                          f"{ind}        lb(x) <= in_data({in_w - 1} downto {lb_lo});",
                          f"{ind}    else",
                          f"{ind}        v := lb(x){' & ZERO_LO' if lb_lo else ''};",
                          f"{ind}    end if;"]
            else:
                stmts.append(f"{ind}    v := in_data;")
            stmts += [f"{ind}else", f"{ind}    v := {'hold' if use_hold else 'in_data'};", f"{ind}end if;"]
            if use_hold:
                stmts.append(f"{ind}hold <= v;")
            if mode == "nearest":
                stmts.append(f"{ind}core_data <= v;")
            else:
                stmts += [f"{ind}for k in 0 to SH * SW - 1 loop",
                          f"{ind}    if k = dy * SW + dx then",
                          f"{ind}        core_data <= v((k + 1) * PIX_W - 1 downto k * PIX_W);",
                          f"{ind}    end if;",
                          f"{ind}end loop;"]
        stmts += [
            f"{ind}if dx = SW - 1 then",
            f"{ind}    dx <= 0;",
            f"{ind}    if x = W - 1 then",
            f"{ind}        x <= 0;",
            f"{ind}        if dy = SH - 1 then dy <= 0; else dy <= dy + 1; end if;",
            f"{ind}    else",
            f"{ind}        x <= x + 1;",
            f"{ind}    end if;",
            f"{ind}else",
            f"{ind}    dx <= dx + 1;",
            f"{ind}end if;",
        ]
        var = "" if mode == "zeros" else f"        variable v : std_logic_vector({in_w - 1} downto 0);\n"
        body = (
            "    first    <= '1' when dy = 0 and dx = 0 else '0';\n"
            "    in_ready <= ce and first;\n\n"
            "    up : process(clk)\n" + var +
            "    begin\n"
            "        if rising_edge(clk) then\n"
            "            if rst = '1' then\n"
            "                core_valid <= '0';\n"
            "                x  <= 0;\n"
            "                dx <= 0;\n"
            "                dy <= 0;\n"
            "            elsif ce = '1' then\n"
            "                core_valid <= '0';\n"
            "                if first = '0' or in_valid = '1' then\n"
            "                    core_valid <= '1';\n"
            + "\n".join(stmts) + "\n"
            "                end if;\n"
            "            end if;\n"
            "        end if;\n"
            "    end process up;\n\n"
        )
        return decl, body
