"""
VHDL backend generator.

Given an ``IRGraph``, the generator:

1. Looks up one ``VHDLOperator`` handler per node in ``OPERATOR_REGISTRY``
   (``UnsupportedOperatorError`` for unknown op types).
2. Emits ``<graph>_skid.vhd`` (the shared output skid buffer) and one
   ``<graph>_<node>.vhd`` per node (entity + architecture with the
   constants baked in).
3. Emits ``<graph>_top.vhd``, a structural entity that instantiates every
   stage and wires their valid / ready / data streams following
   ``IRNode.input_names``; a stream read by several stages goes through
   the shared broadcast ``<graph>_fork``, and the ``fifo`` stages in front
   of the joins get their depth from the plan (depth 0: no FIFO).

Entity names are prefixed with the graph name so that several networks can
live in the same VHDL library.

Options
-------
pipeline
    Optional registers inside the linear and pool stages (see
    ``digitalify.operators.base.PIPELINE_STAGES``).
folding
    ``{node_name: (PE, SIMD)}``: fold those linear stages into matrix-vector
    units with PE x SIMD multipliers (see ``docs/dataflow_design.md``).
device
    Device profile (``digitalify.device``): the DSP width decides the
    automatic number of product registers.
plan
    A ``digitalify.planner.Plan``: per-stage folding and pipeline (replaces
    ``pipeline``, ``folding`` and ``device``).
"""

from __future__ import annotations

from dataclasses import replace

from digitalify._version import get_version
from digitalify.exceptions import UnsupportedOperatorError, VHDLGenerationError
from digitalify.ir.graph import IRGraph
from digitalify.ir.node import IRNode
from digitalify.operators.base import VHDLOperator, fork_entity, normalize_pipeline, skid_buffer
from digitalify.operators.registry import OPERATOR_REGISTRY


class VHDLGenerator:
    """Converts an ``IRGraph`` into synthesisable VHDL-2008 source files."""

    def __init__(self, pipeline=None, folding=None, device=None, plan=None, memory=None):
        from digitalify.device import get_device
        from digitalify.planner import load_plan
        self.plan = load_plan(plan) if plan is not None else None
        if self.plan is not None and (pipeline or folding or device or memory):
            raise ValueError("Give either a plan or pipeline / folding / memory / device, not both "
                             "(edit the plan's knobs instead).")
        self.pipeline = normalize_pipeline(pipeline)
        self.folding = dict(folding or {})
        self.memory = dict(memory or {})
        self.device = self.plan.device if self.plan is not None else get_device(device)

    def generate(self, ir: IRGraph) -> dict[str, str]:
        """
        Returns
        -------
        dict[str, str]
            ``{filename: vhdl_source}`` in compilation order: the skid buffer,
            the stages, then ``<ir.name>_top.vhd``.
        """
        if not ir.nodes:
            raise VHDLGenerationError("IRGraph is empty — nothing to generate.")
        ir.validate()
        if self.plan is not None:
            self.plan.check(ir)
        for what, knob in (("folding", self.folding), ("memory", self.memory)):
            unknown = set(knob) - {n.name for n in ir.nodes if n.op_type in ("linear", "lstm")}
            if unknown:
                raise ValueError(f"{what} names {sorted(unknown)}, which are not linear stages of "
                                 f"'{ir.name}' ({[n.name for n in ir.nodes if n.op_type == 'linear']}).")

        ir = self.prepared(ir)
        handlers = {node.name: self._handler(node) for node in ir.nodes}
        files: dict[str, str] = {f"{ir.name}_skid.vhd": skid_buffer(ir.name)}
        if not ir.is_chain:
            files[f"{ir.name}_fork.vhd"] = fork_entity(ir.name)
        for node in ir.nodes:
            files[f"{self.entity_name(ir, node)}.vhd"] = handlers[node.name].architecture(
                node, self.entity_name(ir, node)
            )
        files[f"{ir.name}_top.vhd"] = self._top_level(ir, handlers)
        return files

    # ------------------------------------------------------------------
    # Branch FIFOs
    # ------------------------------------------------------------------

    def fifo_depths(self, ir: IRGraph) -> dict[str, int]:
        """Depth of every ``fifo`` stage: from the plan, or the planner's
        suggestion for this generator's pipeline and folding."""
        if not any(n.op_type == "fifo" for n in ir.nodes):
            return {}
        if self.plan is not None:
            return {n.name: int(self.plan.nodes[n.name]["depth"]) for n in ir.nodes if n.op_type == "fifo"}
        from digitalify.planner import suggest_fifo_depths
        return suggest_fifo_depths(ir, self._handler)

    def prepared(self, ir: IRGraph) -> IRGraph:
        """*ir* with the depth of every FIFO set; FIFOs of depth 0 are
        removed (the join input is wired to the branch directly)."""
        depths = self.fifo_depths(ir)
        if not depths:
            return ir
        alias, nodes = {}, []
        for node in ir.nodes:
            node = replace(node, input_names=[alias.get(s, s) for s in node.input_names])
            if node.op_type == "fifo":
                if depths[node.name] <= 0:
                    alias[node.name] = node.input_names[0]
                    continue
                node = replace(node, attrs={**node.attrs, "depth": depths[node.name]})
            nodes.append(node)
        return replace(ir, nodes=nodes)

    @staticmethod
    def entity_name(ir: IRGraph, node: IRNode) -> str:
        return f"{ir.name}_{node.name}"

    def latency(self, ir: IRGraph) -> int:
        """Nominal clocks from the first input beat to the first output beat
        without stalls (each stage's core plus its skid buffer, along the
        slowest path).  Stages that wait for a whole tensor count their
        input beats."""
        from digitalify.ir.dag import arrival
        ir = self.prepared(ir)
        return int(arrival(ir, lambda n: self._handler(n).node_latency(n) + 1)[ir.nodes[-1].name])

    def _handler(self, node: IRNode) -> VHDLOperator:
        cls = OPERATOR_REGISTRY.get(node.op_type)
        if cls is None:
            raise UnsupportedOperatorError(op_type=node.op_type, node_name=node.name)
        if self.plan is not None:
            return cls(self.plan.pipeline_of(node.name), self.plan.fold_of(node.name), self.device,
                       self.plan.memory_of(node.name))
        return cls(self.pipeline, self.folding.get(node.name), self.device, self.memory.get(node.name))

    def _plan_line(self) -> str:
        obj = self.plan.objective
        target = f"target {obj['fps']:,.0f} inferences/s" if obj.get("fps") else "maximum throughput"
        est = self.plan.estimate
        got = f"; estimate {est['fps']:,.0f} inferences/s" if est else ""
        return f"{self.device.name}, {target} at {obj['clock_mhz']:g} MHz{got}"

    def _top_level(self, ir: IRGraph, handlers: dict[str, VHDLOperator]) -> str:
        in_bits = ir.in_features * ir.input_dtype.bits
        out_bits = ir.out_features * ir.output_dtype.bits
        top = f"{ir.name}_top"

        src = (
            f"-- Top-level structural entity for '{ir.name}'\n"
            f"-- Input : stream {ir.input_stream} (H, W, C) of {ir.input_dtype}"
            f"  (real = q * {ir.input_scale:g}), one pixel per beat\n"
            f"-- Output: stream {ir.output_stream} (H, W, C) of {ir.output_dtype}\n"
            "-- Handshake: a beat moves when valid and ready are both '1' (AXI4-Stream rules)\n"
            + (f"-- Pipeline: {self.pipeline.describe()}\n" if self.pipeline else "")
            + (f"-- Plan: {self._plan_line()}\n" if self.plan is not None else "")
            + "-- Stages:\n"
            + "".join(f"--   {n.name:<14} {n.op_type:<11} {handlers[n.name].describe(n)}"
                      + (f"  <- {', '.join(n.input_names)}" if len(n.input_names) > 1 else "") + "\n"
                      for n in ir.nodes)
            + f"-- Generated by digitalify {get_version()}\n\n"
            "library ieee;\n"
            "use ieee.std_logic_1164.all;\n"
            "use ieee.numeric_std.all;\n\n"
            f"entity {top} is\n"
            "    port (\n"
            "        clk       : in  std_logic;\n"
            "        rst       : in  std_logic;\n"
            "        in_valid  : in  std_logic;\n"
            "        in_ready  : out std_logic;\n"
            f"        in_data   : in  std_logic_vector({in_bits - 1} downto 0);\n"
            "        out_valid : out std_logic;\n"
            "        out_ready : in  std_logic;\n"
            f"        out_data  : out std_logic_vector({out_bits - 1} downto 0)\n"
            "    );\n"
            f"end entity {top};\n\n"
            f"architecture structural of {top} is\n\n"
            "    -- Component declarations\n"
        )
        for node in ir.nodes:
            src += handlers[node.name].component_declaration(node, self.entity_name(ir, node)) + "\n\n"

        if not ir.is_chain:
            src += (f"    component {ir.name}_fork is\n"
                    "        generic (N : positive);\n"
                    "        port (\n"
                    "            clk       : in  std_logic;\n"
                    "            rst       : in  std_logic;\n"
                    "            in_valid  : in  std_logic;\n"
                    "            in_ready  : out std_logic;\n"
                    "            out_valid : out std_logic_vector(N - 1 downto 0);\n"
                    "            out_ready : in  std_logic_vector(N - 1 downto 0)\n"
                    "        );\n"
                    f"    end component {ir.name}_fork;\n\n")

        src += "    -- Streams between stages\n"
        src += ("    signal top_in_valid, top_in_ready : std_logic;\n"
                f"    signal top_in_data : std_logic_vector({in_bits - 1} downto 0);\n")
        for node in ir.nodes:
            bits = node.out_features * node.output_dtype.bits
            src += (f"    signal {node.name}_valid, {node.name}_ready : std_logic;\n"
                    f"    signal {node.name}_data  : std_logic_vector({bits - 1} downto 0);\n")

        # A stream read by several stages is broadcast: one handshake per reader.
        def sig(name):
            return "top_in" if name == "__input__" else name

        edges, forks = {}, []
        for source in ["__input__", *(n.name for n in ir.nodes)]:
            readers = [(n.name, k) for n in ir.nodes for k, s in enumerate(n.input_names) if s == source]
            s = sig(source)
            if len(readers) == 1:
                edges[readers[0]] = (f"{s}_valid", f"{s}_ready", f"{s}_data")
            elif len(readers) > 1:
                forks.append((s, len(readers)))
                for e, r in enumerate(readers):
                    edges[r] = (f"{s}_b{e}_valid", f"{s}_b{e}_ready", f"{s}_data")
                    src += f"    signal {s}_b{e}_valid, {s}_b{e}_ready : std_logic;\n"
        src += (
            "\nbegin\n\n"
            "    top_in_valid <= in_valid;\n"
            "    top_in_data  <= in_data;\n"
            "    in_ready     <= top_in_ready;\n\n"
        )
        for s, n in forks:
            maps = ["            clk       => clk", "            rst       => rst",
                    f"            in_valid  => {s}_valid", f"            in_ready  => {s}_ready"]
            maps += [f"            out_valid({e}) => {s}_b{e}_valid" for e in range(n)]
            maps += [f"            out_ready({e}) => {s}_b{e}_ready" for e in range(n)]
            src += (f"    {s}_fork : {ir.name}_fork\n        generic map (N => {n})\n"
                    "        port map (\n" + ",\n".join(maps) + "\n        );\n\n")

        for node in ir.nodes:
            ins = [edges[(node.name, k)] for k in range(len(node.input_names))]
            src += handlers[node.name].instantiation(node, self.entity_name(ir, node), ins,
                                                     node.name) + "\n\n"

        last = ir.nodes[-1].name
        src += (
            f"    out_valid <= {last}_valid;\n"
            f"    out_data  <= {last}_data;\n"
            f"    {last}_ready <= out_ready;\n\n"
            "end architecture structural;\n"
        )
        return src
