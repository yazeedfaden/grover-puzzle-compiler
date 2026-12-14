"""The phase oracle, ``|x>|0> -> (-1)^f(x) |x>|0>``, in four lowerings: a flag bit with a Z
on it, a multi-controlled Z on the constraint bits, an X mask, or the normal form."""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .compiler import (
    ComputeLayout,
    Emitter,
    Resources,
    allocate_search,
    emit_compute,
    prepare_graph,
)
from .ir import Graph
from .language.checker import CheckedProgram
from .passes.liveness import liveness_plan
from .passes.options import LEVELS, CompileOptions
from .reversible.builder import CircuitBuilder, WireAllocator
from .reversible.ir import Block, Register, estimate_two_qubit
from .reversible.primitives import mcz


@dataclass
class OracleCircuit:
    checked: CheckedProgram
    graph: Graph
    block: Block
    search: Tuple[Register, ...]
    layout: ComputeLayout
    compute_gate_count: int
    options: CompileOptions

    @property
    def search_bits(self) -> int:
        return sum(r.width for r in self.search)

    @property
    def search_wires(self) -> List[int]:
        return [w for r in self.search for w in r.wires]

    @property
    def lowering(self) -> str:
        return self.layout.lowering

    @property
    def global_phase_dropped(self) -> bool:
        """True when the circuit applies -(-1)^f instead of (-1)^f: a constant term was
        dropped as a global phase, which is fine for Grover but not for controlled use."""
        return self.layout.global_phase_dropped

    def report(self) -> Resources:
        block = self.block
        return Resources(self.search_bits, block.n_wires, block.gate_counts(), block.depth())

    def structure(self) -> str:
        n = self.compute_gate_count
        anf = self.layout.anf or {}
        note = " up to a global phase: fine for Grover, not for controlled use"
        if not self.block.gates:
            if self.global_phase_dropped:
                return "identity" + note
            return "identity: no assignment satisfies the condition, so nothing is marked"
        phase = "; (-1)^f" + note if self.global_phase_dropped else ""
        if self.lowering == "flag":
            return f"condition computed into a flag ({n} gates), Z on the flag, uncomputed"
        if self.lowering == "direct":
            return f"constraint bits computed ({n} gates), one multi-controlled Z, uncomputed"
        if self.lowering == "mask":
            return "X mask on the search bits and one multi-controlled Z; nothing computed"
        text = ", ".join(anf.get("monomial_texts", []))
        return (
            f"algebraic normal form with {anf.get('monomials')} monomials "
            f"({len(anf.get('opaque_nodes', []))} opaque, computed with {n} gates): {text}{phase}"
        )


def mask_lowering(graph: Graph, search, checked: CheckedProgram) -> Optional[List[Tuple[int, int]]]:
    """``[(wire, required bit)]`` when the flag is a conjunction of register == constant
    tests (or != on one-bit registers), each register at most once; else None."""
    leaves = []
    stack = [graph.flag]
    while stack:
        node = graph.node(stack.pop())
        if node.op in ("all", "and"):
            stack.extend(reversed(node.args))
            continue
        leaves.append(node)
    seen = set()
    mask: List[Tuple[int, int]] = []
    for leaf in leaves:
        if leaf.op == "const":
            if leaf.value:
                continue
            return None
        if leaf.op not in ("eq", "ne"):
            return None
        a, b = (graph.node(x) for x in leaf.args)
        if a.op == "const" and b.op == "reg":
            a, b = b, a
        if a.op != "reg" or b.op != "const":
            return None
        value = b.value
        if leaf.op == "ne":
            if a.width != 1:
                return None
            value = 1 - value
        if a.name in seen:
            return None
        seen.add(a.name)
        reg = search[checked.register(a.name).index]
        for j in range(reg.width):
            mask.append((reg[j], (value >> j) & 1))
    return mask if mask else None


def emit_oracle(
    builder: CircuitBuilder, checked, graph, search, options
) -> Tuple[ComputeLayout, int]:
    """Emit the oracle into ``builder``; returns the layout and the compute gate count."""
    if options.phase == "anf":
        return _emit_cheapest(builder, checked, graph, search, options)
    if options.phase == "flag":
        with builder.record() as compute:
            layout = emit_compute(builder, checked, graph, search, options)
        count = len(builder.gates_of(compute))
        builder.z(layout.flag[0])
        builder.uncompute(compute)
        for reg in layout.workspace:
            builder.release(reg)
        builder.release(layout.flag)
        return layout, count
    if options.phase == "auto":
        mask = mask_lowering(graph, search, checked)
        if mask is not None:
            with builder.record() as prep:
                for wire, bit in mask:
                    if not bit:
                        builder.x(wire)
            mcz(builder, [wire for wire, _ in mask])
            builder.uncompute(prep)
            registers = {
                n.id: search[checked.register(n.name).index] for n in graph if n.op == "reg"
            }
            plan = liveness_plan(graph, options.keep, options)
            return ComputeLayout(None, [], registers, [], plan, {}, "mask"), len(
                builder.gates_of(prep)
            )
    emitter = Emitter(builder, checked, graph, search, options, mode="roots")
    with builder.record() as compute:
        roots = emitter.emit_roots()
    count = len(builder.gates_of(compute))
    mcz(builder, [reg[0] for reg, _ in roots])
    builder.uncompute(compute)
    for reg, temporary in reversed(roots):
        if temporary:
            builder.release(reg)
    for reg in reversed(emitter.workspace):
        builder.release(reg)
    layout = emitter.layout()
    flag = graph.node(graph.flag)  # a condition that is always true needs no gate: sign dropped
    layout.global_phase_dropped = flag.op == "const" and bool(flag.value)
    return layout, count


def _emit_cheapest(builder, checked, graph, search, options) -> Tuple[ComputeLayout, int]:
    """The mask lowering when it applies; otherwise the cheapest of the normal-form
    variants and the direct lowering by the two-qubit estimate, tried on copies."""
    from .phase import emit_anf_oracle

    mask = mask_lowering(graph, search, checked)
    if mask is not None:
        layout, count = emit_oracle(
            builder, checked, graph, search, dataclasses.replace(options, phase="auto")
        )
        layout.anf = {"decision": "mask"}
        return layout, count

    def trial(fn):
        trial_builder = copy.deepcopy(builder)
        start = len(trial_builder.gates)
        out = fn(trial_builder)
        return out, estimate_two_qubit(trial_builder.gates[start:])

    variants = [
        ("anf", False, 0),
        ("anf+cones", True, 0),
        ("anf+parity", False, 8),
        ("anf+cones+parity", True, 8),
    ]
    estimates = {}
    results = {}
    for label, cones, parity in variants:
        (layout_v, _, result_v), estimate = trial(
            lambda b, c=cones, p=parity: emit_anf_oracle(b, checked, graph, search, options, c, p)
        )
        results[label] = result_v
        if layout_v is not None:
            estimates[label] = estimate
    direct_options = dataclasses.replace(options, phase="direct")
    _, direct_estimate = trial(lambda b: emit_oracle(b, checked, graph, search, direct_options))
    best = (
        min(estimates, key=lambda l: (estimates[l], [v[0] for v in variants].index(l)))
        if estimates
        else None
    )
    if best is not None and estimates[best] <= direct_estimate:
        cones, parity = next((c, p) for l, c, p in variants if l == best)
        layout, count, _ = emit_anf_oracle(builder, checked, graph, search, options, cones, parity)
        layout.anf.update(
            decision="anf", variant=best, estimate=estimates[best], direct_estimate=direct_estimate
        )
        return layout, count
    layout, count = emit_oracle(builder, checked, graph, search, direct_options)
    reason = results["anf"].limit or "the direct lowering has the lower two-qubit estimate"
    layout.anf = {
        "decision": "direct",
        "reason": reason,
        "estimates": estimates,
        "direct_estimate": direct_estimate,
    }
    return layout, count


def build_oracle(
    checked: CheckedProgram, options: Optional[CompileOptions] = None
) -> OracleCircuit:
    options = options or LEVELS[2]
    graph = prepare_graph(checked, options)
    builder = CircuitBuilder(WireAllocator(reuse_released=options.reuse_scratch))
    search = allocate_search(builder, checked)
    layout, count = emit_oracle(builder, checked, graph, search, options)
    block = builder.finish("oracle", search, ())
    if options.peephole:
        from .passes.peephole import cleanup

        cleaned = cleanup(block.gates)
        layout.peephole_removed = len(block.gates) - len(cleaned)
        block = Block(
            block.name, cleaned, block.inputs, block.outputs, block.scratch, block.n_wires
        )
    return OracleCircuit(checked, graph, block, search, layout, count, options)
