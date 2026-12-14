"""Which node values are kept in a register and which are recomputed where needed.

A kept node is computed once and its register stays live until the compute circuit
ends. A clean node is computed inside its consumer and uncomputed right after, so
its wires can be reused. Keeping costs qubits, recomputing costs gates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Set

from ..ir import Graph, Node

LOWERABLE_WITH_CONSTANT = ("add", "eq", "ne", "lt", "le")


@dataclass(frozen=True)
class LivenessPlan:
    policy: str
    keep: frozenset  # node ids held until the end of the compute circuit (always the flag)
    consumers: Dict[int, int]  # consumer references per node, counted over reachable nodes
    reachable: frozenset
    clean_cost: Dict[int, int] = field(default_factory=dict)
    notes: tuple = ()

    def is_kept(self, node_id: int) -> bool:
        return node_id in self.keep


def _tree(n: int) -> int:
    return 1 if n <= 2 else 2 * (n - 2) + 1


def primitive_cost(node: Node, graph: Graph, options=None) -> int:
    """Rough gate count of one emission of a node's primitive, without its operands."""
    op = node.op
    constants = bool(getattr(options, "constants", False))
    inplace = bool(getattr(options, "inplace_equality", False))
    if op in ("reg", "const"):
        return 0 if op == "reg" else bin(node.value).count("1")
    if op == "all":
        return _tree(len(node.args))
    if op == "and":
        return 1
    if op == "or":
        return 3
    if op == "not":
        return 2
    w = max(graph.node(a).width for a in node.args)
    lowered = constants and sum(1 for a in node.args if graph.node(a).op == "const") == 1
    if op == "add":
        return 3 * w if lowered else (2 if w == 1 else 8 * w - 9)
    if op in ("eq", "ne"):
        if lowered:
            base = 2 * w + _tree(w)
        else:
            base = (4 * w + _tree(w)) if inplace else (6 * w + _tree(w))
        return base + (1 if op == "ne" else 0)
    base = 3 * w if lowered else (3 if w == 1 else 6 * w - 2)
    return base + (1 if op == "le" else 0)


def _reachability(graph: Graph):
    reachable: Set[int] = set()
    stack = [graph.flag]
    while stack:
        node_id = stack.pop()
        if node_id in reachable:
            continue
        reachable.add(node_id)
        stack.extend(graph.node(node_id).args)
    consumers: Dict[int, int] = {node_id: 0 for node_id in reachable}
    for node_id in reachable:
        for arg in graph.node(node_id).args:
            consumers[arg] += 1
    return reachable, consumers


def _lowered_operand(graph: Graph, node: Node, constants: bool):
    if constants and node.op in LOWERABLE_WITH_CONSTANT and len(node.args) == 2:
        consts = [a for a in node.args if graph.node(a).op == "const"]
        if len(consts) == 1:
            return consts[0]
    return None


def evaluate_keep_set(graph: Graph, reachable, keep: Set[int], options=None):
    """Estimated (gates, qubits, clean_cost) of a keep set."""
    constants = bool(getattr(options, "constants", False))
    clean_cost: Dict[int, int] = {}
    live: Dict[int, int] = {}
    for node_id in sorted(reachable):
        node = graph.node(node_id)
        if node.op == "reg":
            clean_cost[node_id] = 0
            live[node_id] = 0
            continue
        lowered = _lowered_operand(graph, node, constants)
        cost = primitive_cost(node, graph, options)
        clean_args = [
            a for a in node.args if a != lowered and graph.node(a).op != "reg" and a not in keep
        ]
        for arg in clean_args:
            cost += 2 * clean_cost[arg]
        clean_cost[node_id] = cost
        operand_widths = sum(graph.node(a).width for a in clean_args)
        nested = max((live[a] - graph.node(a).width for a in clean_args), default=0)
        live[node_id] = node.width + operand_widths + nested
    search_bits = sum(graph.node(n).width for n in graph.register_nodes.values())
    held = sum(graph.node(n).width for n in keep if graph.node(n).op != "reg")
    peak = max((live[n] for n in list(keep) + [graph.flag] if n in live), default=0)
    gates = 2 * sum(clean_cost[n] for n in set(keep) | {graph.flag} if n in clean_cost)
    return gates, search_bits + held + peak, clean_cost


def lifetime_plan(graph: Graph, qubit_budget: int, options=None, beam_width: int = 8):
    """Beam search over keep sets: the fewest estimated gates within the qubit budget."""
    reachable, consumers = _reachability(graph)
    candidates = sorted(
        n for n in reachable if graph.node(n).op not in ("reg", "const") and n != graph.flag
    )
    shared = frozenset(n for n in candidates if consumers[n] >= 2)
    threshold = liveness_plan(graph, "threshold:16", options).keep - {graph.flag}
    seeds = [shared, frozenset(), frozenset(candidates), frozenset(threshold)]

    def score(keep):
        gates, qubits, _ = evaluate_keep_set(graph, reachable, set(keep), options)
        feasible = qubits <= qubit_budget
        return (
            0 if feasible else 1,
            gates if feasible else qubits,
            gates,
            qubits,
            tuple(sorted(keep)),
        )

    scored = {keep: score(keep) for keep in seeds}
    beam = sorted(scored, key=lambda k: scored[k])[:beam_width]
    best = beam[0]
    stale = 0
    for _ in range(len(candidates)):
        for keep in list(beam):
            for c in candidates:
                toggled = keep ^ {c}
                if toggled not in scored:
                    scored[toggled] = score(toggled)
        beam = sorted(scored, key=lambda k: scored[k])[:beam_width]
        if scored[beam[0]] < scored[best]:
            best, stale = beam[0], 0
        else:
            stale += 1
            if stale >= 2:
                break
    gates, qubits, clean_cost = evaluate_keep_set(graph, reachable, set(best), options)
    notes = (
        f"lifetime plan: {len(best)} of {len(candidates)} nodes held; "
        f"estimated {gates} gates, {qubits} qubits (budget {qubit_budget})",
    )
    return LivenessPlan(
        "plan", frozenset(best) | {graph.flag}, consumers, frozenset(reachable), clean_cost, notes
    )


def liveness_plan(graph: Graph, policy: str, options=None) -> LivenessPlan:
    if policy == "plan":
        from .options import PLAN_QUBITS

        return lifetime_plan(graph, PLAN_QUBITS, options)
    threshold = int(policy.split(":", 1)[1]) if policy.startswith("threshold:") else None
    if threshold is None and policy not in ("all", "shared"):
        raise ValueError(f"unknown keep policy {policy!r}")
    reachable, consumers = _reachability(graph)
    constants = bool(getattr(options, "constants", False))
    keep: Set[int] = {graph.flag}
    clean_cost: Dict[int, int] = {}
    for node_id in sorted(reachable):  # ascending ids are a topological order
        node = graph.node(node_id)
        if node.op == "reg":
            clean_cost[node_id] = 0
            continue
        lowered = _lowered_operand(graph, node, constants)
        cost = primitive_cost(node, graph, options)
        for arg in node.args:
            if arg == lowered or graph.node(arg).op == "reg" or arg in keep:
                continue
            cost += 2 * clean_cost[arg]
        clean_cost[node_id] = cost
        if node_id == graph.flag:
            continue
        shared = node.op != "const" and consumers[node_id] >= 2
        if policy == "all" or (policy == "shared" and shared):
            keep.add(node_id)
        elif threshold is not None and (shared or cost > threshold):
            keep.add(node_id)
    return LivenessPlan(policy, frozenset(keep), consumers, frozenset(reachable), clean_cost)
