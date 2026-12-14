"""Emitting the normal-form oracle: one controlled phase per monomial (Z, CZ, CCZ, or a
Toffoli tree above degree 3), with shared control pairs and parities factored out."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Set, Tuple

from .compiler import Emitter
from .passes.anf import OPAQUE_BASE, ANFBuilder, ANFResult, monomial_cost_estimate
from .passes.liveness import liveness_plan
from .reversible.primitives import mcz

PAIR_BASE = 2_000_000  # variable ids of factored pairs
PARITY_BASE = 3_000_000  # variable ids of parity substitutions, living on the first wire
FACTOR_PAIRS = 4


def factor_parities(
    monomials: List[frozenset], max_subs: int
) -> Tuple[List[frozenset], List[Tuple[int, int, int]]]:
    """Returns the rewritten monomials and ``(p, a, b)`` triples with ``p`` standing for
    ``a ^ b``; a substitution is taken only when it saves more than its two CX gates."""
    current = list(monomials)
    parities: List[Tuple[int, int, int]] = []
    for _ in range(max_subs):
        variables = sorted({v for m in current for v in m if v < PAIR_BASE or v >= PARITY_BASE})
        best = None
        for i, a in enumerate(variables):
            rest_a = {m - {a} for m in current if a in m}
            for b in variables[i + 1 :]:
                rest_b = {m - {b} for m in current if b in m}
                common = {m for m in rest_a & rest_b if a not in m and b not in m}
                if not common:
                    continue
                saving = sum(monomial_cost_estimate(len(m) + 1) for m in common) - 2
                if saving > 0 and (best is None or saving > best[0]):
                    best = (saving, a, b, common)
        if best is None:
            break
        _, a, b, common = best
        p = PARITY_BASE + len(parities)
        parities.append((p, a, b))
        twins = {m | {a} for m in common} | {m | {b} for m in common}
        current = [m for m in current if m not in twins] + sorted(
            (m | {p} for m in common), key=sorted
        )
    return current, parities


def plan_parity_groups(monomials, parity_of: Dict[int, Tuple[int, int]]):
    """Group monomials by the parity variables they need; count the CX toggles of that order."""

    def closure(variables) -> frozenset:
        needed = set()
        stack = [v for v in variables if v in parity_of]
        while stack:
            p = stack.pop()
            if p in needed:
                continue
            needed.add(p)
            stack.extend(v for v in parity_of[p] if v in parity_of)
        return frozenset(needed)

    groups: Dict[frozenset, List[frozenset]] = {}
    for m in monomials:
        groups.setdefault(closure(m), []).append(m)
    ordered = sorted(groups.items(), key=lambda kv: (len(kv[0]), sorted(kv[0])))
    applied: List[int] = []
    toggles = 0
    for key, _ in ordered:
        while applied and any(p not in key for p in applied):
            applied.pop()
            toggles += 1
        for p in sorted(key):
            if p not in applied:
                applied.append(p)
                toggles += 1
    return ordered, toggles + len(applied)


def factor_pairs(monomials: List[frozenset], max_pairs: int, exclude: Set[int] = frozenset()):
    """Greedy extraction of repeated control pairs into shared ancillas."""
    pairs: List[Tuple[int, frozenset]] = []
    current = list(monomials)
    for index in range(max_pairs):
        counter: Counter = Counter()
        for m in current:
            if len(m) >= 3:
                items = sorted(v for v in m if v not in exclude)
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        counter[frozenset((items[i], items[j]))] += 1
        if not counter:
            break
        pair, uses = counter.most_common(1)[0]
        if uses < 2:
            break
        saving = sum(
            monomial_cost_estimate(len(m)) - monomial_cost_estimate(len(m) - 1)
            for m in current
            if pair <= m
        )
        if saving <= 12:  # the ancilla costs one Toffoli to compute and one to uncompute
            break
        var = PAIR_BASE + index
        pairs.append((var, pair))
        current = [(m - pair) | {var} if pair <= m else m for m in current]
    return current, pairs


def emit_anf_oracle(builder, checked, graph, search, options, cone_choice=False, parity=0):
    """Emit the normal-form oracle; ``(layout, compute gate count, result)``, or
    ``(None, 0, result)`` when the expansion hits its limits."""
    node_cost = None
    if cone_choice:
        clean_cost = liveness_plan(graph, options.keep, options).clean_cost
        node_cost = lambda node_id: clean_cost.get(node_id, 0)  # noqa: E731

    def wires_of(name):
        return search[checked.register(name).index].wires

    result = ANFBuilder(graph, wires_of, cone_choice=cone_choice, node_cost=node_cost).build()
    if not result.feasible:
        return None, 0, result
    emitter = Emitter(builder, checked, graph, search, options, mode="roots")
    opaque_regs = {}
    var_to_wire: Dict[int, int] = dict(result.variables)
    monomials = [m for m in result.polynomial.terms if m]
    parities: List[Tuple[int, int, int]] = []
    if parity:
        candidate, found = factor_parities(monomials, parity)
        if found:  # accept only when the whole plan, toggles included, is cheaper
            _, toggles = plan_parity_groups(candidate, {p: (a, b) for p, a, b in found})
            before = sum(monomial_cost_estimate(len(m)) for m in monomials)
            after = sum(monomial_cost_estimate(len(m)) for m in candidate) + toggles
            if after < before:
                monomials, parities = candidate, found
    parity_of = {p: (a, b) for p, a, b in parities}
    monomials, pairs = factor_pairs(monomials, FACTOR_PAIRS, exclude=set(parity_of))
    pair_regs = []
    with builder.record() as compute:
        for node_id, var in result.opaque.items():
            opaque_regs[var] = emitter.operand(node_id)
            var_to_wire[var] = opaque_regs[var][0][0]
        for var, pair in pairs:
            a, b = sorted(pair)
            reg = builder.allocate("pair", 1)
            builder.ccx(var_to_wire[a], var_to_wire[b], reg[0])
            pair_regs.append(reg)
            var_to_wire[var] = reg[0]
    count = len(builder.gates_of(compute))
    for p, a, b in parities:
        var_to_wire[p] = var_to_wire[a]
    stats = Counter()
    ordered_groups, _ = plan_parity_groups(monomials, parity_of)
    applied: List[int] = []

    def toggle(p):
        a, b = parity_of[p]
        builder.cx(var_to_wire[b], var_to_wire[a])

    for key, group in ordered_groups:
        while applied and any(p not in key for p in applied):
            toggle(applied.pop())
        for p in sorted(key):
            if p not in applied:
                toggle(p)
                applied.append(p)
        for m in sorted(group, key=lambda m: (len(m), sorted(var_to_wire[v] for v in m))):
            wires = sorted(var_to_wire[v] for v in m)
            stats[{1: "Z", 2: "CZ", 3: "CCZ"}.get(len(wires), "tree")] += 1
            if len(wires) == 3:
                builder.ccz(*wires)
            else:
                mcz(builder, wires)
    while applied:
        toggle(applied.pop())
    builder.uncompute(compute)
    for reg in reversed(pair_regs):
        builder.release(reg)
    for reg, temporary in reversed(list(opaque_regs.values())):
        if temporary:
            builder.release(reg)
    for reg in reversed(emitter.workspace):
        builder.release(reg)
    layout = emitter.layout()
    layout.lowering = "anf"
    layout.global_phase_dropped = result.global_phase

    def text(v):
        return _var_text(v, graph, checked, search, result, dict(pairs), parity_of)

    layout.anf = {
        "monomials": len(monomials),
        "degree_histogram": dict(Counter(len(m) for m in monomials)),
        "global_phase": result.global_phase,
        "opaque_nodes": sorted(result.opaque),
        "opaque_reasons": dict(result.opaque_reasons),
        "cone_choices": dict(result.cone_choices),
        "phase_gates": dict(stats),
        "parities": [text(p) for p in parity_of],
        "factored_pairs": [text(v) for v, _ in pairs],
        "monomial_texts": [
            "*".join(text(v) for v in sorted(m, key=lambda v: var_to_wire[v])) for m in monomials
        ],
    }
    return layout, count, result


def _var_text(var, graph, checked, search, result: ANFResult, pairs, parities) -> str:
    if var >= PARITY_BASE:
        a, b = parities[var]
        return (
            "("
            + _var_text(a, graph, checked, search, result, pairs, parities)
            + "^"
            + _var_text(b, graph, checked, search, result, pairs, parities)
            + ")"
        )
    if var >= PAIR_BASE:
        inner = sorted(pairs[var])
        return (
            "("
            + "*".join(_var_text(v, graph, checked, search, result, pairs, parities) for v in inner)
            + ")"
        )
    if var >= OPAQUE_BASE:
        return "[" + graph.text(var - OPAQUE_BASE) + "]"
    wire = result.variables[var]
    for reg, info in zip(search, checked.registers):
        if wire in reg.wires:
            return f"{info.name}[{reg.wires.index(wire)}]" if reg.width > 1 else info.name
    return f"w{wire}"
