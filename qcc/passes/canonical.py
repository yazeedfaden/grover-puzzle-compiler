"""Canonical operand order so that `x + y` and `y + x` become the same node.

Chains of `+`, `and` and `or` are flattened (up to MAX_CHAIN operands), their constants
merged modulo 2^width, operands sorted with constants last and rebuilt left-associated.
`<` and `<=` are not symmetric and are left alone.
"""

from __future__ import annotations

from typing import List, Tuple

from ..ir import Graph, Node
from ..language.types import Bool

COMMUTATIVE = ("add", "eq", "ne", "and", "or")
ASSOCIATIVE = ("add", "and", "or")
MAX_CHAIN = 8


def canonicalize_graph(graph: Graph) -> Graph:
    new = Graph(graph.checked)
    mapping = {}
    for node in graph:
        if node.op == "reg":
            mapping[node.id] = new.add("reg", node.ty, name=node.name, span=node.span)
            new.register_nodes[node.name] = mapping[node.id]
            continue
        args = tuple(mapping[a] for a in node.args)
        mapping[node.id] = _rewrite(new, node, args)
    new.roots = [mapping[r] for r in graph.roots]
    new.lets = {name: mapping[nid] for name, nid in graph.lets.items()}
    new.flag = mapping[graph.flag]
    return new


def _key(graph: Graph, node_id: int) -> Tuple[int, int]:
    return (1 if graph.node(node_id).op == "const" else 0, node_id)


def _flatten(graph: Graph, op: str, args: Tuple[int, ...], ty) -> List[int]:
    operands: List[int] = []
    stack = list(reversed(args))
    while stack:
        node_id = stack.pop()
        node = graph.node(node_id)
        fits = len(operands) + len(stack) + len(node.args) - 1 <= MAX_CHAIN
        if node.op == op and node.ty == ty and fits:
            stack.extend(reversed(node.args))
        else:
            operands.append(node_id)
    return operands


def _rewrite(g: Graph, node: Node, args: Tuple[int, ...]) -> int:
    op, ty, span = node.op, node.ty, node.span
    if op in ASSOCIATIVE and len(args) == 2:
        operands = _flatten(g, op, args, ty)
        consts = [o for o in operands if g.node(o).op == "const"]
        others = [o for o in operands if g.node(o).op != "const"]
        if op in ("and", "or"):
            others = list(dict.fromkeys(others))
        if len(consts) >= 2:
            values = [g.node(c).value for c in consts]
            if op == "add":
                merged = sum(values) & (ty.modulus - 1)
            elif op == "and":
                merged = int(all(values))
            else:
                merged = int(any(values))
            consts = [g.add("const", ty, value=merged, span=span)]
        ordered = sorted(others, key=lambda o: _key(g, o)) + consts
        acc = ordered[0]
        for operand in ordered[1:]:
            acc = g.add(op, ty, (acc, operand), span=span)
        return acc
    if op in COMMUTATIVE and len(args) == 2:
        a, b = args
        if _key(g, b) < _key(g, a):
            a, b = b, a
        return g.add(op, Bool() if op in ("eq", "ne") else ty, (a, b), span=span)
    if op == "all":
        return g.add("all", ty, tuple(dict.fromkeys(args)), span=span)
    return g.add(op, ty, tuple(args), value=node.value, name=node.name, span=span)
