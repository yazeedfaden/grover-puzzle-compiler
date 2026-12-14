"""Constant folding and Boolean simplification on the typed graph.

Every rule is checked against the interpreter in the tests. Sums of constants fold
modulo 2^width, comparisons with the register bounds fold to true or false, and
with ``cancel_addends`` a constant addend is cancelled from both sides of an
equality (valid because adding a constant is a bijection modulo 2^width).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from ..ir import Graph, Node
from ..language.types import Bool


def fold_graph(graph: Graph, cancel_addends: bool = False) -> Graph:
    folded = Graph(graph.checked)
    mapping: Dict[int, int] = {}
    for node in graph:
        if node.op == "reg":
            mapping[node.id] = folded.add("reg", node.ty, name=node.name, span=node.span)
            folded.register_nodes[node.name] = mapping[node.id]
            continue
        args = tuple(mapping[a] for a in node.args)
        mapping[node.id] = _rewrite(folded, node, args, cancel_addends)
    folded.roots = [mapping[r] for r in graph.roots]
    folded.lets = {name: mapping[nid] for name, nid in graph.lets.items()}
    folded.flag = mapping[graph.flag]
    return folded


def _const_value(graph: Graph, node_id: int) -> Optional[int]:
    node = graph.node(node_id)
    return node.value if node.op == "const" else None


def _split_add_const(graph: Graph, node_id: int) -> Optional[Tuple[int, int]]:
    """``(u, k)`` when the node is ``u + k`` with exactly one constant operand."""
    node = graph.node(node_id)
    if node.op != "add":
        return None
    u, v = node.args
    cu, cv = _const_value(graph, u), _const_value(graph, v)
    if cv is not None and cu is None:
        return u, cv
    if cu is not None and cv is None:
        return v, cu
    return None


def _cancel_addends(g: Graph, a: int, b: int) -> Tuple[int, int]:
    modulus = g.node(a).ty.modulus
    ty = g.node(a).ty
    sa, sb = _split_add_const(g, a), _split_add_const(g, b)
    left_value, right_value = _const_value(g, a), _const_value(g, b)
    if sa is not None and right_value is not None:  # u + k == c  ->  u == c - k
        u, k = sa
        return u, g.add("const", ty, value=(right_value - k) % modulus, span=g.node(b).span)
    if sb is not None and left_value is not None:  # c == v + k  ->  c - k == v
        v, k = sb
        return g.add("const", ty, value=(left_value - k) % modulus, span=g.node(a).span), v
    if sa is not None and sb is not None:  # u + k1 == v + k2  ->  u == v + (k2 - k1)
        u, k1 = sa
        v, k2 = sb
        delta = (k2 - k1) % modulus
        if delta == 0:
            return u, v
        span = g.node(b).span
        return u, g.add("add", ty, (v, g.add("const", ty, value=delta, span=span)), span=span)
    return a, b


def _bool_const(graph: Graph, value: bool, span) -> int:
    return graph.add("const", Bool(), value=int(value), span=span)


def _rewrite(g: Graph, node: Node, args: Tuple[int, ...], cancel_addends: bool) -> int:
    op, span = node.op, node.span
    if op == "const":
        return g.add("const", node.ty, value=node.value, span=span)

    if op == "add":
        a, b = args
        left_value, right_value = _const_value(g, a), _const_value(g, b)
        if left_value is not None and right_value is not None:
            value = (left_value + right_value) & (node.ty.modulus - 1)
            return g.add("const", node.ty, value=value, span=span)
        if right_value == 0:
            return a
        if left_value == 0:
            return b
        return g.add("add", node.ty, (a, b), span=span)

    if op in ("eq", "ne", "lt", "le"):
        a, b = args
        if op in ("eq", "ne") and cancel_addends:
            a, b = _cancel_addends(g, a, b)
        left_value, right_value = _const_value(g, a), _const_value(g, b)
        if left_value is not None and right_value is not None:
            result = {
                "eq": left_value == right_value,
                "ne": left_value != right_value,
                "lt": left_value < right_value,
                "le": left_value <= right_value,
            }[op]
            return _bool_const(g, result, span)
        if a == b:
            return _bool_const(g, op in ("eq", "le"), span)
        top = g.node(a).ty.max_value
        if op == "lt" and (right_value == 0 or left_value == top):
            return _bool_const(g, False, span)
        if op == "le" and (right_value == top or left_value == 0):
            return _bool_const(g, True, span)
        return g.add(op, Bool(), (a, b), span=span)

    if op == "not":
        (a,) = args
        left_value = _const_value(g, a)
        if left_value is not None:
            return _bool_const(g, not left_value, span)
        inner = g.node(a)
        if inner.op == "not":
            return inner.args[0]
        return g.add("not", Bool(), (a,), span=span)

    if op in ("and", "or"):
        a, b = args
        left_value, right_value = _const_value(g, a), _const_value(g, b)
        if left_value is not None and right_value is not None:
            both = (left_value and right_value) if op == "and" else (left_value or right_value)
            return _bool_const(g, both, span)
        if a == b:
            return a
        if op == "and":
            if left_value == 1:
                return b
            if right_value == 1:
                return a
            if left_value == 0 or right_value == 0:
                return _bool_const(g, False, span)
        else:
            if left_value == 0:
                return b
            if right_value == 0:
                return a
            if left_value == 1 or right_value == 1:
                return _bool_const(g, True, span)
        return g.add(op, Bool(), (a, b), span=span)

    remaining = []  # op == "all": drop true conjuncts, collapse on a false one
    for a in args:
        left_value = _const_value(g, a)
        if left_value == 1:
            continue
        if left_value == 0:
            return _bool_const(g, False, span)
        if a not in remaining:
            remaining.append(a)
    if not remaining:
        return _bool_const(g, True, span)
    if len(remaining) == 1:
        return remaining[0]
    return g.add("all", Bool(), tuple(remaining), span=span)
