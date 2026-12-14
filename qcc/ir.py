"""Typed expression graph: the checked program as a DAG of shared, interned nodes.

Ids are assigned in creation order, so ascending id order is a topological order.
The ``all`` node is the conjunction of the constraints: its value is the satisfying flag.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

from .errors import Span
from .language import ast as A
from .language.checker import CheckedProgram
from .language.types import Bool, Type, UInt

COMPARISONS = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le"}
SYMBOLS = {"add": "+", "eq": "==", "ne": "!=", "lt": "<", "le": "<=", "and": "and", "or": "or"}
_PRECEDENCE = {
    "or": 1,
    "and": 2,
    "all": 2,
    "not": 3,
    "eq": 4,
    "ne": 4,
    "lt": 4,
    "le": 4,
    "add": 5,
    "reg": 6,
    "const": 6,
}


@dataclass(frozen=True)
class Node:
    id: int
    op: str
    ty: Type
    args: Tuple[int, ...]
    value: Optional[int] = None  # const only
    name: Optional[str] = None  # reg only
    span: Optional[Span] = None

    @property
    def width(self) -> int:
        return self.ty.width if isinstance(self.ty, UInt) else 1

    @property
    def is_bool(self) -> bool:
        return isinstance(self.ty, Bool)


class Graph:
    def __init__(self, checked: CheckedProgram):
        self.checked = checked
        self.nodes: List[Node] = []
        self.uses: Dict[int, int] = {}
        self.register_nodes: Dict[str, int] = {}
        self.lets: Dict[str, int] = {}
        self.roots: List[int] = []
        self.flag: int = -1
        self._interned: Dict[tuple, int] = {}

    def add(
        self,
        op: str,
        ty: Type,
        args: Tuple[int, ...] = (),
        *,
        value: Optional[int] = None,
        name: Optional[str] = None,
        span: Optional[Span] = None,
    ) -> int:
        """Return the id of the node with this structure, creating it if needed."""
        key = (op, ty, tuple(args), value, name)
        existing = self._interned.get(key)
        if existing is not None:
            return existing
        node = Node(len(self.nodes), op, ty, tuple(args), value, name, span)
        self.nodes.append(node)
        self._interned[key] = node.id
        self.uses[node.id] = 0
        for arg in node.args:
            self.uses[arg] += 1
        return node.id

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self) -> Iterator[Node]:
        return iter(self.nodes)

    def node(self, node_id: int) -> Node:
        return self.nodes[node_id]

    def text(self, node_id: int) -> str:
        """Source-like text of a node with minimal parentheses."""
        node = self.nodes[node_id]
        if node.op == "reg":
            return node.name
        if node.op == "const":
            if node.is_bool:
                return "true" if node.value else "false"
            return str(node.value)
        if node.op == "not":
            return "not " + self._wrap(node.args[0], 3, False)
        if node.op == "all":
            if not node.args:
                return "true"
            return " and ".join(self._wrap(a, 2, False) for a in node.args)
        prec = _PRECEDENCE[node.op]
        left, right = node.args
        return f"{self._wrap(left, prec, False)} {SYMBOLS[node.op]} {self._wrap(right, prec, True)}"

    def _wrap(self, node_id: int, parent_prec: int, is_right: bool) -> str:
        prec = _PRECEDENCE[self.nodes[node_id].op]
        text = self.text(node_id)
        if prec < parent_prec or (is_right and prec == parent_prec):
            return f"({text})"
        return text

    def evaluate(self, assignment: Mapping[str, int]) -> List[object]:
        """Every node's value under ``assignment``, indexed by node id."""
        values: List[object] = [None] * len(self.nodes)
        for node in self.nodes:
            op = node.op
            if op == "reg":
                values[node.id] = assignment[node.name]
            elif op == "const":
                values[node.id] = node.value
            else:
                args = [values[a] for a in node.args]
                if op == "add":
                    values[node.id] = (args[0] + args[1]) & (node.ty.modulus - 1)
                elif op == "eq":
                    values[node.id] = args[0] == args[1]
                elif op == "ne":
                    values[node.id] = args[0] != args[1]
                elif op == "lt":
                    values[node.id] = args[0] < args[1]
                elif op == "le":
                    values[node.id] = args[0] <= args[1]
                elif op == "and":
                    values[node.id] = bool(args[0]) and bool(args[1])
                elif op == "or":
                    values[node.id] = bool(args[0]) or bool(args[1])
                elif op == "not":
                    values[node.id] = not args[0]
                else:
                    values[node.id] = all(bool(a) for a in args)
        return values

    def satisfied(self, assignment: Mapping[str, int]) -> bool:
        return bool(self.evaluate(assignment)[self.flag])


def build_graph(checked: CheckedProgram) -> Graph:
    """Lower a checked program to its typed expression graph."""
    graph = Graph(checked)
    env: Dict[str, int] = {}
    for reg in checked.registers:
        env[reg.name] = graph.add("reg", UInt(reg.width), name=reg.name, span=reg.span)
        graph.register_nodes[reg.name] = env[reg.name]

    def lower(e: A.Expr) -> int:
        if isinstance(e, A.Literal):
            return graph.add("const", e.ty, value=e.value, span=e.span)
        if isinstance(e, A.Name):
            return env[e.name]
        if isinstance(e, A.Add):
            return graph.add("add", e.ty, (lower(e.left), lower(e.right)), span=e.span)
        if isinstance(e, A.Compare):
            op = COMPARISONS[e.op]
            return graph.add(op, Bool(), (lower(e.left), lower(e.right)), span=e.span)
        if isinstance(e, A.And):
            return graph.add("and", Bool(), (lower(e.left), lower(e.right)), span=e.span)
        if isinstance(e, A.Or):
            return graph.add("or", Bool(), (lower(e.left), lower(e.right)), span=e.span)
        return graph.add("not", Bool(), (lower(e.operand),), span=e.span)

    for let in checked.lets:
        env[let.name] = lower(let.expr)
        graph.lets[let.name] = env[let.name]
    graph.roots = [lower(req.expr) for req in checked.requires]
    distinct_roots = tuple(dict.fromkeys(graph.roots))  # a repeated constraint is one condition
    graph.flag = graph.add("all", Bool(), distinct_roots)
    return graph
