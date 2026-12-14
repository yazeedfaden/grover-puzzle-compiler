"""The condition as an algebraic normal form: an XOR of ANDs of register bits.

Over GF(2), ``not f = 1 ^ f``, ``f and g = f*g`` and ``f or g = f ^ g ^ f*g``; sums are
ripple-carry polynomials and comparisons the usual bit formulas. The form is built from
the graph structure, never by listing satisfying assignments. A node whose polynomial
would exceed the limits becomes an opaque variable: it is computed into a temporary by
the ordinary lowering and its flag enters the polynomial as a fresh variable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Union

from ..ir import Graph, Node

Monomial = FrozenSet[int]

MAX_MONOMIALS = 64
MAX_DEGREE = 6
MAX_WORK = 50_000  # monomial pair products across one construction
OPAQUE_BASE = 1_000_000  # variable ids above this are opaque node flags: OPAQUE_BASE + node id


class ExpansionLimit(Exception):
    def __init__(self, reason: str, node_text: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.node_text = node_text


class Polynomial:
    """An XOR of monomials, stored as a frozenset of frozensets of variable ids."""

    __slots__ = ("terms",)

    def __init__(self, terms=()):
        self.terms: FrozenSet[Monomial] = frozenset(terms)

    @classmethod
    def var(cls, v: int) -> "Polynomial":
        return cls([frozenset([v])])

    @classmethod
    def const(cls, value: int) -> "Polynomial":
        return cls([frozenset()]) if value & 1 else cls()

    def __xor__(self, other: "Polynomial") -> "Polynomial":
        return Polynomial(self.terms ^ other.terms)  # equal monomials cancel in pairs

    def __len__(self) -> int:
        return len(self.terms)

    def __eq__(self, other) -> bool:
        return isinstance(other, Polynomial) and self.terms == other.terms

    def __hash__(self) -> int:
        return hash(self.terms)

    @property
    def is_zero(self) -> bool:
        return not self.terms

    @property
    def is_one(self) -> bool:
        return self.terms == frozenset([frozenset()])

    @property
    def constant_term(self) -> bool:
        return frozenset() in self.terms

    @property
    def degree(self) -> int:
        return max((len(m) for m in self.terms), default=0)

    def __repr__(self) -> str:
        ordered = sorted(self.terms, key=lambda m: (len(m), sorted(m)))
        words = ["1" if not m else "*".join(f"v{v}" for v in sorted(m)) for m in ordered]
        return "ANF(" + " ^ ".join(words) + ")"


class Budget:
    """Work counter and limits shared across one construction."""

    def __init__(self, max_monomials=MAX_MONOMIALS, max_degree=MAX_DEGREE, max_work=MAX_WORK):
        self.max_monomials = max_monomials
        self.max_degree = max_degree
        self.max_work = max_work
        self.work = 0

    def multiply(self, f: Polynomial, g: Polynomial, text: str = "") -> Polynomial:
        if f.is_zero or g.is_zero:
            return Polynomial()
        if f.is_one:
            return g
        if g.is_one:
            return f
        self.work += len(f) * len(g)
        if self.work > self.max_work:
            raise ExpansionLimit(f"work {self.work} exceeds {self.max_work}", text)
        acc: Dict[Monomial, int] = {}
        for a in f.terms:
            for b in g.terms:
                m = a | b
                if len(m) > self.max_degree:
                    raise ExpansionLimit(f"degree {len(m)} exceeds {self.max_degree}", text)
                acc[m] = acc.get(m, 0) ^ 1
        return self.check(Polynomial(m for m, parity in acc.items() if parity), text)

    def check(self, f: Polynomial, text: str = "") -> Polynomial:
        if len(f) > self.max_monomials:
            raise ExpansionLimit(f"{len(f)} monomials exceed {self.max_monomials}", text)
        return f


@dataclass
class ANFResult:
    polynomial: Optional[Polynomial]  # None when even the top level is infeasible
    opaque: Dict[int, int]  # node id -> variable id of predicates computed into temporaries
    variables: Dict[int, int]  # variable id -> wire, for register bits
    limit: Optional[str]  # why the top level was infeasible
    opaque_reasons: Dict[int, str] = field(default_factory=dict)
    cone_choices: Dict[int, str] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.polynomial is not None

    @property
    def global_phase(self) -> bool:
        return self.polynomial is not None and self.polynomial.constant_term


class ANFBuilder:
    """Builds polynomials for graph nodes; UInt nodes are lists of bit polynomials."""

    def __init__(
        self,
        graph: Graph,
        wires_of_register,
        budget: Optional[Budget] = None,
        *,
        cone_choice: bool = False,
        node_cost=None,
    ):
        self.graph = graph
        self.wires_of_register = wires_of_register  # register name -> tuple of wires
        self.budget = budget or Budget()
        self.cone_choice = cone_choice
        self.node_cost = node_cost or (lambda node_id: 0)  # gates to compute a node clean
        self.memo: Dict[int, Union[Polynomial, List[Polynomial]]] = {}
        self.opaque: Dict[int, int] = {}
        self.opaque_reasons: Dict[int, str] = {}
        self.variables: Dict[int, int] = {}
        self.cone_choices: Dict[int, str] = {}

    def build(self) -> ANFResult:
        flag = self.graph.node(self.graph.flag)
        try:
            poly = self.boolean(flag.id, top=True)
        except ExpansionLimit as e:
            limit = f"{e.reason} at `{e.node_text}`"
            return ANFResult(None, dict(self.opaque), dict(self.variables), limit)
        return ANFResult(
            poly,
            dict(self.opaque),
            dict(self.variables),
            None,
            dict(self.opaque_reasons),
            dict(self.cone_choices),
        )

    def _make_opaque(self, node_id: int, reason: str) -> Polynomial:
        var = OPAQUE_BASE + node_id
        self.opaque[node_id] = var
        self.opaque_reasons[node_id] = reason
        poly = Polynomial.var(var)
        self.memo[node_id] = poly
        return poly

    def _phase_cost(self, poly: Polynomial) -> int:
        return sum(monomial_cost_estimate(len(m)) for m in poly.terms if m)

    def _choose_cones(self, node: Node, text: str) -> Polynomial:
        """Top-level conjunction: multiply cheap conjuncts in, keep expensive ones as flags.

        Conjuncts are taken smallest first. One joins the product inline when the
        estimated phase cost is no higher than keeping it as a computed flag; one whose
        product exceeds the limits becomes a flag instead of failing the whole form.
        """
        b = self.budget
        conjuncts = [(a, self.boolean(a)) for a in node.args]
        conjuncts.sort(key=lambda t: (len(t[1]), t[0]))
        inline_all: Optional[Polynomial] = None
        saved_work = b.work
        try:
            product = Polynomial.const(1)
            for _, poly in conjuncts:
                product = b.multiply(product, poly, text)
            inline_all = product
        except ExpansionLimit:
            b.work = saved_work
        acc = Polynomial.const(1)
        opaque_before = dict(self.opaque)
        memo_before = {a: self.memo.get(a) for a, _ in conjuncts}
        for a, poly in conjuncts:
            if a in self.opaque or self.graph.node(a).op == "const":
                acc = b.multiply(acc, poly, text)
                continue
            saved = b.work
            try:
                inline = b.multiply(acc, poly, text)
            except ExpansionLimit as e:
                b.work = saved
                acc = b.multiply(acc, self._make_opaque(a, f"over the limit: {e.reason}"), text)
                self.cone_choices[a] = f"opaque: {e.reason}"
                continue
            inline_cost = self._phase_cost(inline)
            with_flag = b.multiply(acc, Polynomial.var(OPAQUE_BASE + a), text)
            flag_cost = self._phase_cost(with_flag) + 6 * self.node_cost(a)
            if flag_cost < inline_cost:
                reason = f"cheaper as a flag by estimate: {flag_cost} vs {inline_cost}"
                acc = b.multiply(acc, self._make_opaque(a, reason), text)
                self.cone_choices[a] = f"opaque: estimate {flag_cost} < inline {inline_cost}"
            else:
                acc = inline
                self.cone_choices[a] = f"inline: estimate {inline_cost} <= flag {flag_cost}"
        chosen_flags = [a for a, _ in conjuncts if a in self.opaque and a not in opaque_before]
        hybrid_cost = self._phase_cost(acc) + sum(6 * self.node_cost(a) for a in chosen_flags)
        if inline_all is not None and self._phase_cost(inline_all) <= hybrid_cost:
            # Cancellation across conjuncts is only visible inline: the plain product wins.
            self.opaque = opaque_before
            for a, previous in memo_before.items():
                if previous is not None:
                    self.memo[a] = previous
            for a, _ in conjuncts:
                if a not in self.opaque:
                    self.opaque_reasons.pop(a, None)
                self.cone_choices[a] = "inline: the plain product is cheaper or equal"
            return inline_all
        return acc

    def boolean(self, node_id: int, top: bool = False) -> Polynomial:
        if node_id in self.memo:
            return self.memo[node_id]
        node = self.graph.node(node_id)
        text = self.graph.text(node_id)
        try:
            poly = self._boolean(node, text)
        except ExpansionLimit as e:
            if top or node.op == "const":
                raise
            poly = self._make_opaque(node_id, e.reason)
        self.memo[node_id] = poly
        return poly

    def _boolean(self, node: Node, text: str) -> Polynomial:
        op = node.op
        b = self.budget
        one = Polynomial.const(1)
        if op == "const":
            return Polynomial.const(node.value)
        if op == "not":
            return one ^ self.boolean(node.args[0])
        if op == "and":
            return b.multiply(self.boolean(node.args[0]), self.boolean(node.args[1]), text)
        if op == "or":
            f, g = self.boolean(node.args[0]), self.boolean(node.args[1])
            return b.check(f ^ g ^ b.multiply(f, g, text), text)
        if op == "all":
            if self.cone_choice and len(node.args) > 1:
                return self._choose_cones(node, text)
            acc = one
            for a in node.args:
                acc = b.multiply(acc, self.boolean(a), text)
            return acc
        x, y = self.uint(node.args[0]), self.uint(node.args[1])
        if op in ("eq", "ne"):
            poly = one
            for xi, yi in zip(x, y):
                poly = b.multiply(poly, one ^ xi ^ yi, text)
            return poly if op == "eq" else one ^ poly
        if op == "le":
            x, y = y, x  # x <= y is not (y < x)
        lt = Polynomial()
        for xi, yi in zip(x, y):  # lt_i = (not x_i) y_i  ^  (1 ^ x_i ^ y_i) lt_(i-1)
            below = b.multiply(one ^ xi, yi, text)
            lt = b.check(below ^ b.multiply(one ^ xi ^ yi, lt, text), text)
        return lt if op == "lt" else one ^ lt

    def uint(self, node_id: int) -> List[Polynomial]:
        if node_id in self.memo:
            return self.memo[node_id]
        node = self.graph.node(node_id)
        text = self.graph.text(node_id)
        if node.op == "reg":
            bits = []
            for w in self.wires_of_register(node.name):
                self.variables[w] = w
                bits.append(Polynomial.var(w))
        elif node.op == "const":
            bits = [Polynomial.const((node.value >> i) & 1) for i in range(node.width)]
        else:
            x, y = self.uint(node.args[0]), self.uint(node.args[1])
            b = self.budget
            bits = []
            carry = Polynomial()
            for i, (xi, yi) in enumerate(zip(x, y)):
                bits.append(b.check(xi ^ yi ^ carry, text))
                if i < len(x) - 1:
                    carry = b.multiply(xi, yi, text) ^ b.multiply(xi ^ yi, carry, text)
                    carry = b.check(carry, text)
        self.memo[node_id] = bits
        return bits


def evaluate_polynomial(poly: Polynomial, values: Dict[int, int]) -> int:
    total = 0
    for m in poly.terms:
        if all(values.get(v, 0) & 1 for v in m):
            total ^= 1
    return total


def monomial_cost_estimate(degree: int) -> int:
    """Rough native two-qubit cost of one monomial's phase gate, for screening only."""
    if degree <= 1:
        return 0
    if degree == 2:
        return 1
    if degree == 3:
        return 6
    return 6 * (4 * (degree - 3) + 2) + 1
