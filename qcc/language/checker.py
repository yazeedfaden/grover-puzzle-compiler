"""Type checking: names, declarations, width inference, literal bounds and diagnostics."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Union

from ..errors import Diagnostic, ResourceLimitError, Span, TypeCheckError
from ..interpreter import eval_expr
from . import ast as A
from .ast import pretty
from .types import MAX_WIDTH, MIN_WIDTH, Bool, UInt

MAX_SEARCH_BITS = 10


@dataclass(frozen=True)
class RegisterInfo:
    """A declared search register and its place in the search-register layout."""

    name: str
    width: int
    index: int  # declaration order
    offset: int  # bit position of this register's least significant bit
    span: Span

    @property
    def size(self) -> int:
        return 1 << self.width

    @property
    def mask(self) -> int:
        return self.size - 1


@dataclass
class CheckedProgram:
    program: A.Program
    registers: List[RegisterInfo]
    lets: List[A.Let]
    requires: List[A.Require]
    diagnostics: List[Diagnostic]

    @property
    def source(self) -> str:
        return self.program.source

    @property
    def filename(self) -> str:
        return self.program.filename

    @property
    def search_bits(self) -> int:
        return sum(r.width for r in self.registers)

    @property
    def domain_size(self) -> int:
        return 1 << self.search_bits

    def register(self, name: str) -> RegisterInfo:
        for r in self.registers:
            if r.name == name:
                return r
        raise KeyError(name)

    def rule_text(self) -> str:
        """The whole condition as one expression: every constraint joined with `and`."""
        if not self.requires:
            return "true"
        parts = []
        for req in self.requires:
            text = pretty(req.expr)
            parts.append(f"({text})" if isinstance(req.expr, A.Or) else text)
        return " and ".join(parts)

    def additions(self) -> List[A.Add]:
        found = []
        for stmt in self.program.statements:
            if isinstance(stmt, (A.Let, A.Require)):
                found.extend(n for n in A.walk(stmt.expr) if isinstance(n, A.Add))
        return found


class _WidthVar:
    """Union-find node for width inference. ``width`` is None while unknown."""

    __slots__ = ("parent", "width")

    def __init__(self, width: Optional[int] = None):
        self.parent = self
        self.width = width


def _find(v: _WidthVar) -> _WidthVar:
    while v.parent is not v:
        v.parent = v.parent.parent
        v = v.parent
    return v


def _unify(a: _WidthVar, b: _WidthVar) -> bool:
    a, b = _find(a), _find(b)
    if a is b:
        return True
    if a.width is not None and b.width is not None and a.width != b.width:
        return False
    if a.width is None:
        a.parent = b
    else:
        b.parent = a
    return True


class _Checker:
    def __init__(self, program: A.Program, max_search_bits: int):
        self.program = program
        self.max_search_bits = max_search_bits
        self.env: Dict[str, Union[RegisterInfo, A.Let]] = {}
        self.registers: List[RegisterInfo] = []
        self.lets: List[A.Let] = []
        self.requires: List[A.Require] = []
        self.diagnostics: List[Diagnostic] = []
        self.vars: Dict[int, _WidthVar] = {}  # id(expr) -> width variable of UInt-typed nodes
        self.bool_nodes: Set[int] = set()

    def run(self) -> CheckedProgram:
        for stmt in self.program.statements:
            if isinstance(stmt, A.Decl):
                self._declare(stmt)
            elif isinstance(stmt, A.Let):
                self._let(stmt)
            else:
                self._require(stmt)
        if not self.registers:
            self._warn("program declares no register; the search space is one empty assignment")
        if not self.requires:
            self._warn("program has no require statement; every assignment satisfies it")
        return CheckedProgram(
            self.program, self.registers, self.lets, self.requires, self.diagnostics
        )

    def _declare(self, decl: A.Decl) -> None:
        if not MIN_WIDTH <= decl.width <= MAX_WIDTH:
            raise TypeCheckError(
                f"register width must be between {MIN_WIDTH} and {MAX_WIDTH} bits, "
                f"got {decl.width}",
                decl.span,
            )
        self._check_fresh(decl.name, decl.span)
        offset = sum(r.width for r in self.registers)
        total = offset + decl.width
        if total > self.max_search_bits:
            raise ResourceLimitError(
                f"declaring '{decl.name}' brings the search register to {total} bits; "
                f"the limit is {self.max_search_bits}",
                decl.span,
                hint="reduce the register widths",
            )
        info = RegisterInfo(decl.name, decl.width, len(self.registers), offset, decl.span)
        self.registers.append(info)
        self.env[decl.name] = info

    def _let(self, let: A.Let) -> None:
        self._check_fresh(let.name, let.span)
        self._infer(let.expr)
        self._resolve(let.expr)
        self._emit_notes(let.expr)
        self.env[let.name] = let
        self.lets.append(let)

    def _require(self, req: A.Require) -> None:
        inferred = self._infer(req.expr)
        if not isinstance(inferred, Bool):
            text = pretty(req.expr)
            raise TypeCheckError(
                f"require expects a Boolean condition; `{text}` is an unsigned integer",
                req.expr.span,
                hint=f"compare it with a value, for example `{text} == 0`",
            )
        self._resolve(req.expr)
        self._emit_notes(req.expr)
        self.requires.append(req)

    def _check_fresh(self, name: str, span: Span) -> None:
        existing = self.env.get(name)
        if existing is None:
            return
        what = "register" if isinstance(existing, RegisterInfo) else "named expression"
        raise TypeCheckError(
            f"'{name}' is already defined as a {what} at line {existing.span.line}",
            span,
            hint="every name is defined once; choose a different name",
        )

    def _infer(self, e: A.Expr):
        if isinstance(e, A.Literal):
            v = _WidthVar()
            self.vars[id(e)] = v
            return v
        if isinstance(e, A.Name):
            binding = self.env.get(e.name)
            if binding is None:
                raise TypeCheckError(
                    f"undeclared name '{e.name}'", e.span, hint=self._suggest(e.name)
                )
            if isinstance(binding, RegisterInfo):
                v = _WidthVar(binding.width)
            else:
                ty = binding.expr.ty
                if isinstance(ty, Bool):
                    self.bool_nodes.add(id(e))
                    return Bool()
                v = _WidthVar(ty.width)
            self.vars[id(e)] = v
            return v
        if isinstance(e, A.Add):
            left = self._uint_operand(e.left, "'+'")
            right = self._uint_operand(e.right, "'+'")
            self._unify_operands(e, left, right, "'+'")
            self.vars[id(e)] = left
            return left
        if isinstance(e, A.Compare):
            opname = f"'{e.op}'"
            left = self._uint_operand(e.left, opname)
            right = self._uint_operand(e.right, opname)
            self._unify_operands(e, left, right, opname)
            self.bool_nodes.add(id(e))
            return Bool()
        if isinstance(e, (A.And, A.Or)):
            opname = "'and'" if isinstance(e, A.And) else "'or'"
            self._bool_operand(e.left, opname)
            self._bool_operand(e.right, opname)
            self.bool_nodes.add(id(e))
            return Bool()
        self._bool_operand(e.operand, "'not'")
        self.bool_nodes.add(id(e))
        return Bool()

    def _uint_operand(self, operand: A.Expr, opname: str) -> _WidthVar:
        inferred = self._infer(operand)
        if isinstance(inferred, Bool):
            raise TypeCheckError(
                f"operands of {opname} must be unsigned integers; `{pretty(operand)}` is Bool",
                operand.span,
                hint="Boolean values cannot be added or compared; combine them with `and`, "
                "`or` and `not`",
            )
        return inferred

    def _bool_operand(self, operand: A.Expr, opname: str) -> None:
        inferred = self._infer(operand)
        if not isinstance(inferred, Bool):
            text = pretty(operand)
            raise TypeCheckError(
                f"operands of {opname} must be Boolean; `{text}` is an unsigned integer",
                operand.span,
                hint=f"compare it with a value, for example `{text} != 0`",
            )

    def _unify_operands(self, e: A.Expr, left: _WidthVar, right: _WidthVar, opname: str) -> None:
        if _unify(left, right):
            return
        wl, wr = _find(left).width, _find(right).width
        raise TypeCheckError(
            f"mixed widths in {opname}: `{pretty(e.left)}` is UInt({wl}) "
            f"but `{pretty(e.right)}` is UInt({wr})",
            e.span,
            hint="there is no implicit widening; give both operands the same declared width",
        )

    def _resolve(self, e: A.Expr) -> None:
        if id(e) in self.bool_nodes:
            e.ty = Bool()
            if isinstance(e, A.Compare) and _find(self.vars[id(e.left)]).width is None:
                raise TypeCheckError(
                    f"`{pretty(e)}` compares constants only: no declared register fixes "
                    "the width of its literals",
                    e.span,
                    hint="a comparison must involve a register or a named expression "
                    "built from one",
                )
        else:
            root = _find(self.vars[id(e)])
            if root.width is None:
                raise TypeCheckError(
                    f"the width of `{pretty(e)}` cannot be inferred: it contains no "
                    "declared register",
                    e.span,
                    hint="literals take their width from the register they are combined "
                    "with, for example `x == 3 + 1`",
                )
            e.ty = UInt(root.width)
            if isinstance(e, A.Literal) and e.value > e.ty.max_value:
                raise TypeCheckError(
                    f"literal {e.text} does not fit in {root.width} bits "
                    f"(largest value is {e.ty.max_value})",
                    e.span,
                    hint=f"the width {root.width} comes from the register this literal "
                    "is combined with",
                )
        for child in A.children(e):
            self._resolve(child)

    def _emit_notes(self, e: A.Expr) -> None:
        """Point out constant sums that wrap around, since + is modulo 2^width."""
        if isinstance(e, A.Add) and not any(isinstance(n, A.Name) for n in A.walk(e)):
            unbounded = _unbounded_sum(e)
            reduced = eval_expr(e, {})
            width = e.ty.width
            if unbounded != reduced:
                self.diagnostics.append(
                    Diagnostic(
                        "note",
                        f"constant `{pretty(e)}` wraps: {unbounded} does not fit in {width} "
                        f"bits, so it is reduced modulo {1 << width} to {reduced}",
                        e.span,
                    )
                )
            return
        for child in A.children(e):
            self._emit_notes(child)

    def _warn(self, message: str) -> None:
        self.diagnostics.append(Diagnostic("warning", message, None))

    def _suggest(self, name: str) -> str:
        close = difflib.get_close_matches(name, list(self.env), n=1)
        if close:
            return f"did you mean '{close[0]}'?"
        return "declare it first with `uint NAME : WIDTH;` or `let NAME = EXPR;`"


def _unbounded_sum(e: A.Expr) -> int:
    if isinstance(e, A.Literal):
        return e.value
    return _unbounded_sum(e.left) + _unbounded_sum(e.right)


def check(program: A.Program, max_search_bits: int = MAX_SEARCH_BITS) -> CheckedProgram:
    """Type-check ``program``. Raises TypeCheckError or ResourceLimitError."""
    return _Checker(program, max_search_bits).run()
