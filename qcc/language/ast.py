"""Syntax tree of the puzzle language. ``Expr.ty`` is filled in by the type checker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Union

from ..errors import Span
from .types import Type


@dataclass(eq=False, kw_only=True)
class Expr:
    span: Span
    ty: Optional[Type] = None


@dataclass(eq=False, kw_only=True)
class Literal(Expr):
    value: int
    text: str


@dataclass(eq=False, kw_only=True)
class Name(Expr):
    name: str


@dataclass(eq=False, kw_only=True)
class Add(Expr):
    left: Expr
    right: Expr


COMPARISON_OPS = ("==", "!=", "<", "<=")


@dataclass(eq=False, kw_only=True)
class Compare(Expr):
    op: str  # one of COMPARISON_OPS; ">" and ">=" are rewritten by the parser
    left: Expr
    right: Expr


@dataclass(eq=False, kw_only=True)
class And(Expr):
    left: Expr
    right: Expr


@dataclass(eq=False, kw_only=True)
class Or(Expr):
    left: Expr
    right: Expr


@dataclass(eq=False, kw_only=True)
class Not(Expr):
    operand: Expr


@dataclass(eq=False, kw_only=True)
class Decl:
    span: Span
    name: str
    width: int


@dataclass(eq=False, kw_only=True)
class Let:
    span: Span
    name: str
    expr: Expr


@dataclass(eq=False, kw_only=True)
class Require:
    span: Span
    expr: Expr


Statement = Union[Decl, Let, Require]


@dataclass(eq=False, kw_only=True)
class Program:
    statements: list
    source: str
    filename: str = "<source>"

    @property
    def decls(self) -> list:
        return [s for s in self.statements if isinstance(s, Decl)]

    @property
    def lets(self) -> list:
        return [s for s in self.statements if isinstance(s, Let)]

    @property
    def requires(self) -> list:
        return [s for s in self.statements if isinstance(s, Require)]


def children(expr: Expr) -> tuple:
    if isinstance(expr, (Add, Compare, And, Or)):
        return (expr.left, expr.right)
    if isinstance(expr, Not):
        return (expr.operand,)
    return ()


def walk(expr: Expr) -> Iterator[Expr]:
    yield expr
    for child in children(expr):
        yield from walk(child)


_PRECEDENCE = {Or: 1, And: 2, Not: 3, Compare: 4, Add: 5, Literal: 6, Name: 6}


def pretty(expr: Expr) -> str:
    """Render an expression back to source form with minimal parentheses."""
    if isinstance(expr, Literal):
        return expr.text
    if isinstance(expr, Name):
        return expr.name
    if isinstance(expr, Not):
        return "not " + _wrap(expr.operand, 3, False)
    if isinstance(expr, Add):
        return f"{_wrap(expr.left, 5, False)} + {_wrap(expr.right, 5, True)}"
    if isinstance(expr, Compare):
        return f"{_wrap(expr.left, 4, False)} {expr.op} {_wrap(expr.right, 4, True)}"
    if isinstance(expr, And):
        return f"{_wrap(expr.left, 2, False)} and {_wrap(expr.right, 2, True)}"
    if isinstance(expr, Or):
        return f"{_wrap(expr.left, 1, False)} or {_wrap(expr.right, 1, True)}"
    raise TypeError(f"not an expression: {expr!r}")


def _wrap(child: Expr, parent_precedence: int, is_right: bool) -> str:
    precedence = _PRECEDENCE[type(child)]
    text = pretty(child)
    if precedence < parent_precedence or (is_right and precedence == parent_precedence):
        return f"({text})"
    return text
