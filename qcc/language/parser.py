"""Parse source text into the syntax tree, with spans and readable syntax errors."""

from __future__ import annotations

from pathlib import Path

from lark import Lark, Token, Tree
from lark.exceptions import UnexpectedCharacters, UnexpectedEOF, UnexpectedToken

from ..errors import ParseError, Span
from . import ast as A

GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")

_PARSER = Lark(
    GRAMMAR_PATH.read_text(encoding="utf-8"),
    parser="lalr",
    propagate_positions=True,
    start="start",
)

_TERMINAL_NAMES = {
    "SEMICOLON": "';'",
    "COLON": "':'",
    "EQUAL": "'='",
    "PLUS": "'+'",
    "LPAR": "'('",
    "RPAR": "')'",
    "CMP_OP": "a comparison operator",
    "INT": "an integer",
    "NAME": "a name",
    "AND": "'and'",
    "OR": "'or'",
    "NOT": "'not'",
    "UINT": "'uint'",
    "LET": "'let'",
    "REQUIRE": "'require'",
    "$END": "end of input",
}

_FLIPPED_COMPARISONS = {">": "<", ">=": "<="}


def parse(source: str, filename: str = "<source>") -> A.Program:
    """Parse ``source``; raises ParseError with a span on malformed input."""
    try:
        tree = _PARSER.parse(source)
    except UnexpectedCharacters as e:
        char = source[e.pos_in_stream] if e.pos_in_stream < len(source) else ""
        raise ParseError(
            f"unexpected character {char!r}", Span(e.line, e.column, e.line, e.column + 1)
        ) from None
    except UnexpectedEOF as e:
        raise ParseError(
            "unexpected end of input" + _expected(e.expected), _end_span(source)
        ) from None
    except UnexpectedToken as e:
        token = e.token
        expected = _expected(getattr(e, "accepts", None) or e.expected)
        if token.type == "$END":
            raise ParseError("unexpected end of input" + expected, _end_span(source)) from None
        raise ParseError(
            f"unexpected {_describe(token)}" + expected, Span.from_token(token)
        ) from None
    statements = [_build_statement(child) for child in tree.children]
    return A.Program(statements=statements, source=source, filename=filename)


def parse_file(path) -> A.Program:
    path = Path(path)
    return parse(path.read_text(encoding="utf-8"), filename=str(path))


def _expected(names) -> str:
    if not names:
        return ""
    shown = sorted(_TERMINAL_NAMES.get(n, f"'{n.lower()}'") for n in names)
    return "; expected " + ", ".join(shown)


def _describe(token: Token) -> str:
    if token.type == "NAME":
        return f"name '{token}'"
    if token.type == "INT":
        return f"integer '{token}'"
    return f"'{token}'"


def _end_span(source: str) -> Span:
    lines = source.splitlines() or [""]
    last = len(lines)
    column = len(lines[-1]) + 1
    return Span(last, column, last, column + 1)


def _int(token: Token) -> int:
    text = str(token)
    return int(text, 0) if text[:2] in ("0b", "0x") else int(text, 10)


def _build_statement(tree: Tree):
    span = Span.from_meta(tree.meta)
    if tree.data == "decl":
        name, width = tree.children
        return A.Decl(span=span, name=str(name), width=_int(width))
    if tree.data == "let_stmt":
        name, expr = tree.children
        return A.Let(span=span, name=str(name), expr=_build_expr(expr))
    (expr,) = tree.children
    return A.Require(span=span, expr=_build_expr(expr))


def _build_expr(node: Tree) -> A.Expr:
    kind = node.data
    if kind == "literal":
        (token,) = node.children
        return A.Literal(span=Span.from_token(token), value=_int(token), text=str(token))
    if kind == "name":
        (token,) = node.children
        return A.Name(span=Span.from_token(token), name=str(token))
    span = Span.from_meta(node.meta)
    if kind == "add":
        left, right = node.children
        return A.Add(span=span, left=_build_expr(left), right=_build_expr(right))
    if kind == "compare":
        left, op, right = node.children
        op = str(op)
        left_expr, right_expr = _build_expr(left), _build_expr(right)
        if op in _FLIPPED_COMPARISONS:  # a > b is written as b < a from here on
            op = _FLIPPED_COMPARISONS[op]
            left_expr, right_expr = right_expr, left_expr
        return A.Compare(span=span, op=op, left=left_expr, right=right_expr)
    if kind == "chained_compare":
        raise ParseError(
            "comparisons cannot be chained",
            span,
            hint="write `a < b and b < c` instead of `a < b < c`",
        )
    if kind == "and_expr":
        left, right = node.children
        return A.And(span=span, left=_build_expr(left), right=_build_expr(right))
    if kind == "or_expr":
        left, right = node.children
        return A.Or(span=span, left=_build_expr(left), right=_build_expr(right))
    (operand,) = node.children
    return A.Not(span=span, operand=_build_expr(operand))
