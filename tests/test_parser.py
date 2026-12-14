import pytest
from conftest import X_PLUS_Y

from qcc import ParseError, parse
from qcc.language import ast as A
from qcc.language.ast import pretty


def test_example_statements():
    prog = parse(X_PLUS_Y)
    assert [type(s).__name__ for s in prog.statements] == ["Decl", "Decl", "Require", "Require"]
    assert [(d.name, d.width) for d in prog.decls] == [("x", 2), ("y", 2)]
    first = prog.requires[0].expr
    assert isinstance(first, A.Compare) and first.op == "=="
    assert isinstance(first.left, A.Add) and first.left.left.name == "x"
    assert isinstance(first.right, A.Literal) and first.right.value == 3


def test_precedence_and_associativity():
    prog = parse("uint a:2; uint b:2; require not a == b and a + 1 + 2 <= b or a < b;")
    e = prog.requires[0].expr
    assert isinstance(e, A.Or) and isinstance(e.left, A.And)
    assert isinstance(e.left.left, A.Not) and isinstance(e.left.left.operand, A.Compare)
    cmp = e.left.right
    assert cmp.op == "<=" and isinstance(cmp.left, A.Add) and isinstance(cmp.left.left, A.Add)
    assert pretty(e) == "not a == b and a + 1 + 2 <= b or a < b"


def test_parentheses_change_shape():
    e = parse("uint a:2; require a + (1 + 2) == a;").requires[0].expr
    assert isinstance(e.left.right, A.Add) and pretty(e) == "a + (1 + 2) == a"


def test_greater_than_is_rewritten_as_less_than():
    e = parse("uint a:2; uint b:2; require a > b;").requires[0].expr
    assert e.op == "<" and e.left.name == "b" and e.right.name == "a"
    e = parse("uint a:2; uint b:2; require a >= b + 1;").requires[0].expr
    assert e.op == "<=" and isinstance(e.left, A.Add) and e.right.name == "a"


def test_literal_forms_and_comments():
    prog = parse(
        "// top\nuint a:4; // trailing\nrequire a == 0b1010; require a == 0xA; require a == 010;"
    )
    assert [r.expr.right.value for r in prog.requires] == [10, 10, 10]
    assert prog.requires[0].expr.right.text == "0b1010"


def test_let_statement_and_spans():
    prog = parse("uint abc : 2;\nlet t = abc + 1;\nrequire t == 0;")
    assert prog.lets[0].name == "t" and isinstance(prog.lets[0].expr, A.Add)
    name = prog.requires[0].expr.left
    assert (name.span.line, name.span.column, name.span.end_column) == (3, 9, 10)


def test_pretty_roundtrip():
    src = "uint a:2; uint b:2; require not (a == b or a < b) and (a + 1) + 2 <= b;"
    text = pretty(parse(src).requires[0].expr)
    again = parse(f"uint a:2; uint b:2; require {text};").requires[0].expr
    assert pretty(again) == text


@pytest.mark.parametrize(
    "source, needle, line, column",
    [
        ("uint x : 2 require x == 1;", "expected ';'", 1, 12),
        ("uint x : 2; require x == $;", "unexpected character '$'", 1, 26),
        ("uint and : 2;", "unexpected 'and'", 1, 6),
        ("uint x : 2; require x ==", "unexpected end of input", 1, 25),
        ("uint x : 2; require x < x < x;", "cannot be chained", 1, 21),
        ("uint x : 2; require x = 1;", "unexpected '='", 1, 23),
        ("uint x 2;", "expected ':'", 1, 8),
    ],
)
def test_syntax_errors_are_located(source, needle, line, column):
    with pytest.raises(ParseError) as info:
        parse(source)
    err = info.value
    assert needle in err.message and (err.span.line, err.span.column) == (line, column)
    formatted = err.format(source, "bad.qc")
    assert formatted.startswith(f"bad.qc:{line}:{column}: syntax error:") and "^" in formatted
