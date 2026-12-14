import pytest
from conftest import program

from qcc import ResourceLimitError, TypeCheckError, check, parse
from qcc.language import ast as A
from qcc.language.types import Bool, UInt


def test_types_are_annotated():
    c = program("uint x : 2; uint y : 2; let s = x + y; require s == 3 and x < y;")
    assert c.lets[0].expr.ty == UInt(2)
    req = c.requires[0].expr
    assert req.ty == Bool() and req.left.left.ty == UInt(2)
    assert all(n.ty is not None for n in A.walk(req))


def test_register_layout():
    c = program("uint a : 3; uint b : 1; uint c : 4;")
    assert [(r.name, r.offset) for r in c.registers] == [("a", 0), ("b", 3), ("c", 4)]
    assert c.search_bits == 8 and c.domain_size == 256 and c.register("b").mask == 1


def test_literal_width_is_inferred_through_addition_and_comparison():
    c = program("uint x : 3; require 1 + x == 2 + 3;")
    literals = [n for n in A.walk(c.requires[0].expr) if isinstance(n, A.Literal)]
    assert len(literals) == 3 and all(lit.ty == UInt(3) for lit in literals)


def test_boolean_let_and_uint_let_keep_their_types():
    assert program("uint x : 2; let b = x == 1; require b or not b;").lets[0].expr.ty == Bool()
    with pytest.raises(TypeCheckError, match="mixed widths"):
        program("uint x : 2; uint y : 3; let t = x + 1; require t == y;")


def test_rule_text_and_additions():
    c = program("uint x : 2; uint y : 2; require x + y == 3; require x < y or x == y;")
    assert c.rule_text() == "x + y == 3 and (x < y or x == y)"
    assert len(c.additions()) == 1 and program("uint x : 1;").rule_text() == "true"


def test_wraparound_note():
    c = program("uint x : 2;\nrequire x == 3 + 1;")
    notes = [d for d in c.diagnostics if d.severity == "note"]
    assert len(notes) == 1 and "modulo 4" in notes[0].message and notes[0].span.line == 2
    assert not [
        d for d in program("uint x : 2; require x == 1 + 2;").diagnostics if d.severity == "note"
    ]


def test_warnings_for_empty_programs():
    assert [d.severity for d in program("").diagnostics] == ["warning", "warning"]
    assert "no require" in program("uint x : 1;").diagnostics[0].message


def test_search_bit_limit():
    source = "uint a : 4; uint b : 4; uint c : 4;"
    with pytest.raises(ResourceLimitError, match="12 bits"):
        program(source)
    assert check(parse(source), max_search_bits=12).search_bits == 12


@pytest.mark.parametrize(
    "source, needle, line, column",
    [
        ("uint x : 2; require y == 1;", "undeclared name 'y'", 1, 21),
        ("uint xray : 2; require xrey == 1;", "did you mean 'xray'", 1, 24),
        ("require t == 1; uint t : 2;", "undeclared name 't'", 1, 9),
        ("uint x : 2; uint y : 3; require x + y == 1;", "mixed widths in '+'", 1, 33),
        ("uint x : 2; require x + 7 == 1;", "literal 7 does not fit in 2 bits", 1, 25),
        ("uint x : 2; require 3 + 1 == 0;", "compares constants only", 1, 21),
        ("uint x : 2; let c = 3; require x == c;", "cannot be inferred", 1, 21),
        ("uint x : 2; require x + (x == 1) == 1;", "must be unsigned integers", 1, 26),
        ("uint x : 2; require x and x == 1;", "must be Boolean", 1, 21),
        ("uint x : 2; require x + 1;", "require expects a Boolean condition", 1, 21),
        ("uint x : 2; uint x : 3;", "already defined as a register", 1, 13),
        ("uint x : 2; let t = x; uint t : 1;", "already defined as a named expression", 1, 24),
        ("uint x : 5;", "between 1 and 4 bits, got 5", 1, 1),
    ],
)
def test_type_errors_are_located(source, needle, line, column):
    with pytest.raises(TypeCheckError) as info:
        program(source)
    err = info.value
    assert needle in err.message or (err.hint is not None and needle in err.hint)
    assert (err.span.line, err.span.column) == (line, column)
    assert err.format(source, "bad.qc").startswith(f"bad.qc:{line}:{column}: type error:")
