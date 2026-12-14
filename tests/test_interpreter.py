import pytest
from conftest import X_PLUS_Y, program

from qcc import evaluate, solutions
from qcc.interpreter import assignments, decode, encode, eval_expr


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_addition_is_modulo_two_to_the_width(width):
    c = program(f"uint x : {width}; uint y : {width}; let s = x + y; require s == 0;")
    for x in range(2**width):
        for y in range(2**width):
            assert eval_expr(c.lets[0].expr, {"x": x, "y": y}) == (x + y) % (2**width)


@pytest.mark.parametrize(
    "op, fn",
    [
        ("==", lambda a, b: a == b),
        ("!=", lambda a, b: a != b),
        ("<", lambda a, b: a < b),
        ("<=", lambda a, b: a <= b),
        (">", lambda a, b: a > b),
        (">=", lambda a, b: a >= b),
    ],
)
def test_comparisons_are_unsigned(op, fn):
    c = program(f"uint x : 3; uint y : 3; require x {op} y;")
    for x in range(8):
        for y in range(8):
            assert evaluate(c, {"x": x, "y": y}) == fn(x, y)


def test_boolean_operators():
    c = program(
        "uint p : 1; uint q : 1; require (p == 1 and q == 1) or (not (p == 1) and not (q == 1));"
    )
    assert solutions(c) == [{"p": 0, "q": 0}, {"p": 1, "q": 1}]
    assert len(solutions(program("uint p : 1; uint q : 1; require p == 1 or q == 1;"))) == 3
    assert solutions(program("uint p : 1; require not p == 1;")) == [{"p": 0}]


def test_let_values_are_shared_and_evaluated_in_order():
    c = program("uint a : 3; uint b : 3; let s = a + b; let w = s == 0 and a != 0; require w;")
    assert solutions(c) == [a for a in assignments(c) if (a["a"] + a["b"]) % 8 == 0 and a["a"] != 0]


def test_encode_decode_roundtrip_and_layout():
    c = program("uint x : 2; uint y : 2; uint z : 1;")
    for k in range(32):
        assert encode(c, decode(c, k)) == k
    assert decode(c, 0b1_11_01) == {"x": 1, "y": 3, "z": 1}
    assert list(assignments(c))[:2] == [{"x": 0, "y": 0, "z": 0}, {"x": 1, "y": 0, "z": 0}]


def test_readme_example_has_exactly_two_solutions():
    c = program(X_PLUS_Y)
    assert sorted((a["x"], a["y"]) for a in solutions(c)) == [(0, 3), (1, 2)]
    assert solutions(program("")) == [{}]
