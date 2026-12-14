"""Every puzzle file against an independent plain-Python predicate."""

from itertools import product

import pytest
from conftest import BENCHMARK_FILES, EDGE_FILES, EXAMPLE_FILES, EXAMPLES, load, names

from qcc import ParseError, ResourceLimitError, TypeCheckError, check, parse, solutions

PREDICATES = {
    "x_plus_y.qc": lambda a: (a["x"] + a["y"]) % 4 == 3 and a["x"] < a["y"],
    "wraparound.qc": lambda a: a["x"] == (3 + 1) % 4,
    "three_registers.qc": lambda a: (a["a"] + a["b"]) % 8 == 5
    and a["a"] != a["b"]
    and a["c"] < a["a"],
    "boolean_mix.qc": lambda a: ((a["p"] == 1) != (a["q"] == 1)) and a["r"] != a["p"],
    "max_width.qc": lambda a: (a["a"] + a["b"]) % 16 == 1 and a["a"] != 0 and a["b"] != 0,
    "named_expressions.qc": lambda a: ((a["a"] + a["b"]) % 8 in (7, 0))
    and a["a"] != a["b"]
    and a["a"] <= 5,
    "tiny_and.qc": lambda a: a["p"] == 1 and a["q"] == 1,
    "tautology.qc": lambda a: True,
    "unsatisfiable.qc": lambda a: False,
    "all_solutions.qc": lambda a: True,
    "no_solution.qc": lambda a: False,
    "contradiction.qc": lambda a: False,
    "self_compare.qc": lambda a: (a["a"] + a["b"]) % 4 == a["a"] and a["b"] == 2,
}
COUNTS = {
    "tiny_and.qc": 1,
    "x_plus_y.qc": 2,
    "wraparound.qc": 1,
    "max_width.qc": 14,
    "tautology.qc": 4,
}


def test_every_example_has_a_predicate():
    assert sorted(names(EXAMPLE_FILES + EDGE_FILES)) == sorted(PREDICATES)


@pytest.mark.parametrize("path", EXAMPLE_FILES + EDGE_FILES, ids=names(EXAMPLE_FILES + EDGE_FILES))
def test_example_matches_independent_predicate(path):
    checked = load(path)
    regs = [r.name for r in checked.registers]
    brute = []
    for values in product(*(range(2 ** checked.register(n).width) for n in regs)):
        assignment = dict(zip(regs, values))
        if PREDICATES[path.name](assignment):
            brute.append(assignment)
    found = solutions(checked)
    key = lambda a: tuple(a[n] for n in regs)  # noqa: E731
    assert sorted(map(key, found)) == sorted(map(key, brute))
    if path.name in COUNTS:
        assert len(found) == COUNTS[path.name]


@pytest.mark.parametrize("path", BENCHMARK_FILES, ids=names(BENCHMARK_FILES))
def test_every_benchmark_needs_a_search(path):
    checked = load(path)
    assert 1 <= len(solutions(checked)) < checked.domain_size


@pytest.mark.parametrize("path", EDGE_FILES, ids=names(EDGE_FILES))
def test_edge_cases_have_no_solutions_or_only_solutions(path):
    checked = load(path)
    assert len(solutions(checked)) in (0, checked.domain_size)


INVALID = {
    "undeclared.qc": (TypeCheckError, "undeclared name 'y'"),
    "mixed_width.qc": (TypeCheckError, "mixed widths"),
    "overflow_literal.qc": (TypeCheckError, "does not fit in 2 bits"),
    "missing_semicolon.qc": (ParseError, "expected ';'"),
    "chained_compare.qc": (ParseError, "cannot be chained"),
    "too_many_bits.qc": (ResourceLimitError, "12 bits"),
    "constant_only.qc": (TypeCheckError, "compares constants only"),
    "bool_in_add.qc": (TypeCheckError, "must be unsigned integers"),
    "duplicate.qc": (TypeCheckError, "already defined"),
    "bad_width.qc": (TypeCheckError, "between 1 and 4"),
    "uint_in_and.qc": (TypeCheckError, "must be Boolean"),
    "require_uint.qc": (TypeCheckError, "require expects a Boolean"),
    "forward_reference.qc": (TypeCheckError, "undeclared name 't'"),
    "keyword_name.qc": (ParseError, "unexpected 'and'"),
}


def test_every_invalid_example_is_listed():
    assert sorted(p.name for p in (EXAMPLES / "invalid").glob("*.qc")) == sorted(INVALID)


@pytest.mark.parametrize("name", sorted(INVALID))
def test_invalid_example_fails_clearly(name):
    exc, needle = INVALID[name]
    source = (EXAMPLES / "invalid" / name).read_text(encoding="utf-8")
    with pytest.raises(exc) as info:
        check(parse(source, name))
    err = info.value
    assert needle in err.message
    text = err.format(source, name)
    assert text.startswith(f"{name}:{err.span.line}:{err.span.column}:") and "^" in text
