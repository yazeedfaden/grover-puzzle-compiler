"""The algebraic normal form against the interpreter, and the two factoring tricks."""

import pytest
from conftest import ALL_FILES, EXAMPLES, ROOT, example, load, names, program

from qcc import LEVELS, build_oracle
from qcc.interpreter import assignments, evaluate
from qcc.ir import build_graph
from qcc.passes.anf import (
    OPAQUE_BASE,
    ANFBuilder,
    Budget,
    ExpansionLimit,
    Polynomial,
    evaluate_polynomial,
)
from qcc.passes.fold import fold_graph
from qcc.phase import PARITY_BASE, factor_pairs, factor_parities
from qcc.reversible.ir import estimate_two_qubit
from qcc.verify import verify_oracle_signs


def test_gf2_identities():
    b = Budget()
    x, y, one = Polynomial.var(0), Polynomial.var(1), Polynomial.const(1)
    assert b.multiply(x, x) == x and (x ^ x).is_zero
    assert (one ^ x) == Polynomial([frozenset(), frozenset([0])])
    or_xy = x ^ y ^ b.multiply(x, y)
    for vx in (0, 1):
        for vy in (0, 1):
            assert evaluate_polynomial(or_xy, {0: vx, 1: vy}) == (vx | vy)
    assert repr(or_xy) == "ANF(v0 ^ v1 ^ v0*v1)"


def test_limits_raise_structured_errors():
    b = Budget(max_monomials=2, max_degree=2, max_work=100)
    x, y, z = (Polynomial.var(i) for i in range(3))
    with pytest.raises(ExpansionLimit, match="degree 3"):
        b.multiply(b.multiply(x, y), z)
    with pytest.raises(ExpansionLimit, match="monomials exceed 2"):
        b.check(x ^ y ^ z)


def anf_of(checked, budget=None, **kw):
    graph = fold_graph(build_graph(checked))
    wires = {r.name: tuple(range(r.offset, r.offset + r.width)) for r in checked.registers}
    return graph, ANFBuilder(graph, lambda name: wires[name], budget, **kw).build()


@pytest.mark.parametrize("path", ALL_FILES, ids=names(ALL_FILES))
def test_normal_form_evaluates_like_the_interpreter_on_every_assignment(path):
    checked = load(path)
    graph, result = anf_of(checked, Budget(4096, 12, 5_000_000))
    assert result.feasible, result.limit
    for assignment in assignments(checked):
        values = {}
        for reg in checked.registers:
            for i in range(reg.width):
                values[reg.offset + i] = (assignment[reg.name] >> i) & 1
        node_values = graph.evaluate(assignment)
        for node_id, var in result.opaque.items():
            values[var] = int(node_values[node_id])
        assert evaluate_polynomial(result.polynomial, values) == int(evaluate(checked, assignment))


def test_boolean_puzzles_expand_to_the_expected_polynomials():
    _, result = anf_of(example("boolean_mix.qc"))
    assert {tuple(sorted(m)) for m in result.polynomial.terms} == {(0,), (0, 2), (1, 2), (0, 1)}
    _, result = anf_of(load(ROOT / "benchmarks" / "wide_boolean.qc"))
    assert {tuple(sorted(m)) for m in result.polynomial.terms} == {
        (0, 2),
        (1, 3),
        (0, 2, 3),
        (0, 1, 3),
    }
    assert not result.global_phase and not result.opaque


def test_tight_limits_make_predicates_opaque_or_the_form_infeasible():
    checked = example("x_plus_y.qc")
    _, result = anf_of(checked, Budget(max_monomials=4, max_degree=3))
    assert (
        result.feasible and result.opaque and all(v >= OPAQUE_BASE for v in result.opaque.values())
    )
    _, result = anf_of(checked, Budget(max_monomials=1, max_degree=1))
    assert not result.feasible and "exceed" in result.limit


def test_constant_conditions():
    _, result = anf_of(load(EXAMPLES / "edge_cases" / "tautology.qc"))
    assert result.polynomial.is_one and result.global_phase
    _, result = anf_of(load(EXAMPLES / "edge_cases" / "unsatisfiable.qc"))
    assert result.polynomial.is_zero


def test_pair_factoring_lowers_degrees():
    monomials = [
        frozenset({0, 1, 2}),
        frozenset({0, 1, 3}),
        frozenset({0, 1, 2, 3}),
        frozenset({2, 3}),
    ]
    rewritten, pairs = factor_pairs(monomials, 4)
    assert (
        len(pairs) == 1 and pairs[0][1] == frozenset({0, 1}) and max(len(m) for m in rewritten) == 3
    )
    assert factor_pairs(monomials, 0) == (monomials, [])


def test_parity_substitution_preconditions():
    a, b, c, d, e = 1, 2, 3, 4, 5
    rewritten, parities = factor_parities(
        [frozenset({a, c, d}), frozenset({b, c, d}), frozenset({e})], 4
    )
    assert len(parities) == 1 and parities[0][1:] == (a, b) and parities[0][0] >= PARITY_BASE
    assert sorted(rewritten, key=len) == [frozenset({e}), frozenset({parities[0][0], c, d})]
    assert factor_parities([frozenset({a, b}), frozenset({a, c})], 4)[1] == []
    assert factor_parities([frozenset({a}), frozenset({b})], 4)[1] == []  # Z gates are free anyway


def test_parity_substitution_shrinks_an_equality_oracle():
    checked = program("uint x : 2; uint y : 2; uint z : 1; require x == y; require z == 1;")
    oracle = build_oracle(checked, LEVELS[2])
    assert oracle.lowering == "anf" and oracle.layout.anf["parities"] == [
        "(x[0]^y[0])",
        "(x[1]^y[1])",
    ]
    assert oracle.layout.anf["monomials"] == 4  # eight monomials without the substitution
    assert verify_oracle_signs(oracle).ok
    plain = build_oracle(checked, LEVELS[1])
    assert estimate_two_qubit(oracle.block.gates) < estimate_two_qubit(plain.block.gates)
