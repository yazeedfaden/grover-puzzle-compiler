"""Folding, canonical order, liveness and the gate-level cleanup."""

import random

import numpy as np
import pytest
from conftest import ALL_FILES, X_PLUS_Y, example, load, names, program

from qcc import LEVELS, compile_program
from qcc.compiler import prepare_graph
from qcc.interpreter import assignments, evaluate
from qcc.ir import build_graph
from qcc.passes import CompileOptions, fold_graph, liveness_plan
from qcc.passes.canonical import canonicalize_graph
from qcc.passes.liveness import evaluate_keep_set, lifetime_plan
from qcc.passes.peephole import cleanup, cleanup_segments, commutes
from qcc.reversible import CCX, CCZ, CX, CZ, Gate, H, X, Z
from qcc.simulate import Statevector

O2 = LEVELS[2]


def folded_text(source, cancel=False):
    g = fold_graph(build_graph(program(source)), cancel_addends=cancel)
    return g.text(g.flag)


@pytest.mark.parametrize(
    "source, text",
    [
        ("uint x : 2; require x + 0 == 1;", "x == 1"),
        ("uint x : 2; require x == 3 + 1;", "x == 0"),
        ("uint x : 2; require x <= 3;", "true"),
        ("uint x : 2; require x < 0;", "false"),
        ("uint x : 3; require x <= 3;", "x <= 3"),
        ("uint x : 2; require x == x;", "true"),
        ("uint x : 2; require x < x;", "false"),
        ("uint x : 2; require not not x == 1;", "x == 1"),
        ("uint x : 2; require x == 1 and x <= 3;", "x == 1"),
        ("uint x : 2; require x == 1 or x <= 3;", "true"),
        ("uint x : 2; require x == 1 or x < 0;", "x == 1"),
        ("uint x : 2; require x <= 3; require x == 2;", "x == 2"),
        ("uint x : 2; require x < 0; require x == 2;", "false"),
        ("uint x : 2; uint y : 2; require x + y == 3; require x < y;", "x + y == 3 and x < y"),
    ],
)
def test_fold_rules(source, text):
    assert folded_text(source) == text


def test_cancellation_of_constant_addends_is_modular_and_equality_only():
    assert folded_text("uint x : 4; uint y : 4; require x + 2 == y + 9;", True) == "x == y + 7"
    assert folded_text("uint x : 2; require x + 3 == 1;", True) == "x == 2"  # 1 - 3 is 2 modulo 4
    assert folded_text("uint x : 2; uint y : 2; require x + 1 != y + 1;", True) == "x != y"
    assert folded_text("uint x : 4; uint y : 4; require x + 2 < y + 9;", True) == "x + 2 < y + 9"
    assert folded_text("uint x : 4; uint y : 4; require x + 2 == y + 9;") == "x + 2 == y + 9"


EXTRA = [
    "uint x : 2; uint y : 2; require x + 0 + y == 3 + 0; require not not (x < y);",
    "uint a : 3; uint b : 3; require (a == b or a <= 7) and not (b < 0); require a + 1 + 2 == b;",
    "uint x : 4; require x == 15 + 1; require x <= 15;",
    "uint x : 2; let t = x + 1; let u = t == 2; require u or not u;",
]


@pytest.mark.parametrize("source", EXTRA + names(ALL_FILES))
def test_fold_and_canonical_preserve_the_solutions(source):
    files = {p.name: p for p in ALL_FILES}
    checked = load(files[source]) if source.endswith(".qc") else program(source)
    for graph in (
        fold_graph(build_graph(checked), cancel_addends=True),
        fold_graph(canonicalize_graph(build_graph(checked)), cancel_addends=True),
    ):
        for assignment in assignments(checked):
            assert graph.satisfied(assignment) == evaluate(checked, assignment)


def canonical(source):
    return canonicalize_graph(build_graph(program(source)))


def test_commutative_spellings_share_one_node():
    g = canonical("uint x:3; uint y:3; require x + y == 4; require y + x != 2; require 4 == x + y;")
    assert len([n for n in g if n.op == "add"]) == 1 and len([n for n in g if n.op == "eq"]) == 1
    assert all(g.node(n.args[1]).op == "const" for n in g if n.op in ("eq", "ne"))


def test_constants_merge_under_the_modular_width():
    g = canonical("uint x : 2; require x + 3 + 3 == 0;")
    root = g.node(g.node(g.flag).args[0]) if g.node(g.flag).op == "all" else g.node(g.flag)
    add = g.node(root.args[0])
    assert g.node(add.args[1]).value == 2  # 3 + 3 is 6, which is 2 modulo 4


def test_boolean_chains_are_deduplicated_and_order_comparisons_left_alone():
    g = fold_graph(
        canonical("uint p:1; uint q:1; require (p == 1 or q == 1) or (q == 1 or p == 1);")
    )
    assert g.text(g.flag) in ("p == 1 or q == 1", "q == 1 or p == 1")
    g = canonical("uint x:2; uint y:2; require x < y; require y < x;")
    assert len([n for n in g if n.op == "lt"]) == 2


def test_liveness_policies():
    graph = build_graph(example("named_expressions.qc"))
    assert liveness_plan(graph, "shared").keep == {graph.flag, graph.lets["sum"]}
    assert liveness_plan(graph, "all").keep == {n.id for n in graph if n.op != "reg"}
    assert liveness_plan(graph, "threshold:1000").keep == {graph.flag, graph.lets["sum"]}
    with pytest.raises(ValueError):
        liveness_plan(graph, "bogus")
    with pytest.raises(ValueError):
        CompileOptions(keep="bogus")


def test_shared_constants_are_not_kept_and_dead_code_is_not_emitted():
    graph = build_graph(example("max_width.qc"))
    zero = next(n for n in graph if n.op == "const" and n.value == 0)
    plan = liveness_plan(graph, "shared")
    assert plan.consumers[zero.id] == 2 and zero.id not in plan.keep
    dead = program("uint x : 2; let unused = x + 1; require x == 1;")
    with_dead = compile_program(dead, LEVELS[0])
    without = compile_program(program("uint x : 2; require x == 1;"), LEVELS[0])
    assert with_dead.block.gate_counts() == without.block.gate_counts()


def test_lifetime_plan_never_loses_to_its_seeds_and_is_deterministic():
    for path in ALL_FILES:
        graph = prepare_graph(load(path), O2)
        reachable = liveness_plan(graph, "shared", O2).reachable
        plan = lifetime_plan(graph, 20, O2)
        g_plan, q_plan, _ = evaluate_keep_set(graph, reachable, set(plan.keep) - {graph.flag}, O2)
        for policy in ("shared", "all", "threshold:16"):
            keep = set(liveness_plan(graph, policy, O2).keep) - {graph.flag}
            g, q = evaluate_keep_set(graph, reachable, keep, O2)[:2]
            if q <= 20:
                assert q_plan <= 20 and g_plan <= g, (path.name, policy)
        assert plan.keep == lifetime_plan(graph, 20, O2).keep


def test_commutation_rules_are_by_wires_and_kinds():
    assert commutes(X(0), X(1)) and commutes(Z(0), CZ(0, 1)) and commutes(CCZ(0, 1, 2), CZ(2, 3))
    assert commutes(Z(0), CX(0, 1)) and not commutes(Z(1), CX(0, 1))
    assert commutes(CZ(0, 1), CCX(0, 1, 2)) and not commutes(CZ(1, 2), CCX(0, 1, 2))
    assert commutes(CX(0, 2), CX(1, 2)) and not commutes(CX(0, 1), CX(1, 2))
    assert not commutes(H(0), X(0)) and commutes(H(0), CX(1, 2))


def _random_gates(rng, n_wires, count):
    gates = []
    for _ in range(count):
        kind = rng.choice(["X", "CX", "CCX", "Z", "CZ", "CCZ", "H"])
        wires = rng.sample(
            range(n_wires), {"X": 1, "Z": 1, "H": 1, "CX": 2, "CZ": 2, "CCX": 3, "CCZ": 3}[kind]
        )
        gates.append(Gate(kind, tuple(wires[:-1]), wires[-1]))
    return gates


@pytest.mark.parametrize("seed", range(25))
def test_cleanup_preserves_the_unitary_on_random_circuits(seed):
    rng = random.Random(seed)
    gates = _random_gates(rng, 5, 24)
    for _ in range(8):  # duplicate some gates so that exact pairs exist
        i = rng.randrange(len(gates))
        gates.insert(rng.randrange(i, len(gates) + 1), gates[i])
    cleaned = cleanup(gates)
    assert len(cleaned) <= len(gates)
    prep = [H(w) for w in range(5)] + _random_gates(rng, 5, 6)
    before = Statevector(5).run(prep + gates).amplitudes
    after = Statevector(5).run(prep + cleaned).amplitudes
    assert np.allclose(before, after, atol=1e-12)


def test_cleanup_cancels_through_commuting_gates_only():
    assert cleanup([X(0), Z(1), X(0)]) == [Z(1)]
    assert cleanup([CX(0, 1), Z(0), CX(0, 1)]) == [Z(0)]
    assert cleanup([CX(0, 1), Z(1), CX(0, 1)]) == [CX(0, 1), Z(1), CX(0, 1)]
    assert cleanup([X(0), CZ(1, 2), CZ(1, 2), X(0)]) == [] and cleanup([X(0), X(0), X(0)]) == [X(0)]
    assert cleanup_segments([[X(0), Z(1)], [X(0), X(0)]]) == [(X(0), Z(1)), ()]


@pytest.mark.parametrize("path", ALL_FILES, ids=names(ALL_FILES))
def test_cleanup_never_adds_gates(path):
    checked = load(path)
    plain = compile_program(checked, CompileOptions(**{**O2.__dict__, "peephole": False}))
    cleaned = compile_program(checked, O2)
    assert len(cleaned.block.gates) <= len(plain.block.gates)
    assert cleaned.layout.peephole_removed == len(plain.block.gates) - len(cleaned.block.gates)
