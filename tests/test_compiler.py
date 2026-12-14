"""The compute circuit against the interpreter, at every level and on adversarial puzzles."""

import dataclasses

import pytest
from conftest import EXAMPLE_FILES, X_PLUS_Y, example, load, names, program

from qcc import LEVELS, build_oracle, build_search, compile_program
from qcc.compiler import prepare_graph
from qcc.reversible import read, run, write
from qcc.verify import verify_compute_circuit, verify_oracle_signs, verify_search

O0, O1, O2 = LEVELS[0], LEVELS[1], LEVELS[2]


def compiled(source, options=O0):
    return compile_program(program(source), options)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=names(EXAMPLE_FILES))
def test_every_example_compiles_and_matches_the_interpreter(path, reuse):
    checked = load(path)
    circuit = compile_program(checked, dataclasses.replace(O0, reuse_scratch=reuse))
    check = verify_compute_circuit(circuit)
    assert check.ok and check.cases == 2 * checked.domain_size


def test_search_registers_follow_the_encoding_and_the_flag_comes_next():
    circuit = compiled("uint a : 3; uint b : 1; uint c : 4;")
    for reg, info in zip(circuit.search, circuit.checked.registers):
        assert reg.wires == tuple(range(info.offset, info.offset + info.width))
    assert circuit.flag.wires == (8,)
    circuit = compiled(X_PLUS_Y)
    for k in range(16):
        x, y = k & 3, (k >> 2) & 3
        final = run(circuit.block.gates, k)
        assert read(final, circuit.flag) == int((x + y) % 4 == 3 and x < y) and final & 0b1111 == k


def test_flag_follows_the_xor_contract_and_the_inverse_clears_everything():
    circuit = compiled(X_PLUS_Y)
    k = 0b1100  # x = 0, y = 3: a solution
    assert read(run(circuit.block.gates, write(k, circuit.flag, 1)), circuit.flag) == 0
    inverse = circuit.block.inverse().gates
    assert all(run(inverse, run(circuit.block.gates, k)) == k for k in range(16))


def test_operations_on_the_same_register_twice_copy_the_operand():
    circuit = compiled(
        "uint x : 2; require x + x == 2; require x < x or x == x; require not (x != x);"
    )
    assert verify_compute_circuit(circuit).ok and circuit.layout.copies


def test_constants_are_materialised_at_o0_and_lowered_at_o1():
    circuit = compiled("uint x : 2; require x == 3;")
    const = next(n for n in circuit.graph if n.op == "const")
    reg = circuit.node_registers[const.id]
    assert sorted(
        g.target for g in circuit.block.gates if g.kind == "X" and g.target in reg.wires
    ) == sorted(reg.wires)
    lowered = compile_program(example("wraparound.qc"), O1)  # x == 3 + 1 folds to x == 0
    assert not any(lowered.graph.node(n).op == "const" for n in lowered.node_registers)
    assert lowered.layout.lowered_constants and lowered.layout.workspace_wires == 0


def test_unsatisfiable_tautology_and_empty_programs():
    unsat = compiled("uint x : 2; require x + 1 == x;")
    assert all(read(run(unsat.block.gates, k), unsat.flag) == 0 for k in range(4))
    taut = compiled("uint x : 2; require x <= 3;")
    assert all(read(run(taut.block.gates, k), taut.flag) == 1 for k in range(4))
    empty = compiled("")
    assert [g.kind for g in empty.block.gates] == ["X"]
    for circuit in (unsat, taut, empty):
        assert verify_compute_circuit(circuit).ok


def test_compilation_is_deterministic_and_node_values_are_held():
    assert compiled(X_PLUS_Y).block.gates == compiled(X_PLUS_Y).block.gates
    circuit = compiled(X_PLUS_Y)
    add = next(n for n in circuit.graph if n.op == "add")
    for k in range(16):
        assert (
            read(run(circuit.block.gates, k), circuit.node_registers[add.id])
            == ((k & 3) + (k >> 2)) % 4
        )


def test_clean_temporaries_are_recomputed_with_the_shared_policy():
    circuit = compiled(X_PLUS_Y, O1)
    graph = circuit.graph
    eq = next(n.id for n in graph if n.op == "eq")
    assert (
        circuit.block.dirty_scratch == () and circuit.layout.emitted[eq] == 2
    )  # computed, then uncomputed


def test_levels_cut_qubits_on_the_wide_examples():
    for name in ("named_expressions.qc", "three_registers.qc", "max_width.qc"):
        checked = example(name)
        q0, q1, q2 = (compile_program(checked, LEVELS[i]).block.n_wires for i in range(3))
        assert q2 <= q1 < q0, name


ADVERSARIAL = {
    "aliased_doubling": "uint x : 3; require x + x == 4;",
    "aliased_odd_impossible": "uint x : 2; require x + x == 1;",
    "nested": "uint x : 2; uint y : 2; uint z : 2; require (x + y) + z == 3; require x + z != 0;",
    "same_register_both_sides": "uint x : 3; uint y : 3; require x + y == x;",
    "sum_reused": "uint x : 3; uint y : 3; let s = x + y; require s == 5 or s == 6; require x < y;",
    "overlapping": "uint x : 2; uint y : 2; require x + y < x + 1; require y != 0;",
    "overflow_constant": "uint x : 3; require x + 7 == 1; require x + 1 != 0;",
    "width_one": "uint a : 1; uint b : 1; require a + b == 0; require a + a == 0;",
    "triple_alias": "uint x : 2; require (x + x) + x == 2;",
    "sums_both_sides": "uint x : 2; uint y : 2; uint z : 2; uint w : 2; require x + y == z + w;",
    "sums_overlap": "uint x : 2; uint y : 2; uint z : 2; require x + y == y + z;",
}
DIRECT_INPLACE = dataclasses.replace(O2, phase="direct")


@pytest.mark.parametrize("name", sorted(ADVERSARIAL))
@pytest.mark.parametrize("options", [O0, O1, O2, DIRECT_INPLACE], ids=["O0", "O1", "O2", "direct"])
def test_every_level_matches_the_interpreter_on_adversarial_arithmetic(name, options):
    checked = program(ADVERSARIAL[name])
    assert verify_compute_circuit(compile_program(checked, options)).ok
    assert verify_oracle_signs(build_oracle(checked, options)).ok
    assert verify_search(build_search(checked, options=options)).ok


def test_in_place_arithmetic_is_used_only_where_it_is_safe():
    for name in (
        "aliased_doubling",
        "aliased_odd_impossible",
        "same_register_both_sides",
        "sums_overlap",
    ):
        assert build_oracle(program(ADVERSARIAL[name]), DIRECT_INPLACE).layout.inplace == [], name
    assert build_oracle(program(ADVERSARIAL["sums_both_sides"]), DIRECT_INPLACE).layout.inplace
    circuit = compile_program(example("x_plus_y.qc"), O2)
    assert circuit.layout.inplace and not any(
        circuit.graph.node(n).op == "add" for n in circuit.node_registers
    )


def test_equality_cancellation_never_touches_order_comparisons():
    checked = program(
        "uint x : 3; uint y : 3; require x + 5 < y + 2; require x + 6 <= y; require x + 1 == y + 3;"
    )
    graph = prepare_graph(checked, O2)
    texts = {graph.text(r) for r in graph.roots}
    assert "x + 5 < y + 2" in texts and "x + 6 <= y" in texts
    assert "x == y + 2" in texts or "y + 2 == x" in texts
