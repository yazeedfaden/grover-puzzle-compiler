"""The iteration count, the search circuit, its exact success, sampling, the extra qubit
for puzzles with too many solutions, and the search that does not know M."""

import dataclasses
import math

import numpy as np
import pytest
from conftest import EXAMPLE_FILES, ROOT, X_PLUS_Y, example, load, names, program

from qcc import LEVELS, build_search, evaluate, sample_search, simulate_search, solutions
from qcc.search import (
    best_iterations,
    circuit_measurement,
    expected_calls_known,
    formula_measurement,
    grover_theta,
    needs_padding,
    pad_program,
    plan_search,
    predicted_success,
    unknown_count_search,
    wilson_interval,
)
from qcc.simulate import Statevector, fits, statevector_with_qiskit

O2 = LEVELS[2]
BENCH = ROOT / "benchmarks"


def test_theta_and_the_success_formula():
    theta = grover_theta(2, 16)
    assert theta == pytest.approx(math.asin(math.sqrt(1 / 8)))
    assert predicted_success(0, 2, 16) == pytest.approx(1 / 8)
    assert predicted_success(2, 2, 16) == pytest.approx(math.sin(5 * theta) ** 2)
    assert predicted_success(5, 0, 8) == 0.0 and predicted_success(5, 8, 8) == 1.0


@pytest.mark.parametrize(
    "m, n, expected",
    [(1, 4, 1), (2, 16, 2), (1, 16, 3), (3, 8, 1), (1, 1024, 25), (0, 8, 0), (8, 8, 0)],
)
def test_best_iterations_known_values(m, n, expected):
    assert best_iterations(m, n) == expected


@pytest.mark.parametrize(
    "m, n", [(1, 4), (2, 16), (1, 16), (3, 8), (5, 32), (1, 1024), (100, 1024), (31, 64)]
)
def test_best_iterations_is_a_local_maximum(m, n):
    r = best_iterations(m, n)
    success = predicted_success(r, m, n)
    assert success >= predicted_success(r + 1, m, n) and (
        r == 0 or success >= predicted_success(r - 1, m, n)
    )


def test_padding_decision_and_padded_program():
    assert (
        not needs_padding(2, 16)
        and needs_padding(8, 16)
        and needs_padding(12, 16)
        and not needs_padding(16, 16)
    )
    checked = program("uint a : 2; require a < 3;")  # 3 of 4
    padded = pad_program(checked)
    assert [r.name for r in padded.registers] == ["a", "extra"] and padded.search_bits == 3
    assert len(solutions(padded)) == 3 and all(a["extra"] == 0 for a in solutions(padded))
    plan, _ = plan_search(checked)
    assert plan.padded and plan.iterations == 1 and plan.predicted_success > plan.baseline == 0.75


def test_plan_describes_itself():
    plan, _ = plan_search(program(X_PLUS_Y))
    assert (plan.solution_count, plan.domain_size, plan.iterations, plan.padded) == (
        2,
        16,
        2,
        False,
    )
    assert plan.baseline == 0.125 and plan.predicted_success == pytest.approx(0.9453, abs=1e-3)
    assert "2 solutions" in plan.describe() and "Grover iterations: 2" in plan.describe()
    with pytest.raises(ValueError):
        build_search(program(X_PLUS_Y), iterations=-1)


def test_search_gate_structure():
    circuit = build_search(program(X_PLUS_Y), options=LEVELS[0])
    r = circuit.iterations
    assert len(circuit.block.gates) == len(circuit.prep_gates) + r * len(circuit.iteration_gates)
    assert all(g.kind == "H" and g.target in circuit.search_wires for g in circuit.prep_gates)
    assert circuit.diffusion_gates[0].kind == "H" and circuit.diffusion_gates[-1].kind == "H"
    assert build_search(program(X_PLUS_Y), iterations=5).iterations == 5


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=names(EXAMPLE_FILES))
def test_exact_success_matches_the_formula(path, level):
    circuit = build_search(load(path), iterations=3, options=LEVELS[level])
    if not fits(circuit.block.n_wires):
        pytest.skip("over the statevector limit")
    simulation = simulate_search(circuit)
    assert len(simulation.success_by_iteration) == 4 and simulation.max_deviation < 1e-9
    assert simulation.max_leakage < 1e-12 and simulation.success_by_iteration[0] == pytest.approx(
        circuit.plan.baseline
    )


def test_best_iteration_beats_its_neighbours_and_overshoots_after():
    success = simulate_search(build_search(program(X_PLUS_Y), iterations=4)).success_by_iteration
    assert (
        success[2] == pytest.approx(0.9453, abs=1e-3)
        and success[2] > success[1]
        and success[2] > success[3]
    )


def test_certainty_and_the_empty_program():
    simulation = simulate_search(
        build_search(example("wraparound.qc"))
    )  # 1 of 4: one iteration is exact
    assert simulation.exact_success == pytest.approx(1.0) and np.allclose(
        simulation.distribution, [1, 0, 0, 0]
    )
    circuit = build_search(program(""))
    assert circuit.plan.iterations == 0 and simulate_search(circuit).exact_success == pytest.approx(
        1.0
    )


@pytest.mark.parametrize("diffuser", ["qiskit", "toffoli"])
def test_both_diffusers_simulate_exactly(diffuser):
    circuit = build_search(
        example("three_registers.qc"), options=dataclasses.replace(O2, diffuser=diffuser)
    )
    kinds = {g.kind for g in circuit.diffusion_gates}
    assert ("MCZ" in kinds) == (diffuser == "qiskit")
    assert simulate_search(circuit).max_deviation < 1e-9


def test_samples_are_decoded_and_rechecked():
    checked = program(X_PLUS_Y)
    circuit = build_search(checked)
    sample = sample_search(circuit, shots=2000, seed=0)
    assert sum(c.count for c in sample.candidates) == 2000
    for candidate in sample.candidates:
        assert candidate.satisfies == evaluate(checked, candidate.assignment) and set(
            candidate.assignment
        ) == {"x", "y"}
    exact = simulate_search(circuit).exact_success
    lo, hi = sample.interval
    assert abs(sample.observed_success - exact) < 0.03 and lo <= exact <= hi
    assert "solution" in sample.describe()


def test_wilson_interval():
    assert wilson_interval(0, 100)[0] == 0.0 and wilson_interval(100, 100)[1] == 1.0
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def test_own_statevector_matches_qiskit():
    circuit = build_search(program(X_PLUS_Y), options=LEVELS[1])
    own = Statevector(circuit.block.n_wires).run(circuit.block.gates).amplitudes
    assert np.allclose(
        own, statevector_with_qiskit(circuit.block.gates, circuit.block.n_wires), atol=1e-12
    )


@pytest.mark.parametrize(
    "name", ["majority_like.qc", "mixed_order_3bit.qc", "no_triple_all_ones.qc"]
)
def test_puzzles_with_too_many_solutions_get_an_extra_qubit(name):
    checked = load(BENCH / name)
    m, n = len(solutions(checked)), checked.domain_size
    assert 2 * m >= n
    circuit = build_search(checked)
    assert (
        circuit.plan.padded
        and circuit.iterations >= 1
        and circuit.program.search_bits == checked.search_bits + 1
    )
    simulation = simulate_search(circuit)
    assert simulation.max_deviation < 1e-9 and simulation.exact_success > m / n
    sample = sample_search(circuit, shots=500)
    assert set(sample.candidates[0].assignment) == {r.name for r in checked.registers}
    assert abs(sample.observed_success - simulation.exact_success) < 0.07


@pytest.mark.parametrize(
    "source, m",
    [
        ("uint p : 1; uint q : 1; require p == 1 and q == 1;", 1),
        ("uint x : 3; uint y : 3; require x + y == 5; require x == 2;", 1),
        ("uint x : 2; uint y : 2; require x < 2 and y < 2;", 4),
        ("uint x : 3; uint y : 3; require x < 4; require y < 4;", 16),
    ],
)
def test_unknown_count_search_finds_a_solution_within_the_expected_calls(source, m):
    checked = program(source)
    n = checked.domain_size
    assert len(solutions(checked)) == m
    circuit = build_search(checked, iterations=0, pad=False)
    calls = []
    for seed in range(12):
        assignments = []
        run = unknown_count_search(n, circuit_measurement(circuit, assignments), seed)
        assert run.found and evaluate(checked, assignments[-1]) and len(assignments) == run.rounds
        calls.append(run.oracle_calls)
    assert sum(calls) / len(calls) <= 4.5 * math.sqrt(n / m) + 1  # the bound of Boyer et al.


def test_unknown_count_search_from_the_formula_and_the_known_count():
    n, m = 128, 2
    runs = [unknown_count_search(n, formula_measurement(m, n), seed) for seed in range(200)]
    assert all(run.found for run in runs)
    mean = sum(run.oracle_calls for run in runs) / len(runs)
    assert expected_calls_known(m, n) < mean < 4.5 * math.sqrt(n / m)
    stuck = unknown_count_search(16, lambda j, rng: False, 0, budget=30)
    assert not stuck.found and stuck.oracle_calls >= 30 and max(stuck.iterations) < 4
    assert unknown_count_search(128, lambda j, rng: False, 0).budget == 102  # 9 sqrt(128)
    assert expected_calls_known(1, 4) == pytest.approx(2.0)


def test_iteration_counts_are_drawn_below_the_growing_bound():
    seen = set()
    for seed in range(40):
        run = unknown_count_search(64, lambda j, rng: False, seed, budget=12)
        assert run.iterations[0] == 0 and run.iterations[1] in (0, 1)  # bounds 1 and 1.2
        seen.update(run.iterations[1:3])
    assert 1 in seen  # the integers below 1.2 are 0 and 1, so 1 must show up
