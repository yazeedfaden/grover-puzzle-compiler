"""Transpiling for IBM Torino and running the result locally, with and without noise."""

import dataclasses

import pytest
from conftest import X_PLUS_Y, example, program

from qcc import LEVELS, build_search, evaluate, simulate_search
from qcc.native import (
    counts_from_bitstrings,
    fake_torino,
    native_two_qubit,
    sample_native,
    transpile_search,
    two_qubit_gates,
)

pytest.importorskip("qiskit_ibm_runtime")
pytest.importorskip("qiskit_aer")


@pytest.fixture(scope="module")
def tiny():
    circuit = build_search(example("tiny_and.qc"))
    return circuit, transpile_search(circuit, seed=0)


def test_native_circuit_uses_only_torinos_gates(tiny):
    circuit, isa = tiny
    assert {inst.operation.name for inst in isa.data} <= set(fake_torino().target.operation_names)
    assert two_qubit_gates(isa) > 0 and {
        i.operation.name for i in isa.data if i.operation.num_qubits == 2
    } == {"cz"}
    assert isa.num_clbits == circuit.plan.search_bits


def test_noise_free_run_reproduces_the_logical_distribution():
    circuit = build_search(program(X_PLUS_Y))
    isa = transpile_search(circuit, seed=1)
    sample = sample_native(circuit, isa, shots=1000, seed=2)
    assert sum(c.count for c in sample.candidates) == 1000
    for candidate in sample.candidates:
        assert candidate.satisfies == evaluate(circuit.checked, candidate.assignment)
    assert abs(sample.observed_success - simulate_search(circuit).exact_success) < 0.05
    assert {tuple(sorted(c.assignment.items())) for c in sample.candidates if c.satisfies} == {
        (("x", 0), ("y", 3)),
        (("x", 1), ("y", 2)),
    }


def test_noisy_run_returns_rechecked_candidates(tiny):
    circuit, isa = tiny
    sample = sample_native(circuit, isa, shots=200, seed=0, noisy=True)
    assert (
        sample.shots == 200 and "noise" in sample.source and 0.0 <= sample.observed_success <= 1.0
    )
    assert all(c.satisfies == evaluate(circuit.checked, c.assignment) for c in sample.candidates)


def test_bitstring_decoding_puts_classical_bit_zero_last():
    assert counts_from_bitstrings({"01": 7, "10": 3}) == {1: 7, 2: 3}
    checked = program(
        "uint p : 1; uint q : 1; require p == 1 and q == 0;"
    )  # swapped bits would decode wrongly
    circuit = build_search(checked)
    sample = sample_native(circuit, transpile_search(circuit, seed=0), shots=300, seed=0)
    assert sample.candidates[0].assignment == {"p": 1, "q": 0} and sample.candidates[0].satisfies


def test_qiskit_diffuser_transpiles_and_stays_correct():
    circuit = build_search(
        example("x_plus_y.qc"), options=dataclasses.replace(LEVELS[2], diffuser="qiskit")
    )
    assert any(g.kind == "MCZ" for g in circuit.diffusion_gates)
    sample = sample_native(circuit, transpile_search(circuit, seed=0), shots=500, seed=3)
    assert abs(sample.observed_success - simulate_search(circuit).exact_success) < 0.07


def test_median_two_qubit_count_over_seeds():
    circuit = build_search(example("tiny_and.qc"))
    count = native_two_qubit(circuit.block.gates, circuit.block.n_wires, seeds=(0, 1, 2))
    assert count == two_qubit_gates(transpile_search(circuit, seed=0)) == 2
