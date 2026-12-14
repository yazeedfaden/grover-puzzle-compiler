"""Compile for IBM's Torino device model with Qiskit's transpiler, count the native two-qubit
gates, and run the result locally with or without the device's noise model."""

from __future__ import annotations

import statistics
from functools import lru_cache
from typing import Dict, Iterable, Sequence

from .reversible.ir import Gate
from .search import SearchCircuit, SearchSample, candidates_from_counts
from .simulate import to_qiskit

SEEDS = (0, 1, 2)  # transpiler seeds; gate counts are the median over them


@lru_cache(maxsize=1)
def fake_torino():
    from qiskit_ibm_runtime.fake_provider import FakeTorino

    return FakeTorino()


def transpile_gates(
    gates: Iterable[Gate], n_wires: int, measure_wires: Sequence[int] = (), seed: int = 0
):
    """The circuit in Torino's native gates and connectivity (Qiskit optimisation level 1)."""
    from qiskit.transpiler import generate_preset_pass_manager

    pm = generate_preset_pass_manager(
        optimization_level=1, backend=fake_torino(), seed_transpiler=seed
    )
    return pm.run(to_qiskit(gates, n_wires, measure_wires))


def two_qubit_gates(isa) -> int:
    return sum(1 for inst in isa.data if inst.operation.num_qubits == 2)


def native_two_qubit(gates: Sequence[Gate], n_wires: int, seeds: Sequence[int] = SEEDS) -> int:
    """Median native two-qubit gate count over the transpiler seeds."""
    return int(
        statistics.median(two_qubit_gates(transpile_gates(gates, n_wires, (), s)) for s in seeds)
    )


def transpile_search(circuit: SearchCircuit, seed: int = 0):
    """The search circuit with measurements of the search register, in native gates."""
    return transpile_gates(circuit.block.gates, circuit.block.n_wires, circuit.search_wires, seed)


def counts_from_bitstrings(counts: Dict[str, int]) -> Dict[int, int]:
    """Qiskit writes classical bit 0 last, so ``int(text, 2)`` puts it back at bit 0."""
    return {int(text, 2): count for text, count in counts.items()}


def sample_native(
    circuit: SearchCircuit, isa, shots: int = 1024, seed: int = 0, noisy: bool = False
):
    """Run the native circuit on Aer, with Torino's noise model when ``noisy``."""
    from qiskit_aer import AerSimulator

    simulator = AerSimulator.from_backend(fake_torino()) if noisy else AerSimulator()
    result = simulator.run(isa, shots=shots, seed_simulator=seed).result()
    counts = counts_from_bitstrings(result.get_counts())
    source = "Torino noise model" if noisy else "noise-free run of the native circuit"
    return SearchSample(shots, seed, source, candidates_from_counts(circuit, counts))
