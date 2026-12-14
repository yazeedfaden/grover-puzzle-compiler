"""A small NumPy statevector simulator, the Qiskit cross-check and the QASM export.

Amplitude index ``k`` has wire ``w`` at bit ``w``, the same convention as the classical
evaluator, so the search registers decode with the front end's ``decode`` and every
helper qubit sits in the high bits.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

from .errors import ResourceLimitError
from .reversible.ir import Gate

MAX_STATEVECTOR_QUBITS = 20
_INV_SQRT2 = 1.0 / np.sqrt(2.0)


def fits(n_wires: int) -> bool:
    return n_wires <= MAX_STATEVECTOR_QUBITS


class Statevector:
    def __init__(self, n_wires: int):
        if not fits(n_wires):
            raise ResourceLimitError(
                f"a statevector over {n_wires} qubits exceeds the limit of {MAX_STATEVECTOR_QUBITS}"
            )
        self.n_wires = n_wires
        self.dim = 1 << n_wires
        self.psi = np.zeros(self.dim, dtype=np.complex128)
        self.psi[0] = 1.0
        self._index = np.arange(self.dim)

    def apply(self, gate: Gate) -> None:
        idx = self._index
        t = gate.target
        if gate.kind == "H":
            lower = idx[((idx >> t) & 1) == 0]
            upper = lower | (1 << t)
            a, b = self.psi[lower], self.psi[upper]
            self.psi[lower] = (a + b) * _INV_SQRT2
            self.psi[upper] = (a - b) * _INV_SQRT2
        elif gate.is_phase:
            mask = ((idx >> t) & 1) == 1
            for c in gate.controls:
                mask &= ((idx >> c) & 1) == 1
            self.psi[mask] *= -1.0
        else:  # X, CX, CCX permute basis labels
            mask = np.ones(self.dim, dtype=bool)
            for control in gate.controls:
                mask &= ((idx >> control) & 1) == 1
            source = idx[mask]
            self.psi[source ^ (1 << t)] = self.psi[source]

    def run(self, gates: Iterable[Gate]) -> "Statevector":
        for gate in gates:
            self.apply(gate)
        return self

    @property
    def amplitudes(self) -> np.ndarray:
        return self.psi

    def probabilities(self) -> np.ndarray:
        return np.abs(self.psi) ** 2

    def sample(self, shots: int, seed: int = 0) -> Dict[int, int]:
        """Counts of basis labels drawn from the exact distribution."""
        rng = np.random.default_rng(seed)
        probs = self.probabilities()
        draws = rng.choice(self.dim, size=shots, p=probs / probs.sum())
        return dict(Counter(int(d) for d in draws))


def to_qiskit(gates: Iterable[Gate], n_wires: int, measure_wires: Optional[Sequence[int]] = None):
    """A QuantumCircuit with one qubit per wire and, optionally, measurements of ``measure_wires``.
    Qiskit is little-endian too, so qubit ``w`` carries wire ``w`` and the conventions agree."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import ZGate

    n_clbits = len(measure_wires) if measure_wires else 0
    qc = QuantumCircuit(n_wires, n_clbits)
    for gate in gates:
        if gate.kind == "MCZ":
            qc.append(ZGate().control(len(gate.controls)), list(gate.wires))
        else:
            getattr(qc, gate.kind.lower())(*gate.wires)
    if measure_wires:
        for i, w in enumerate(measure_wires):
            qc.measure(w, i)
    return qc


def statevector_with_qiskit(gates: Iterable[Gate], n_wires: int) -> np.ndarray:
    from qiskit.quantum_info import Statevector as QiskitStatevector

    return np.asarray(QiskitStatevector(to_qiskit(gates, n_wires)).data)


def to_qasm(gates: Iterable[Gate], n_wires: int, measure_wires: Sequence[int]) -> str:
    """OpenQASM 3 text of the circuit, with multi-controlled Z gates spelled out."""
    from qiskit import qasm3, transpile

    qc = to_qiskit(gates, n_wires, measure_wires)
    basis = ["x", "h", "z", "p", "cx", "cz", "ccx", "ccz"]
    qc = transpile(qc, basis_gates=basis, optimization_level=0)
    return qasm3.dumps(qc)
