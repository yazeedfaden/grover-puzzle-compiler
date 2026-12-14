"""Every check in one place: each compiled stage against the plain interpreter.

The oracle check tracks each basis state and its sign through the gates. Oracle gates are
only X, CX, CCX, Z, CZ and CCZ, so this is exact at any width and needs no statevector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .compiler import ComputeCircuit, compile_program
from .interpreter import decode, evaluate
from .language.checker import CheckedProgram
from .oracle import OracleCircuit, build_oracle
from .passes.options import LEVELS, CompileOptions
from .reversible.evaluator import apply_gate, read, run, write
from .search import SearchCircuit, build_search, simulate_search
from .simulate import fits

TOLERANCE = 1e-9


@dataclass
class Check:
    name: str
    ok: bool
    cases: int
    detail: str = ""  # the first failure, or why the check was skipped
    skipped: bool = False

    def summary(self) -> str:
        if self.skipped:
            return f"{self.name}: skipped, {self.detail}"
        if self.ok:
            return f"{self.name}: passed ({self.cases} cases)"
        return f"{self.name}: FAILED, {self.detail}"


def verify_compute_circuit(circuit: ComputeCircuit) -> Check:
    """For every assignment and both initial flag values: the flag ends as initial XOR the
    interpreter's verdict, the search registers are unchanged, released scratch is zero,
    and every kept node register holds the value the graph computes."""
    checked, graph, block = circuit.checked, circuit.graph, circuit.block
    cases = 0
    for k in range(checked.domain_size):
        assignment = decode(checked, k)
        expected = evaluate(checked, assignment)
        values = graph.evaluate(assignment)
        for initial_flag in (0, 1):
            state = write(k, circuit.flag, initial_flag)
            final = run(block.gates, state)
            cases += 1
            got = read(final, circuit.flag)
            if got != initial_flag ^ int(expected):
                return Check("compute circuit", False, cases, f"flag is {got} for {assignment}")
            for reg in circuit.search:
                if read(final, reg) != assignment[reg.name]:
                    return Check(
                        "compute circuit",
                        False,
                        cases,
                        f"register {reg.name} changed for {assignment}",
                    )
            for w in block.clean_scratch_wires:
                if (final >> w) & 1:
                    return Check(
                        "compute circuit",
                        False,
                        cases,
                        f"scratch wire {w} is dirty for {assignment}",
                    )
            for node_id, reg in circuit.node_registers.items():
                node = graph.node(node_id)
                if node.op == "reg" or node_id == graph.flag:
                    continue
                if read(final, reg) != int(values[node_id]):
                    text = graph.text(node_id)
                    return Check(
                        "compute circuit",
                        False,
                        cases,
                        f"`{text}` holds a wrong value for {assignment}",
                    )
    return Check("compute circuit", True, cases)


def track_signs(gates, label: int) -> Tuple[int, int]:
    """Follow one basis state through permutation and phase gates: (final label, sign)."""
    sign = 1
    for gate in gates:
        if gate.is_phase:
            if all((label >> w) & 1 for w in gate.wires):
                sign = -sign
        else:
            label = apply_gate(label, gate)
    return label, sign


def verify_oracle_signs(oracle: OracleCircuit) -> Check:
    """On every basis state the oracle must return the label unchanged (inputs kept, every
    helper back at zero) with the sign -1 exactly on the satisfying assignments."""
    checked = oracle.checked
    flip = -1 if oracle.global_phase_dropped else 1
    for k in range(checked.domain_size):
        label, sign = track_signs(oracle.block.gates, k)
        assignment = decode(checked, k)
        if label != k:
            return Check(
                "oracle signs", False, k + 1, f"basis state {assignment} ends as label {label}"
            )
        expected = flip * (-1 if evaluate(checked, assignment) else 1)
        if sign != expected:
            return Check(
                "oracle signs",
                False,
                k + 1,
                f"sign {sign:+d} for {assignment}, expected {expected:+d}",
            )
    return Check("oracle signs", True, checked.domain_size)


def verify_search(circuit: SearchCircuit, tolerance: float = TOLERANCE) -> Check:
    """Simulate the search iteration by iteration against sin^2((2r+1) theta), with no
    probability leaking into dirty helpers. Skipped above the statevector limit."""
    n = circuit.block.n_wires
    if not fits(n):
        return Check(
            "search simulation", True, 0, f"{n} qubits is over the statevector limit", True
        )
    simulation = simulate_search(circuit)
    cases = len(simulation.success_by_iteration)
    if simulation.max_deviation > tolerance:
        return Check(
            "search simulation",
            False,
            cases,
            f"success deviates from the formula by {simulation.max_deviation:.2e}",
        )
    if simulation.max_leakage > tolerance:
        return Check(
            "search simulation",
            False,
            cases,
            f"probability {simulation.max_leakage:.2e} in dirty helpers",
        )
    return Check("search simulation", True, cases)


def verify_program(
    checked: CheckedProgram, options: Optional[CompileOptions] = None
) -> List[Check]:
    """Compute circuit, oracle and search circuit for ``options``, each checked."""
    options = options or LEVELS[2]
    return [
        verify_compute_circuit(compile_program(checked, options)),
        verify_oracle_signs(build_oracle(checked, options)),
        verify_search(build_search(checked, options=options)),
    ]


def first_failure(checks: List[Check]) -> Optional[str]:
    for check in checks:
        if not check.ok:
            return check.summary()
    return None
