"""Measure every benchmark puzzle and write the numbers the figures and the README use.

results/benchmarks.csv       one row per puzzle: sizes, native two-qubit gates per level
                             and per diffuser, the --best choice, Qiskit's PhaseOracleGate
                             for the same truth table, ideal and noisy success on Torino
results/grover_success.json  success against iterations for two puzzles
results/unknown_m.json       oracle calls against M for the search that does not know M

Usage: python scripts/run_benchmarks.py [--shots 1024] [--no-noisy]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qcc import (
    LEVELS,
    build_oracle,
    build_search,
    check,
    parse,
    simulate_search,
    solutions,
)  # noqa: E402
from qcc.cli import best_candidates  # noqa: E402
from qcc.interpreter import decode, evaluate  # noqa: E402
from qcc.native import (
    SEEDS,
    fake_torino,
    native_two_qubit,
    sample_native,
    transpile_search,
    two_qubit_gates,
)  # noqa: E402
from qcc.search import expected_calls_known, formula_measurement, unknown_count_search  # noqa: E402

RESULTS = ROOT / "results"


def load(path):
    return check(parse(path.read_text(encoding="utf-8"), path.name))


def phase_oracle_two_qubit(checked, seeds=SEEDS):
    """Qiskit's PhaseOracleGate given the puzzle's truth table over the search bits,
    transpiled for Torino like our circuits. Returns None when Qiskit cannot build it."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PhaseOracleGate
    from qiskit.quantum_info import Statevector
    from qiskit.transpiler import generate_preset_pass_manager

    bits = [f"{r.name}{i}" for r in checked.registers for i in range(r.width)]
    minterms = []
    for k in range(checked.domain_size):
        if evaluate(checked, decode(checked, k)):
            minterms.append(
                "(" + " & ".join(b if (k >> i) & 1 else f"~{b}" for i, b in enumerate(bits)) + ")"
            )
    if not minterms or len(minterms) == checked.domain_size:
        return None
    gate = PhaseOracleGate(" | ".join(minterms), var_order=bits)
    qc = QuantumCircuit(checked.search_bits)
    qc.h(range(checked.search_bits))
    qc.append(gate, range(checked.search_bits))
    amplitudes = Statevector(qc).data * np.sqrt(checked.domain_size)
    for k in range(checked.domain_size):  # same signs as the interpreter, up to one global phase
        expected = -1 if evaluate(checked, decode(checked, k)) else 1
        if (
            abs(
                amplitudes[k]
                - amplitudes[0] * expected * (-1 if evaluate(checked, decode(checked, 0)) else 1)
            )
            > 1e-6
        ):
            raise AssertionError(
                f"PhaseOracle disagrees with the interpreter on {checked.filename}"
            )
    counts = []
    for seed in seeds:
        pm = generate_preset_pass_manager(
            optimization_level=1, backend=fake_torino(), seed_transpiler=seed
        )
        plain = QuantumCircuit(checked.search_bits)
        plain.append(gate, range(checked.search_bits))
        counts.append(two_qubit_gates(pm.run(plain.decompose(reps=3))))
    return int(statistics.median(counts))


def benchmark_row(path, shots, noisy):
    checked = load(path)
    m, n = len(solutions(checked)), checked.domain_size
    row = {
        "program": path.stem,
        "search_bits": checked.search_bits,
        "assignments": n,
        "solutions": m,
    }
    circuits = {level: build_search(checked, options=LEVELS[level]) for level in (0, 1, 2)}
    row["qubits"] = circuits[2].block.n_wires
    row["iterations"] = circuits[2].iterations
    row["padded"] = int(circuits[2].plan.padded)
    for level, circuit in circuits.items():
        row[f"o{level}_2q"] = native_two_qubit(circuit.block.gates, circuit.block.n_wires)
    best = None
    for name, diffuser, options in best_candidates():
        circuit = build_search(checked, options=options)
        count = native_two_qubit(circuit.block.gates, circuit.block.n_wires)
        if name == "O2" and diffuser == "toffoli":
            row["o2_toffoli_2q"] = count  # the -O2 circuit with the own Toffoli-tree diffuser
        if best is None or count < best[0]:
            best = (count, f"{name} {diffuser}")
    row["best_2q"], row["best_choice"] = best
    oracle = build_oracle(checked, LEVELS[2])
    row["o2_oracle_2q"] = native_two_qubit(oracle.block.gates, oracle.block.n_wires)
    row["o2_oracle_lowering"] = oracle.lowering
    try:
        row["phaseoracle_2q"] = phase_oracle_two_qubit(checked)
    except Exception as e:  # a synthesis that Qiskit cannot do is a missing point, not a crash
        print(f"  PhaseOracle unavailable for {path.name}: {e}")
        row["phaseoracle_2q"] = None
    row["ideal_success"] = round(simulate_search(circuits[2]).exact_success, 6)
    row["guess"] = round(m / n, 6)
    if noisy:
        sample = sample_native(
            circuits[2], transpile_search(circuits[2], seed=0), shots, 0, noisy=True
        )
        row["noisy_shots"], row["noisy_successes"] = sample.shots, sample.successes
        row["noisy_success"] = round(sample.observed_success, 6)
    else:
        row["noisy_shots"] = row["noisy_successes"] = row["noisy_success"] = None
    return row


def grover_success_curves(max_iterations=12):
    out = {}
    for name in ("x_plus_y", "three_registers"):
        checked = load(ROOT / "examples" / f"{name}.qc")
        circuit = build_search(checked, iterations=max_iterations)
        simulation = simulate_search(circuit)
        out[name] = {
            "solutions": circuit.plan.solution_count,
            "assignments": circuit.plan.domain_size,
            "best_iterations": build_search(checked).iterations,
            "success": [round(s, 6) for s in simulation.success_by_iteration],
        }
    return out


def unknown_count_costs(search_bits=7, runs=400):
    n = 1 << search_bits
    rows = []
    for m in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
        calls = [
            unknown_count_search(n, formula_measurement(m, n), seed).oracle_calls
            for seed in range(runs)
        ]
        rows.append(
            {
                "solutions": m,
                "known": round(expected_calls_known(m, n), 3),
                "unknown_mean": round(statistics.mean(calls), 3),
                "unknown_stderr": round(statistics.stdev(calls) / len(calls) ** 0.5, 3),
                "guessing": round(n / m, 3),
            }
        )
    return {"assignments": n, "runs": runs, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--no-noisy", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    started = time.time()
    (RESULTS / "grover_success.json").write_text(
        json.dumps(grover_success_curves(), indent=1), encoding="utf-8"
    )
    (RESULTS / "unknown_m.json").write_text(
        json.dumps(unknown_count_costs(), indent=1), encoding="utf-8"
    )
    print(f"success curves and unknown-M costs written ({time.time() - started:.0f} s)")
    rows = []
    for path in sorted((ROOT / "benchmarks").glob("*.qc")):
        t0 = time.time()
        rows.append(benchmark_row(path, args.shots, not args.no_noisy))
        print(
            f"{path.stem}: {rows[-1]['o2_2q']} two-qubit gates at -O2 ({time.time() - t0:.0f} s)",
            flush=True,
        )
    with (RESULTS / "benchmarks.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
