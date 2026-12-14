"""Command line: ``qcc check | enumerate | compile | search | native``."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Optional, Sequence

from .errors import QccError
from .interpreter import encode, solutions
from .language.ast import pretty
from .language.checker import CheckedProgram, check
from .language.parser import parse
from .oracle import build_oracle
from .passes.options import DIFFUSERS, LEVELS, CompileOptions
from .search import (
    build_search,
    circuit_measurement,
    expected_calls_known,
    sample_search,
    simulate_search,
    unknown_count_search,
)
from .simulate import fits
from .verify import first_failure, verify_program


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="qcc", description="Compile small integer puzzles into Grover search circuits."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="parse and type-check a puzzle")
    p.add_argument("file")
    p = sub.add_parser("enumerate", help="list the solutions by trying every assignment")
    p.add_argument("file")
    p = sub.add_parser("compile", help="build the search circuit and report its size")
    p.add_argument("file")
    _level(p)
    p.add_argument(
        "--best",
        action="store_true",
        help="try -O1, -O2 and both diffusers; keep the cheapest on Torino",
    )
    p.add_argument(
        "--verify", action="store_true", help="check every stage against the interpreter"
    )
    p.add_argument("--qasm", metavar="OUT", help="write the circuit as OpenQASM 3")
    p = sub.add_parser("search", help="simulate the search and sample answers")
    p.add_argument("file")
    _level(p)
    p.add_argument(
        "--unknown-count", action="store_true", help="search without using the number of solutions"
    )
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("native", help="compile for IBM Torino and count native gates")
    p.add_argument("file")
    _level(p)
    p.add_argument("--noisy", action="store_true", help="also run it with Torino's noise model")
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    checked = _load(args.file)
    if checked is None:
        return 1
    try:
        if args.command == "check":
            print_check(checked)
            return 0
        if args.command == "enumerate":
            return cmd_enumerate(checked)
        if args.command == "compile":
            return cmd_compile(checked, args)
        if args.command == "search":
            return cmd_search(checked, args)
        return cmd_native(checked, args)
    except QccError as e:
        print(e.format(checked.source, checked.filename), file=sys.stderr)
        return 1


def _level(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-O",
        dest="level",
        type=int,
        choices=sorted(LEVELS),
        default=2,
        help="optimisation level (default 2)",
    )


def _load(path: str) -> Optional[CheckedProgram]:
    try:
        source = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        print(f"{path}: cannot read file: {e}", file=sys.stderr)
        return None
    try:
        return check(parse(source, path))
    except QccError as e:
        print(e.format(source, path), file=sys.stderr)
        return None


def print_check(checked: CheckedProgram) -> None:
    print(f"{checked.filename}: OK")
    print("Registers (first declared in the low bits):")
    for r in checked.registers:
        hi = r.offset + r.width - 1
        bits = f"bit {r.offset}" if r.width == 1 else f"bits {r.offset}-{hi}"
        print(f"  {r.name:<10} uint {r.width}   {bits}")
    print(f"Search bits: {checked.search_bits}   ({checked.domain_size} assignments)")
    for let in checked.lets:
        print(f"Named expression: {let.name} = {pretty(let.expr)}   : {let.expr.ty}")
    for add in checked.additions():
        print(f"Arithmetic: {pretty(add)} is modulo {add.ty.modulus} ({add.ty.width} bits)")
    print("Constraints (all must hold):")
    for i, req in enumerate(checked.requires, 1):
        print(f"  {i}. {pretty(req.expr)}")
    print(f"Condition: {checked.rule_text()}")
    for d in checked.diagnostics:
        print(d.format(checked.source, checked.filename))


def cmd_enumerate(checked: CheckedProgram) -> int:
    found = solutions(checked)
    print(f"{checked.filename}: {len(found)} of {checked.domain_size} assignments are solutions")
    for a in found:
        k = encode(checked, a)
        values = ", ".join(f"{name}={value}" for name, value in a.items())
        print(f"  {values:<30} encoding {k} ({k:0{checked.search_bits}b})")
    return 0


def best_candidates():
    """-O1 and -O2 with each diffuser: what ``--best`` chooses between."""
    levels = (LEVELS[1], LEVELS[2])
    return [
        (o.level_name, d, dataclasses.replace(o, diffuser=d)) for o in levels for d in DIFFUSERS
    ]


def cmd_compile(checked: CheckedProgram, args) -> int:
    from .native import native_two_qubit

    options = LEVELS[args.level]
    circuit = build_search(checked, options=options)
    if args.best:
        print("Candidates (native two-qubit gates on Torino, median of three transpiler seeds):")
        best = None
        for name, diffuser, candidate in best_candidates():
            trial = build_search(checked, options=candidate)
            count = native_two_qubit(trial.block.gates, trial.block.n_wires)
            print(f"  {name} with the {diffuser} diffuser: {count}")
            if best is None or count < best[0]:
                best = (count, trial)
        circuit = best[1]
        options = circuit.options
        print(f"Chosen: {options.level_name} with the {options.diffuser} diffuser")
    print(circuit.plan.describe())
    print(f"Options: {options.describe()}")
    oracle = build_oracle(circuit.program, options)
    print(f"Oracle: {oracle.structure()}")
    print(f"Oracle circuit: {oracle.report().describe()}")
    print(f"Search circuit: {circuit.report().describe()}")
    if args.verify:
        checks = verify_program(checked, options)
        for c in checks:
            print("  " + c.summary())
        failure = first_failure(checks)
        print("Verification: " + ("pass" if failure is None else "FAILED"))
        if failure is not None:
            return 1
    if args.qasm:
        from .simulate import to_qasm

        Path(args.qasm).write_text(
            to_qasm(circuit.block.gates, circuit.block.n_wires, circuit.search_wires),
            encoding="utf-8",
        )
        print(f"Wrote {args.qasm}")
    return 0


def cmd_search(checked: CheckedProgram, args) -> int:
    options = LEVELS[args.level]
    if args.unknown_count:
        return cmd_unknown_count(checked, options, args.seed)
    circuit = build_search(checked, options=options)
    print(circuit.plan.describe())
    print(f"Search circuit: {circuit.report().describe()}")
    if not fits(circuit.block.n_wires):
        print(f"Simulation skipped: {circuit.block.n_wires} qubits is over the statevector limit")
        return 0
    print(simulate_search(circuit).describe())
    print(sample_search(circuit, args.shots, args.seed).describe())
    return 0


def cmd_unknown_count(checked: CheckedProgram, options: CompileOptions, seed: int) -> int:
    circuit = build_search(checked, iterations=0, options=options, pad=False)
    if not fits(circuit.block.n_wires):
        print(f"Simulation skipped: {circuit.block.n_wires} qubits is over the statevector limit")
        return 0
    title = f"{checked.filename}: {checked.domain_size} assignments"
    print(f"{title}; the number of solutions is not used")
    assignments = []
    measure = circuit_measurement(circuit, assignments)
    run = unknown_count_search(checked.domain_size, measure, seed)
    print("  round  iterations  measured                      check")
    for i, (j, assignment, hit) in enumerate(zip(run.iterations, assignments, run.hits), 1):
        values = ", ".join(f"{k}={v}" for k, v in assignment.items()) or "(empty)"
        print(f"  {i:<6} {j:<11} {values:<29} {'solution' if hit else 'not a solution'}")
    if not run.found:
        print(
            f"Gave up after {run.rounds} rounds and {run.oracle_calls} oracle calls, the budget "
            f"of 9 sqrt(N) = {run.budget}; the puzzle may have no solution"
        )
        return 0
    print(
        f"Found a solution after {run.rounds} rounds and {run.oracle_calls} oracle calls "
        "(iterations plus one check per round)."
    )
    m = circuit.plan.solution_count
    known = expected_calls_known(m, checked.domain_size)
    print(f"For comparison, knowing M = {m} costs {known:.1f} calls on average.")
    return 0


def cmd_native(checked: CheckedProgram, args) -> int:
    from .native import sample_native, transpile_search, two_qubit_gates

    circuit = build_search(checked, options=LEVELS[args.level])
    print(circuit.plan.describe())
    print(f"Search circuit: {circuit.report().describe()}")
    native = [transpile_search(circuit, seed) for seed in (0, 1, 2)]
    counts = sorted(two_qubit_gates(isa) for isa in native)
    depth = native[0].depth(lambda inst: inst.operation.num_qubits == 2)
    print(f"Torino: {counts[1]} native two-qubit gates (median of seeds 0, 1, 2: {counts})")
    print(f"Two-qubit depth {depth} (seed 0)")
    if args.noisy:
        sample = sample_native(circuit, native[0], args.shots, args.seed, noisy=True)
        print(sample.describe())
        ideal = simulate_search(circuit).exact_success if fits(circuit.block.n_wires) else None
        ideal_text = f"{ideal:.4f}" if ideal is not None else "not simulated"
        guess = circuit.plan.baseline
        print(
            f"Ideal success {ideal_text}, noisy {sample.observed_success:.4f}, guessing {guess:.4f}"
        )
    return 0
