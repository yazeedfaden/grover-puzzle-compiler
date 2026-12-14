"""Grover search: the iteration count, the circuit, exact simulation, sampling, and the
search that does not know the number of solutions in advance."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .compiler import ComputeLayout, Resources, allocate_search, prepare_graph
from .errors import Span
from .interpreter import decode, encode, evaluate, solutions
from .ir import Graph
from .language import ast as A
from .language.checker import CheckedProgram, check
from .oracle import emit_oracle
from .passes.options import LEVELS, CompileOptions
from .reversible.builder import CircuitBuilder, WireAllocator
from .reversible.ir import MCZ, Block, Gate, Register
from .reversible.primitives import mcz
from .simulate import Statevector

GROWTH = 6 / 5  # how fast the unknown-count search widens its range of iteration counts


def grover_theta(solutions: int, domain: int) -> float:
    return math.asin(math.sqrt(solutions / domain))


def predicted_success(iterations: int, solutions: int, domain: int, padded: bool = False) -> float:
    """``sin^2((2r+1) theta)``. With the extra qubit the space is ``2 domain`` and a
    measurement with the extra bit at 1 can still land on a solution, which is counted."""
    if solutions == 0:
        return 0.0
    if solutions == domain and not padded:
        return 1.0
    space = 2 * domain if padded else domain
    marked = math.sin((2 * iterations + 1) * grover_theta(solutions, space)) ** 2
    if not padded:
        return marked
    return marked + (1 - marked) * solutions / (space - solutions)


def best_iterations(solutions: int, domain: int) -> int:
    """The non-negative integer near ``pi/(4 theta) - 1/2`` with the highest success."""
    if solutions == 0 or solutions == domain:
        return 0
    centre = math.pi / (4 * grover_theta(solutions, domain)) - 0.5
    candidates = sorted({max(0, math.floor(centre)), max(0, math.ceil(centre))})
    return max(candidates, key=lambda r: (predicted_success(r, solutions, domain), -r))


def needs_padding(solutions: int, domain: int) -> bool:
    """At least half the assignments are solutions: Grover cannot amplify them."""
    return 2 * solutions >= domain and solutions < domain


def pad_program(checked: CheckedProgram) -> CheckedProgram:
    """The same puzzle with one more 1-bit register that must be 0: the solutions are
    unchanged and the search space doubles, so they are at most half of it."""
    taken = {r.name for r in checked.registers} | {let.name for let in checked.lets}
    name = "extra"
    while name in taken:
        name += "_"
    span = Span(0, 0, 0, 0)
    decl = A.Decl(span=span, name=name, width=1)
    zero = A.Literal(span=span, value=0, text="0")
    test = A.Compare(span=span, op="==", left=A.Name(span=span, name=name), right=zero)
    statements = checked.program.statements + [decl, A.Require(span=span, expr=test)]
    program = A.Program(statements=statements, source=checked.source, filename=checked.filename)
    return check(program, max_search_bits=checked.search_bits + 1)


@dataclass(frozen=True)
class SearchPlan:
    search_bits: int  # of the circuit (one more than the puzzle when padded)
    domain_size: int  # of the puzzle
    solution_count: int
    iterations: int
    requested_iterations: Optional[int]
    padded: bool

    @property
    def baseline(self) -> float:
        """Success of guessing uniformly: M/N."""
        return self.solution_count / self.domain_size

    @property
    def predicted_success(self) -> float:
        return self.success_for(self.iterations)

    def success_for(self, iterations: int) -> float:
        return predicted_success(iterations, self.solution_count, self.domain_size, self.padded)

    def describe(self) -> str:
        m, n = self.solution_count, self.domain_size
        guess = f"guessing succeeds with {self.baseline:.4f}"
        lines = [f"Search space: {n} assignments, {m} solutions ({guess})"]
        if self.padded:
            lines.append(
                f"At least half are solutions, so one extra search qubit was added: "
                f"{m} of {2 * n} states are marked"
            )
        how = "requested" if self.requested_iterations is not None else "the best count for M"
        predicted = f"predicted success {self.predicted_success:.4f}"
        lines.append(f"Grover iterations: {self.iterations} ({how}); {predicted}")
        if m == 0:
            lines.append("No solutions: nothing to amplify")
        return "\n".join(lines)


def plan_search(
    checked: CheckedProgram, iterations: Optional[int] = None, pad: Optional[bool] = None
):
    """The plan and the program the circuit is built from: padded with the extra qubit when
    at least half the assignments satisfy the puzzle, unless ``pad`` says otherwise."""
    m, n = len(solutions(checked)), checked.domain_size
    if iterations is not None and iterations < 0:
        raise ValueError("iterations must be non-negative")
    padded = needs_padding(m, n) if pad is None else pad
    program = pad_program(checked) if padded else checked
    chosen = best_iterations(m, 2 * n if padded else n) if iterations is None else iterations
    return SearchPlan(program.search_bits, n, m, chosen, iterations, padded), program


def phase_flip_all_ones(builder: CircuitBuilder, wires: Sequence[int], variant: str) -> None:
    """Sign flip of ``|1...1>``: the own Toffoli tree, or one gate left to Qiskit's synthesis."""
    if variant == "qiskit" and len(wires) > 3:
        builder.emit(MCZ(wires[:-1], wires[-1]))
    else:
        mcz(builder, list(wires))


def emit_diffusion(builder: CircuitBuilder, wires: Sequence[int], variant: str) -> None:
    """The reflection about the uniform superposition: H, X, flip |1...1>, X, H."""
    for w in wires:
        builder.h(w)
    for w in wires:
        builder.x(w)
    phase_flip_all_ones(builder, wires, variant)
    for w in wires:
        builder.x(w)
    for w in wires:
        builder.h(w)


@dataclass
class SearchCircuit:
    checked: CheckedProgram  # the puzzle
    program: CheckedProgram  # what the circuit was built from: the puzzle, or its padded copy
    graph: Graph
    plan: SearchPlan
    block: Block
    search: Tuple[Register, ...]
    layout: ComputeLayout
    prep_gates: Tuple[Gate, ...]
    oracle_gates: Tuple[Gate, ...]
    diffusion_gates: Tuple[Gate, ...]
    options: CompileOptions

    @property
    def iterations(self) -> int:
        return self.plan.iterations

    @property
    def search_wires(self) -> List[int]:
        return [w for r in self.search for w in r.wires]

    @property
    def iteration_gates(self) -> Tuple[Gate, ...]:
        return self.oracle_gates + self.diffusion_gates

    def gates_for(self, iterations: int) -> Tuple[Gate, ...]:
        return self.prep_gates + self.iteration_gates * iterations

    def report(self) -> Resources:
        block = self.block
        return Resources(self.plan.search_bits, block.n_wires, block.gate_counts(), block.depth())

    def puzzle_assignment(self, label: int) -> Dict[str, int]:
        """The puzzle's registers from a measured label of the circuit's search register."""
        values = decode(self.program, label & (self.program.domain_size - 1))
        return {r.name: values[r.name] for r in self.checked.registers}


def build_search(checked, iterations=None, options=None, pad=None) -> SearchCircuit:
    options = options or LEVELS[2]
    plan, program = plan_search(checked, iterations, pad)
    graph = prepare_graph(program, options)
    builder = CircuitBuilder(WireAllocator(reuse_released=options.reuse_scratch))
    search = allocate_search(builder, program)
    wires = [w for r in search for w in r.wires]
    with builder.record() as prep:
        for w in wires:
            builder.h(w)
    with builder.record() as oracle:
        layout, _ = emit_oracle(builder, program, graph, search, options)
    with builder.record() as diffusion:
        emit_diffusion(builder, wires, options.diffuser)
    segments = [tuple(builder.gates_of(rec)) for rec in (prep, oracle, diffusion)]
    if options.peephole:  # each segment on its own: nothing crosses a boundary
        from .passes.peephole import cleanup_segments

        before = sum(len(s) for s in segments)
        segments = cleanup_segments(segments)
        layout.peephole_removed = before - sum(len(s) for s in segments)
    prep_gates, oracle_gates, diffusion_gates = segments
    gates = prep_gates + (oracle_gates + diffusion_gates) * plan.iterations
    block = Block("search", gates, (), search, tuple(builder.released), builder.n_wires)
    return SearchCircuit(
        checked,
        program,
        graph,
        plan,
        block,
        search,
        layout,
        prep_gates,
        oracle_gates,
        diffusion_gates,
        options,
    )


@dataclass
class SearchSimulation:
    success_by_iteration: List[float]  # probability that the measured answer solves the puzzle
    predicted_by_iteration: List[float]
    leakage_by_iteration: List[float]  # probability outside the clean-helper subspace
    distribution: np.ndarray  # final probabilities over the circuit's search register

    @property
    def exact_success(self) -> float:
        return self.success_by_iteration[-1]

    @property
    def max_deviation(self) -> float:
        return max(
            abs(a - b) for a, b in zip(self.success_by_iteration, self.predicted_by_iteration)
        )

    @property
    def max_leakage(self) -> float:
        return max(self.leakage_by_iteration)

    def describe(self) -> str:
        lines = ["Exact simulation:", "  iterations  success   predicted"]
        for r, (s, p) in enumerate(zip(self.success_by_iteration, self.predicted_by_iteration)):
            lines.append(f"  {r:<11} {s:.6f}  {p:.6f}")
        lines.append(
            f"  largest deviation from sin^2((2r+1) theta): {self.max_deviation:.1e}; "
            f"largest leakage into dirty helpers: {self.max_leakage:.1e}"
        )
        return "\n".join(lines)


def _satisfaction(circuit: SearchCircuit) -> np.ndarray:
    domain = circuit.program.domain_size
    return np.array(
        [evaluate(circuit.checked, circuit.puzzle_assignment(k)) for k in range(domain)]
    )


def simulate_search(circuit: SearchCircuit) -> SearchSimulation:
    """Run the circuit iteration by iteration and compare with the formula."""
    domain = circuit.program.domain_size
    satisfied = _satisfaction(circuit)
    statevector = Statevector(circuit.block.n_wires)
    statevector.run(circuit.prep_gates)
    success, predicted, leakage = [], [], []
    for r in range(circuit.iterations + 1):
        if r:
            statevector.run(circuit.iteration_gates)
        probs = statevector.probabilities()
        success.append(float(probs[:domain][satisfied].sum()))
        predicted.append(circuit.plan.success_for(r))
        leakage.append(float(probs[domain:].sum()))
    return SearchSimulation(
        success, predicted, leakage, statevector.probabilities()[:domain].copy()
    )


@dataclass
class Candidate:
    encoding: int
    assignment: Dict[str, int]
    count: int
    satisfies: bool  # re-checked by the interpreter


@dataclass
class SearchSample:
    shots: int
    seed: int
    source: str
    candidates: List[Candidate] = field(default_factory=list)

    @property
    def successes(self) -> int:
        return sum(c.count for c in self.candidates if c.satisfies)

    @property
    def observed_success(self) -> float:
        return self.successes / self.shots if self.shots else 0.0

    @property
    def interval(self) -> Tuple[float, float]:
        return wilson_interval(self.successes, self.shots)

    def describe(self) -> str:
        lo, hi = self.interval
        lines = [
            f"Sampling: {self.shots} shots ({self.source}, seed {self.seed}); every candidate "
            "decoded and re-checked by the interpreter",
            f"  observed success {self.observed_success:.4f} ({self.successes}/{self.shots}), "
            f"95% interval [{lo:.4f}, {hi:.4f}]",
            "  count   assignment                    check",
        ]
        for c in self.candidates:
            values = ", ".join(f"{k}={v}" for k, v in c.assignment.items()) or "(empty)"
            lines.append(
                f"  {c.count:<7} {values:<29} {'solution' if c.satisfies else 'not a solution'}"
            )
        return "\n".join(lines)


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> Tuple[float, float]:
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def candidates_from_counts(circuit: SearchCircuit, counts: Dict[int, int]) -> List[Candidate]:
    """Decode measured labels, merge the extra bit away, and re-check each with the interpreter."""
    merged: Dict[int, int] = {}
    for label, count in counts.items():
        k = encode(circuit.checked, circuit.puzzle_assignment(label))
        merged[k] = merged.get(k, 0) + count
    candidates = [
        Candidate(
            k,
            decode(circuit.checked, k),
            count,
            evaluate(circuit.checked, decode(circuit.checked, k)),
        )
        for k, count in merged.items()
    ]
    candidates.sort(key=lambda c: (-c.count, c.encoding))
    return candidates


def sample_search(circuit: SearchCircuit, shots: int = 1024, seed: int = 0) -> SearchSample:
    statevector = Statevector(circuit.block.n_wires).run(circuit.block.gates)
    return SearchSample(
        shots,
        seed,
        "own statevector",
        candidates_from_counts(circuit, statevector.sample(shots, seed)),
    )


# searching without knowing the number of solutions


@dataclass
class UnknownCountRun:
    iterations: List[int]  # Grover iterations used in each round
    hits: List[bool]  # whether that round's measurement was a solution
    budget: int  # oracle calls after which the search gives up

    @property
    def rounds(self) -> int:
        return len(self.iterations)

    @property
    def oracle_calls(self) -> int:
        """Grover iterations plus one classical check of the measured answer per round."""
        return sum(self.iterations) + len(self.iterations)

    @property
    def found(self) -> bool:
        return bool(self.hits) and self.hits[-1]


def unknown_count_search(
    domain_size: int,
    measure: Callable[[int, random.Random], bool],
    seed: int = 0,
    budget: Optional[int] = None,
    growth: float = GROWTH,
) -> UnknownCountRun:
    """Boyer, Brassard, Høyer and Tapp: pick an iteration count among the integers below a
    bound, measure, check the answer classically; on a miss grow the bound by ``growth`` up
    to sqrt(N). Gives up once the oracle calls reach ``budget``, 9 sqrt(N) by default."""
    rng = random.Random(seed)
    bound = 1.0
    if budget is None:
        budget = math.ceil(9 * math.sqrt(domain_size))
    run = UnknownCountRun([], [], budget)
    while run.oracle_calls < budget:
        j = rng.randrange(math.ceil(bound))
        hit = measure(j, rng)
        run.iterations.append(j)
        run.hits.append(hit)
        if hit:
            break
        bound = min(growth * bound, math.sqrt(domain_size))
    return run


def circuit_measurement(circuit: SearchCircuit, assignments: List[Dict[str, int]]) -> Callable:
    """A ``measure`` for unknown_count_search that simulates the real circuit for j iterations,
    draws one shot and re-checks the decoded assignment with the interpreter."""

    def measure(j: int, rng: random.Random) -> bool:
        statevector = Statevector(circuit.block.n_wires).run(circuit.gates_for(j))
        (label,) = statevector.sample(1, rng.randrange(1 << 30))
        assignment = circuit.puzzle_assignment(label)
        assignments.append(assignment)
        return evaluate(circuit.checked, assignment)

    return measure


def formula_measurement(solutions: int, domain: int) -> Callable:
    """A ``measure`` that draws from the Grover formula instead of a circuit."""
    return lambda j, rng: rng.random() < predicted_success(j, solutions, domain)


def expected_calls_known(solutions: int, domain: int) -> float:
    """Expected oracle calls when M is known: repeat the best circuit until it succeeds."""
    r = best_iterations(solutions, domain)
    return (r + 1) / predicted_success(r, solutions, domain)
