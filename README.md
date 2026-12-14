# qcc: compiling small integer puzzles into Grover search circuits

A little compiler I wrote to learn how a classical condition becomes a quantum oracle:
write `x + y == 3` and `x < y`, get a verified Grover search circuit compiled for an IBM chip.

`examples/x_plus_y.qc`:

```
uint x : 2;
uint y : 2;
require x + y == 3;
require x < y;
```

Two 2-bit numbers, so 16 assignments. `+` wraps around modulo 4, so (3, 0) and (2, 1) also
add up to 3 but fail `x < y`; the answers are (0, 3) and (1, 2).

```bash
python -m qcc check examples/x_plus_y.qc
python -m qcc compile examples/x_plus_y.qc --verify
python -m qcc search examples/x_plus_y.qc
python -m qcc native examples/x_plus_y.qc
```

`check` prints the condition, `compile` builds the search circuit (4 qubits, 46 gates) and
checks every stage, `search` simulates it, and `native` compiles it for IBM's Torino model:
82 native two-qubit gates. Two Grover iterations raise the chance of an answer from 0.125
to 0.945.

![Success against iterations](figures/grover_success.png)

Overshooting hurts: for `x_plus_y` the second iteration gives 0.945, the third 0.330 and the
fourth 0.012. The larger puzzle (512 assignments, 28 answers) peaks at 3 iterations with
0.993 and drops to 0.724 at 4.

## Why I made this

Most Grover examples either hand-build the oracle for one tiny case or hide it behind a
library call. I wanted to see the actual circuit for `x + y == 3` and how to know it is
right. Qiskit's `PhaseOracleGate`, Classiq, Q# and Qrisp do this properly; mine
adds a check at every stage against a plain Python interpreter, gate counts for each
optimisation choice, and a look at the "you need to know the number of solutions" catch.

## How it works

1. Parse and type-check: registers of 1 to 4 bits, `+` modulo 2^width.
2. Simplify: fold constants, share equal subexpressions.
3. Build a reversible circuit from the Cuccaro adder, comparators and Toffoli trees; a
   planner picks which values to keep in registers and which to recompute.
4. Make it a phase oracle: a flag bit with a Z on it, or at `-O2` the normal form below.
5. Wrap it in Grover iterations with the usual diffuser.
6. Verify each stage against the interpreter: compute circuit, oracle signs, search success.
7. Compile for IBM Torino with Qiskit and count the native two-qubit gates.

The key idea is the algebraic normal form: any Boolean function is an XOR of ANDs of its
input bits, and `(-1)^(f XOR g)` is `(-1)^f` times `(-1)^g`, so an oracle for `f` is one
controlled-Z per AND term. Terms of up to three bits need no helper
qubits, longer ones use a Toffoli tree. This is the standard XOR-of-ANDs (ESOP) phase-oracle
construction; `PhaseOracleGate` does the same from a truth table, the compiler from the
expression graph. For `x_plus_y` the condition collapses to two terms: 4 gates on the 4
search qubits, or 12 native two-qubit gates, against 61 for `PhaseOracleGate`. The constant
term is dropped as a global phase, fine for Grover but not under a control.

## The catch with Grover

The best iteration count is about pi/4 times sqrt(N/M), so it needs the number of solutions
M. The compiler gets M by trying every assignment classically, which already finds the
answers; `qcc search` does that by default, and it hides the real algorithm.

The standard fix is the search of Boyer, Brassard, Høyer and Tapp: pick a random iteration
count among the integers below a bound that starts at 1, run, measure, check the answer
classically, and on a miss grow the bound by 6/5, up to sqrt(N). `qcc search
--unknown-count` runs it. Oracle calls count Grover iterations plus one check per round.

![Oracle calls against M](figures/unknown_m.png)

Not knowing M costs between 1.1 and 2 times the calls of the best fixed count (17.7 against
9.0 for one solution among 128). Both are far below the N/M tries of guessing while M is
small; from a quarter of N upwards guessing is nearly as cheap, and at M = N/2 cheaper. Once
half or more of the assignments are solutions Grover cannot improve on guessing, so the
compiler adds an extra search qubit that must be 0, halving the marked fraction.

## Results

All numbers are medians over three transpiler seeds from `scripts/run_benchmarks.py` on
the 34 puzzles in `benchmarks/`.

![Gates by level](figures/gates_by_level.png)

`-O2` divides the native two-qubit count of `-O0` (straight lowering) by 2.1 on the median
puzzle, and by between 1.1 and 9.3 over all of them. `-O1` keeps only the values used more
than once and recomputes the rest, trading qubits for gates (`x_plus_y` drops from 15 to 8
qubits), but has more gates than `-O0` on 20 of the 34 puzzles, arithmetic ones included
(`uneven_branches`: 11,202 against 2,304). `--best` also tries `-O1` and both
diffusers, which helps on 10 puzzles, by up to 28 percent.

![Against PhaseOracleGate](figures/vs_phaseoracle.png)

`PhaseOracleGate` gets the same condition as a truth table. On 24 of the 25 puzzles with
arithmetic my `-O2` oracle has fewer native two-qubit gates, by up to 50 times
(`uneven_branches`: 151 against 7,498); the median over all 34 is 5 times fewer. It wins
three: `mixed_shared`, whose 8 solutions out of 256 make a sparse truth table (297 against
my 586), `one_group_of_seven` (279 against 420) and `wide_boolean` (18 against 19).

![Noise against size](figures/noise_vs_size.png)

With Torino's noise model, `wide_boolean` (51 native two-qubit gates) still measures an
answer 0.78 of the time against 0.25 for guessing. 17 of the 34 puzzles beat guessing with
1,024 shots (95 percent interval above M/N); none above about 600 native two-qubit gates
does.

Every circuit passed verification: 47 puzzles at 3 levels plus 200 random programs per
level, zero mismatches. The whole-search simulation is skipped above 20 qubits (38 of the
47 circuits at `-O0`, one at `-O1`); their oracles are still sign-checked.

## What I learned

A check that only follows basis labels through the oracle misses phase errors: a Z on the
wrong qubit leaves every label intact. So the check tracks the sign alongside the label,
exact because oracle gates are only X, CX, CCX, Z, CZ and CCZ.

Fewer gates in my gate set did not mean fewer gates on the chip: Qiskit's multi-controlled
Z beat my Toffoli tree after transpilation on 24 of the 34 benchmarks (9 the other way, 1
tie), so it is the default diffuser. And when every term with bit `a` has a twin with bit
`b`, one CX turns them into terms over `a XOR b` and halves the term count.

## Limitations

Numbers are 1 to 4 bit unsigned integers and the only arithmetic is addition. A puzzle has
at most 10 search bits, so 1,024 assignments, which a laptop tries instantly: there is no
speedup at this size, and everything is simulated.

## Run it

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest -q              # about a minute
python -m qcc --help
```

`scripts/run_benchmarks.py` regenerates `results/` (about 50 minutes) and
`scripts/make_figures.py` redraws `figures/`.

## The language

Registers (`uint x : 2;`), named expressions (`let s = x + y;`) and conditions
(`require s == 3;`) with `+`, comparisons, `and`, `or` and `not`; the full reference is in
[docs/language.md](docs/language.md).

## References

- Grover, "A fast quantum mechanical algorithm for database search",
  [arXiv:quant-ph/9605043](https://arxiv.org/abs/quant-ph/9605043) (1996).
- Boyer, Brassard, Høyer and Tapp, "Tight bounds on quantum searching",
  [arXiv:quant-ph/9605034](https://arxiv.org/abs/quant-ph/9605034) (1996).
- Cuccaro et al., "A new quantum ripple-carry addition circuit",
  [arXiv:quant-ph/0410184](https://arxiv.org/abs/quant-ph/0410184) (2004).
- Barenco et al., "Elementary gates for quantum computation", Phys. Rev. A 52, 3457 (1995),
  [arXiv:quant-ph/9503016](https://arxiv.org/abs/quant-ph/9503016).
- Qiskit, [PhaseOracleGate][qiskit].
- Classiq, [Grover's algorithm][classiq].
- [Qrisp](https://www.qrisp.eu/).

[qiskit]: https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.library.PhaseOracleGate
[classiq]: https://docs.classiq.io/latest/explore/algorithms/search_and_optimization/grover/grover/
