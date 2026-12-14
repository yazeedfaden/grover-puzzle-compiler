"""Compiler options and the three optimisation levels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

KEEP_POLICIES = ("all", "shared", "plan")  # plus "threshold:N", used inside the planner
PHASE_MODES = ("flag", "direct", "auto", "anf")
# Over the 34 benchmarks at -O2, Qiskit's multi-controlled Z beat the own Toffoli tree after
# transpilation on 24 (9 the other way, 1 tie; results/benchmarks.csv), so it is the default.
DIFFUSERS = ("qiskit", "toffoli")
PLAN_QUBITS = 20  # qubit budget of the lifetime planner (keep="plan")


@dataclass(frozen=True)
class CompileOptions:
    """Which passes and lowerings are on.

    ``keep`` says which node values are held in a register until the compute
    circuit ends ("all"), only the shared ones ("shared"), or whatever the
    lifetime planner finds cheapest within PLAN_QUBITS ("plan"). ``phase``
    is how the oracle applies its sign: a computed flag bit ("flag"), a
    multi-controlled Z on the constraint bits ("direct"), an X mask when the
    program is register == constant tests ("auto"), or one phase gate per
    monomial of the algebraic normal form ("anf").
    """

    fold: bool = False
    canonical: bool = False
    cancel_addends: bool = False
    constants: bool = False
    inplace_equality: bool = False
    inplace_arith: bool = False
    keep: str = "all"
    reuse_scratch: bool = False
    phase: str = "flag"
    diffuser: str = "qiskit"
    peephole: bool = False

    def __post_init__(self) -> None:
        if self.keep not in KEEP_POLICIES and not self.keep.startswith("threshold:"):
            raise ValueError(f"keep must be one of {KEEP_POLICIES}, got {self.keep!r}")
        if self.phase not in PHASE_MODES:
            raise ValueError(f"phase must be one of {PHASE_MODES}, got {self.phase!r}")
        if self.diffuser not in DIFFUSERS:
            raise ValueError(f"diffuser must be one of {DIFFUSERS}, got {self.diffuser!r}")

    @classmethod
    def level(cls, level: int) -> "CompileOptions":
        if level not in LEVELS:
            raise ValueError(f"unknown optimisation level {level}; expected 0, 1 or 2")
        return LEVELS[level]

    @property
    def level_name(self) -> str:
        for number, preset in LEVELS.items():
            if preset == self:
                return f"O{number}"
        return "custom"

    def describe(self) -> str:
        parts = [f"keep {self.keep}", f"phase {self.phase}", f"diffuser {self.diffuser}"]
        for name in ("fold", "canonical", "constants", "cancel_addends", "peephole"):
            if getattr(self, name):
                parts.append(name)
        if self.inplace_equality:
            parts.append("in-place equality")
        if self.inplace_arith:
            parts.append("in-place arithmetic")
        if self.reuse_scratch:
            parts.append("scratch reuse")
        return f"{self.level_name}: " + ", ".join(parts)


LEVELS: Dict[int, CompileOptions] = {
    0: CompileOptions(),
    1: CompileOptions(
        fold=True,
        canonical=True,
        constants=True,
        inplace_equality=True,
        keep="shared",
        reuse_scratch=True,
        phase="auto",
    ),
    2: CompileOptions(
        fold=True,
        canonical=True,
        cancel_addends=True,
        constants=True,
        inplace_equality=True,
        inplace_arith=True,
        keep="plan",
        reuse_scratch=True,
        phase="anf",
        peephole=True,
    ),
}
