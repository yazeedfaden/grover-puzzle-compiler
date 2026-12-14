"""Gate-level IR: gates, named registers of wires, and blocks with a clean-scratch contract.

The reversible gates are X, CX and CCX; the phase gates Z, CZ, CCZ and MCZ (any number of
controls) change no basis label; H appears only in the search circuit. Every gate is its
own inverse, so a block is undone by replaying its gates in reverse.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, Iterator, Tuple

_ARITY = {"X": 0, "Z": 0, "H": 0, "CX": 1, "CZ": 1, "CCX": 2, "CCZ": 2}
GATE_KINDS = ("X", "Z", "H", "CX", "CZ", "CCX", "CCZ", "MCZ")
PHASE_KINDS = ("Z", "CZ", "CCZ", "MCZ")
TWO_QUBIT_WEIGHT = {"CX": 1, "CZ": 1, "CCX": 6, "CCZ": 6}


@dataclass(frozen=True)
class Gate:
    kind: str
    controls: Tuple[int, ...]
    target: int

    def __post_init__(self) -> None:
        if self.kind not in GATE_KINDS:
            raise ValueError(f"unknown gate kind {self.kind!r}")
        object.__setattr__(self, "controls", tuple(self.controls))
        if self.kind == "MCZ":
            if len(self.controls) < 3:
                raise ValueError("MCZ is for three or more controls; use Z, CZ or CCZ below that")
        elif len(self.controls) != _ARITY[self.kind]:
            raise ValueError(f"{self.kind} takes {_ARITY[self.kind]} control(s)")
        wires = self.wires
        if len(set(wires)) != len(wires) or any(w < 0 for w in wires):
            raise ValueError(f"{self.kind} needs distinct non-negative wires, got {wires}")

    @property
    def wires(self) -> Tuple[int, ...]:
        return (*self.controls, self.target)

    @property
    def is_phase(self) -> bool:
        return self.kind in PHASE_KINDS

    def __str__(self) -> str:
        if self.controls:
            return f"{self.kind}({', '.join(map(str, self.controls))} -> {self.target})"
        return f"{self.kind}({self.target})"


def X(target: int) -> Gate:
    return Gate("X", (), target)


def Z(target: int) -> Gate:
    return Gate("Z", (), target)


def H(target: int) -> Gate:
    return Gate("H", (), target)


def CX(control: int, target: int) -> Gate:
    return Gate("CX", (control,), target)


def CZ(control: int, target: int) -> Gate:
    return Gate("CZ", (control,), target)


def CCX(control_a: int, control_b: int, target: int) -> Gate:
    return Gate("CCX", (control_a, control_b), target)


def CCZ(control_a: int, control_b: int, target: int) -> Gate:
    return Gate("CCZ", (control_a, control_b), target)


def MCZ(controls: Iterable[int], target: int) -> Gate:
    return Gate("MCZ", tuple(controls), target)


@dataclass(frozen=True)
class Register:
    """A named group of wires; ``wires[0]`` holds the least significant bit."""

    name: str
    wires: Tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "wires", tuple(self.wires))
        if not self.wires or len(set(self.wires)) != len(self.wires):
            raise ValueError(f"register '{self.name}' needs distinct wires, got {self.wires}")

    @property
    def width(self) -> int:
        return len(self.wires)

    @property
    def mask(self) -> int:
        return (1 << self.width) - 1

    @property
    def size(self) -> int:
        return 1 << self.width

    def __len__(self) -> int:
        return self.width

    def __getitem__(self, index: int) -> int:
        return self.wires[index]

    def __iter__(self) -> Iterator[int]:
        return iter(self.wires)

    def __str__(self) -> str:
        if self.width == 1:
            return f"{self.name} = wire {self.wires[0]}"
        return f"{self.name} = wires {self.wires}"


def gate_counts(gates: Iterable[Gate]) -> Dict[str, int]:
    counts = Counter(g.kind for g in gates)
    result = {kind: counts[kind] for kind in GATE_KINDS}
    result["total"] = sum(counts.values())
    return result


def estimate_two_qubit(gates: Iterable[Gate]) -> int:
    """Screening estimate of native two-qubit gates: CX and CZ count one, Toffolis six."""
    return sum(TWO_QUBIT_WEIGHT.get(g.kind, 6 * len(g.controls)) for g in gates)


def depth_of(gates: Iterable[Gate]) -> int:
    layer: Dict[int, int] = {}
    depth = 0
    for gate in gates:
        d = 1 + max((layer.get(w, 0) for w in gate.wires), default=0)
        for w in gate.wires:
            layer[w] = d
        depth = max(depth, d)
    return depth


@dataclass(frozen=True)
class Block:
    """A named gate sequence with declared inputs, outputs and scratch.

    Inputs are preserved, each output ends as its initial value XOR the computed
    function, scratch starts and ends at zero, and ``dirty_scratch`` (workspace)
    holds node values at the end and is cleared only by the inverse block.
    """

    name: str
    gates: Tuple[Gate, ...]
    inputs: Tuple[Register, ...]
    outputs: Tuple[Register, ...]
    scratch: Tuple[Register, ...]
    n_wires: int
    dirty_scratch: Tuple[Register, ...] = ()

    def __post_init__(self) -> None:
        for name in ("gates", "inputs", "outputs", "scratch", "dirty_scratch"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        seen: Dict[int, str] = {}
        for role, registers in (("input", self.inputs), ("output", self.outputs)):
            for reg in registers:
                for w in reg.wires:
                    if w in seen:
                        raise ValueError(
                            f"block '{self.name}': wire {w} is both {seen[w]} and {role}"
                        )
                    seen[w] = role
        for role, registers in (("scratch", self.scratch), ("workspace", self.dirty_scratch)):
            for reg in registers:
                for w in reg.wires:
                    if seen.get(w) in ("input", "output"):
                        raise ValueError(f"block '{self.name}': {role} overlaps {seen[w]} wire {w}")
                    seen[w] = role
        for gate in self.gates:
            for w in gate.wires:
                if w not in seen or w >= self.n_wires:
                    raise ValueError(
                        f"block '{self.name}': gate {gate} touches undeclared wire {w}"
                    )

    def __len__(self) -> int:
        return len(self.gates)

    @property
    def scratch_wires(self) -> FrozenSet[int]:
        return frozenset(w for r in self.scratch for w in r.wires)

    @property
    def dirty_wires(self) -> FrozenSet[int]:
        return frozenset(w for r in self.dirty_scratch for w in r.wires)

    @property
    def clean_scratch_wires(self) -> FrozenSet[int]:
        return self.scratch_wires - self.dirty_wires

    def inverse(self) -> "Block":
        return Block(
            f"{self.name}^-1",
            tuple(reversed(self.gates)),
            self.inputs,
            self.outputs,
            self.scratch,
            self.n_wires,
            self.dirty_scratch,
        )

    def gate_counts(self) -> Dict[str, int]:
        return gate_counts(self.gates)

    def depth(self) -> int:
        return depth_of(self.gates)
