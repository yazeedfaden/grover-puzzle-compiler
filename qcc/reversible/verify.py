"""Exhaustive checks of a block's contract over every basis input."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Dict, List

from .evaluator import read, run, write
from .ir import Block

Spec = Callable[[Dict[str, int]], Dict[str, int]]


@dataclass
class Verification:
    block: str
    cases: int
    failures: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def summary(self) -> str:
        if self.ok:
            return f"{self.block}: {self.cases} basis cases, all passed"
        first = self.failures[0]
        return f"{self.block}: {len(self.failures)} of {self.cases} cases failed; first: {first}"

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise AssertionError("\n".join([self.summary(), *self.failures[:10]]))


def verify_block(block: Block, spec: Spec) -> Verification:
    """Every input value and every initial output value: inputs kept, scratch clean,
    each output equal to its initial value XOR ``spec(inputs)``."""
    input_names = [r.name for r in block.inputs]
    failures: List[str] = []
    cases = 0
    dirty = block.dirty_wires
    for values in product(*(range(r.size) for r in block.inputs)):
        in_values = dict(zip(input_names, values))
        expected = spec(in_values)
        for initial in product(*(range(r.size) for r in block.outputs)):
            state = 0
            for reg, value in zip(block.inputs, values):
                state = write(state, reg, value)
            for reg, value in zip(block.outputs, initial):
                state = write(state, reg, value)
            final = run(block.gates, state)
            cases += 1
            for reg, value in zip(block.inputs, values):
                if read(final, reg) != value:
                    failures.append(f"input {reg.name} changed for inputs {in_values}")
            for w in block.scratch_wires - dirty:
                if (final >> w) & 1:
                    failures.append(f"scratch wire {w} ends at 1 for inputs {in_values}")
            for reg, value in zip(block.outputs, initial):
                want = value ^ expected[reg.name]
                if read(final, reg) != want:
                    failures.append(
                        f"output {reg.name} is {read(final, reg)}, expected {want} for {in_values}"
                    )
    return Verification(block.name, cases, failures)


Transform = Callable[[Dict[str, int], Dict[str, int]], Dict[str, int]]


def verify_transform(block: Block, transform: Transform) -> Verification:
    """For an in-place block: ``outputs_final = transform(inputs, outputs_initial)``."""
    input_names = [r.name for r in block.inputs]
    output_names = [r.name for r in block.outputs]
    failures: List[str] = []
    cases = 0
    for values in product(*(range(r.size) for r in block.inputs)):
        in_values = dict(zip(input_names, values))
        for initial in product(*(range(r.size) for r in block.outputs)):
            start = dict(zip(output_names, initial))
            expected = transform(in_values, start)
            state = 0
            for reg, value in zip(block.inputs, values):
                state = write(state, reg, value)
            for reg, value in zip(block.outputs, initial):
                state = write(state, reg, value)
            final = run(block.gates, state)
            cases += 1
            for reg, value in zip(block.inputs, values):
                if read(final, reg) != value:
                    failures.append(f"input {reg.name} changed for {in_values}, {start}")
            for w in block.clean_scratch_wires:
                if (final >> w) & 1:
                    failures.append(f"scratch wire {w} ends at 1 for {in_values}, {start}")
            for reg in block.outputs:
                if read(final, reg) != expected[reg.name]:
                    failures.append(
                        f"output {reg.name} is {read(final, reg)}, expected {expected[reg.name]}"
                    )
    return Verification(block.name, cases, failures)
