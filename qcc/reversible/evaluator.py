"""Classical evaluation of X/CX/CCX networks on one basis state (an integer, bit w = wire w).

Phase gates change no basis label and are skipped; H is not classical and is rejected.
"""

from __future__ import annotations

from typing import Iterable

from .ir import Gate, Register


def apply_gate(state: int, gate: Gate) -> int:
    if gate.is_phase:
        return state
    if gate.kind == "H":
        raise ValueError("H is not a classical gate; use the statevector simulator")
    for control in gate.controls:
        if not (state >> control) & 1:
            return state
    return state ^ (1 << gate.target)


def run(gates: Iterable[Gate], state: int = 0) -> int:
    for gate in gates:
        state = apply_gate(state, gate)
    return state


def read(state: int, reg: Register) -> int:
    value = 0
    for i, w in enumerate(reg.wires):
        value |= ((state >> w) & 1) << i
    return value


def write(state: int, reg: Register, value: int) -> int:
    if not 0 <= value <= reg.mask:
        raise ValueError(f"{value} does not fit register '{reg.name}' of width {reg.width}")
    for i, w in enumerate(reg.wires):
        bit = (value >> i) & 1
        state = (state & ~(1 << w)) | (bit << w)
    return state
