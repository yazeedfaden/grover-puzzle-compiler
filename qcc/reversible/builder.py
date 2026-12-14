"""Wire allocation and incremental construction of blocks.

Uncomputation never re-derives a circuit: it replays the recorded gate sequence in
reverse. Released wires may be recycled, which is sound because every release happens
after the register was returned to zero (the exhaustive checks confirm this).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .ir import CCX, CCZ, CX, CZ, Block, Gate, H, Register, X, Z


class WireAllocator:
    def __init__(self, reuse_released: bool = False):
        self.reuse_released = reuse_released
        self._next_wire = 0
        self._free: List[int] = []
        self._live: Dict[Tuple[int, ...], Register] = {}

    @property
    def total_wires(self) -> int:
        return self._next_wire

    @property
    def live_registers(self) -> List[Register]:
        return list(self._live.values())

    def allocate(self, name: str, width: int, fresh: bool = False) -> Register:
        """Allocate ``width`` wires; ``fresh=True`` never recycles released wires."""
        wires: List[int] = []
        while len(wires) < width:
            if self.reuse_released and self._free and not fresh:
                wires.append(self._free.pop(0))
            else:
                wires.append(self._next_wire)
                self._next_wire += 1
        reg = Register(name, tuple(wires))
        self._live[reg.wires] = reg
        return reg

    def release(self, reg: Register) -> None:
        if reg.wires not in self._live:
            raise ValueError(f"register '{reg.name}' {reg.wires} is not live")
        del self._live[reg.wires]
        self._free.extend(reg.wires)


@dataclass
class Recording:
    start: int
    end: Optional[int] = None


class CircuitBuilder:
    def __init__(self, allocator: Optional[WireAllocator] = None):
        self.allocator = allocator or WireAllocator()
        self.gates: List[Gate] = []
        self._released: List[Register] = []

    def emit(self, gate: Gate) -> None:
        self.gates.append(gate)

    def x(self, target: int) -> None:
        self.emit(X(target))

    def z(self, target: int) -> None:
        self.emit(Z(target))

    def h(self, target: int) -> None:
        self.emit(H(target))

    def cx(self, control: int, target: int) -> None:
        self.emit(CX(control, target))

    def cz(self, control: int, target: int) -> None:
        self.emit(CZ(control, target))

    def ccx(self, control_a: int, control_b: int, target: int) -> None:
        self.emit(CCX(control_a, control_b, target))

    def ccz(self, control_a: int, control_b: int, target: int) -> None:
        self.emit(CCZ(control_a, control_b, target))

    @property
    def n_wires(self) -> int:
        return self.allocator.total_wires

    @property
    def released(self) -> List[Register]:
        return list(self._released)

    def allocate(self, name: str, width: int, fresh: bool = False) -> Register:
        return self.allocator.allocate(name, width, fresh=fresh)

    def release(self, reg: Register) -> None:
        """Release a register; only legal once it has been returned to zero."""
        self.allocator.release(reg)
        self._released.append(reg)

    @contextmanager
    def scratch(self, name: str, width: int) -> Iterator[Register]:
        reg = self.allocate(name, width)
        try:
            yield reg
        finally:
            self.release(reg)

    @contextmanager
    def record(self) -> Iterator[Recording]:
        rec = Recording(start=len(self.gates))
        try:
            yield rec
        finally:
            rec.end = len(self.gates)

    def gates_of(self, rec: Recording) -> List[Gate]:
        if rec.end is None:
            raise ValueError("recording is still open")
        return self.gates[rec.start : rec.end]

    def uncompute(self, rec: Recording) -> None:
        """Append the exact inverse of a recorded gate sequence."""
        for gate in reversed(self.gates_of(rec)):
            self.emit(gate)

    def finish(
        self,
        name: str,
        inputs: Sequence[Register],
        outputs: Sequence[Register],
        workspace: Sequence[Register] = (),
    ) -> Block:
        """Package the emitted gates as a block; every released register is clean scratch."""
        declared = {r.wires for r in inputs} | {r.wires for r in outputs}
        declared |= {r.wires for r in workspace}
        for reg in self.allocator.live_registers:
            if reg.wires not in declared:
                raise ValueError(f"register '{reg.name}' is still live at the end of '{name}'")
        return Block(
            name,
            tuple(self.gates),
            tuple(inputs),
            tuple(outputs),
            tuple(self._released),
            self.n_wires,
            tuple(workspace),
        )
