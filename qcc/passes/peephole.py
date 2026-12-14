"""Gate-level cleanup: two identical gates cancel when only commuting gates sit between them.

Every gate in the IR is its own inverse. Whether two gates commute is decided from their
wires and kinds alone: diagonal gates (Z, CZ, CCZ, MCZ) commute with each other and with
an X-type gate whose target they do not touch; two X-type gates commute unless a target
of one is a control of the other; H commutes only with gates on other wires.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from ..reversible.ir import Gate

DIAGONAL = frozenset({"Z", "CZ", "CCZ", "MCZ"})
XTYPE = frozenset({"X", "CX", "CCX"})
WINDOW = 64  # how far back a gate looks for its partner


def commutes(g: Gate, h: Gate) -> bool:
    gate_wires, other_wires = set(g.wires), set(h.wires)
    if not (gate_wires & other_wires):
        return True
    if g.kind in DIAGONAL and h.kind in DIAGONAL:
        return True
    if g.kind in DIAGONAL and h.kind in XTYPE:
        return h.target not in gate_wires
    if g.kind in XTYPE and h.kind in DIAGONAL:
        return g.target not in other_wires
    if g.kind in XTYPE and h.kind in XTYPE:
        return g.target not in h.controls and h.target not in g.controls
    return False


def _sweep(gates: Sequence[Gate], window: int) -> Tuple[List[Gate], int]:
    out: List[Gate] = []
    removed = 0
    for g in gates:
        j = len(out) - 1
        steps = 0
        cancelled = False
        while j >= 0 and steps < window:
            h = out[j]
            if h == g:
                out.pop(j)  # everything after j commutes with g, hence with h: exact
                removed += 2
                cancelled = True
                break
            if not commutes(g, h):
                break
            j -= 1
            steps += 1
        if not cancelled:
            out.append(g)
    return out, removed


def cleanup(gates: Sequence[Gate], window: int = WINDOW, passes: int = 3) -> List[Gate]:
    current = list(gates)
    for _ in range(passes):
        current, removed = _sweep(current, window)
        if not removed:
            break
    return current


def cleanup_segments(segments: Sequence[Sequence[Gate]]) -> List[Tuple[Gate, ...]]:
    """Clean each segment on its own: nothing moves across a segment boundary."""
    return [tuple(cleanup(segment)) for segment in segments]
