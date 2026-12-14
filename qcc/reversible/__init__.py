"""Gate-level IR, wire allocation, classical evaluation, primitives and block checks."""

from .builder import CircuitBuilder, Recording, WireAllocator
from .evaluator import apply_gate, read, run, write
from .ir import CCX, CCZ, CX, CZ, MCZ, Block, Gate, H, Register, X, Z, depth_of, gate_counts
from .verify import Verification, verify_block, verify_transform

__all__ = [
    "Block",
    "CCX",
    "CCZ",
    "CX",
    "CZ",
    "CircuitBuilder",
    "Gate",
    "H",
    "MCZ",
    "Recording",
    "Register",
    "Verification",
    "WireAllocator",
    "X",
    "Z",
    "apply_gate",
    "depth_of",
    "gate_counts",
    "read",
    "run",
    "verify_block",
    "verify_transform",
    "write",
]
