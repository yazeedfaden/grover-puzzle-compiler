"""Shared helpers: loading puzzles, building blocks, generating random programs."""

import random
from pathlib import Path

from qcc import check, parse
from qcc.reversible import CircuitBuilder, WireAllocator

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
EXAMPLE_FILES = sorted(EXAMPLES.glob("*.qc"))
EDGE_FILES = sorted((EXAMPLES / "edge_cases").glob("*.qc"))
BENCHMARK_FILES = sorted((ROOT / "benchmarks").glob("*.qc"))
ALL_FILES = EXAMPLE_FILES + EDGE_FILES + BENCHMARK_FILES

X_PLUS_Y = """uint x : 2;
uint y : 2;
require x + y == 3;
require x < y;
"""


def names(paths):
    return [p.name for p in paths]


def load(path):
    return check(parse(path.read_text(encoding="utf-8"), path.name))


def example(name):
    return load(EXAMPLES / name)


def program(source):
    return check(parse(source))


def flag_block(emit, *widths, reuse=False):
    """A block with one register per width and a one-bit target: ``emit(builder, *regs, t)``."""
    builder = CircuitBuilder(WireAllocator(reuse_released=reuse))
    regs = [builder.allocate(chr(ord("a") + i), w) for i, w in enumerate(widths)]
    t = builder.allocate("t", 1)
    emit(builder, *regs, t[0])
    return builder.finish(getattr(emit, "__name__", "block"), inputs=tuple(regs), outputs=(t,))


def register_block(emit, *widths, out_width, reuse=False):
    """Like flag_block but the output is a register of ``out_width`` bits."""
    builder = CircuitBuilder(WireAllocator(reuse_released=reuse))
    regs = [builder.allocate(chr(ord("a") + i), w) for i, w in enumerate(widths)]
    s = builder.allocate("s", out_width)
    emit(builder, *regs, s)
    return builder.finish(getattr(emit, "__name__", "block"), inputs=tuple(regs), outputs=(s,))


def random_program(rng: random.Random) -> str:
    """A random puzzle over one to three registers of one width, written with no reference
    to any rewrite rule."""
    n = rng.randint(1, 3)
    width = rng.randint(1, 3)
    regs = [chr(ord("a") + i) for i in range(n)]
    decls = [f"uint {name} : {width};" for name in regs]

    def uint(depth):
        if depth == 0 or rng.random() < 0.4:
            return rng.choice(regs) if rng.random() < 0.7 else str(rng.randint(0, (1 << width) - 1))
        return f"({uint(depth - 1)} + {uint(depth - 1)})"

    def boolean(depth):
        if depth == 0 or rng.random() < 0.4:
            op = rng.choice(["==", "!=", "<", "<="])
            left, right = uint(2), uint(2)
            if not any(name in left or name in right for name in regs):
                right = rng.choice(regs)  # constants only would be a type error
            return f"{left} {op} {right}"
        kind = rng.choice(["and", "or", "not"])
        if kind == "not":
            return f"not ({boolean(depth - 1)})"
        return f"({boolean(depth - 1)}) {kind} ({boolean(depth - 1)})"

    requires = [f"require {boolean(2)};" for _ in range(rng.randint(1, 2))]
    return " ".join(decls + requires)
