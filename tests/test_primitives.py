"""The gate IR, the classical evaluator and every reversible primitive, exhaustively."""

import numpy as np
import pytest
from conftest import flag_block, register_block

from qcc.reversible import (
    CCX,
    CX,
    MCZ,
    Block,
    CircuitBuilder,
    Gate,
    H,
    Register,
    WireAllocator,
    X,
    apply_gate,
    depth_of,
    read,
    run,
    verify_block,
    verify_transform,
    write,
)
from qcc.reversible import primitives as P
from qcc.simulate import Statevector

WIDTHS = [1, 2, 3, 4]


def test_gate_and_register_validation():
    with pytest.raises(ValueError):
        Gate("CX", (1,), 1)
    with pytest.raises(ValueError):
        Gate("SWAP", (), 0)
    with pytest.raises(ValueError):
        MCZ((0, 1), 2)  # three or more controls, else use CCZ
    assert str(CCX(0, 1, 2)) == "CCX(0, 1 -> 2)" and MCZ((0, 1, 2), 3).is_phase
    r = Register("r", (4, 5, 6))
    assert r.width == 3 and r[0] == 4 and list(r) == [4, 5, 6] and r.mask == 7
    with pytest.raises(ValueError):
        Register("d", (1, 1))


def test_allocator_reuse_and_fresh():
    alloc = WireAllocator(reuse_released=True)
    a = alloc.allocate("a", 2)
    alloc.release(a)
    b = alloc.allocate("b", 3)
    assert set(a.wires) <= set(b.wires) and alloc.total_wires == 3
    alloc.release(b)
    assert alloc.allocate("c", 1, fresh=True).wires == (3,)
    with pytest.raises(ValueError, match="not live"):
        alloc.release(a)


def test_builder_records_and_uncomputes():
    builder = CircuitBuilder()
    a, t = builder.allocate("a", 1), builder.allocate("t", 1)
    with builder.scratch("s", 1) as s:
        with builder.record() as rec:
            builder.cx(a[0], s[0])
        builder.cx(s[0], t[0])
        builder.uncompute(rec)
    block = builder.finish("copy_via_scratch", inputs=(a,), outputs=(t,))
    assert [str(g) for g in block.gates] == ["CX(0 -> 2)", "CX(2 -> 1)", "CX(0 -> 2)"]
    assert block.scratch == (s,) and block.scratch_wires == {2}
    builder.allocate("leak", 1)
    with pytest.raises(ValueError, match="still live"):
        builder.finish("bad", inputs=(a,), outputs=(t,))


def test_block_validation_inverse_counts_and_depth():
    a = Register("a", (0,))
    with pytest.raises(ValueError, match="both input and output"):
        Block("x", (), (a,), (Register("b", (0,)),), (), 1)
    with pytest.raises(ValueError, match="undeclared"):
        Block("x", (X(1),), (a,), (), (), 2)
    gates = (X(0), CX(0, 1), CCX(0, 1, 2))
    block = Block("b", gates, (), (Register("r", (0, 1, 2)),), (), 3)
    assert block.inverse().gates == tuple(reversed(gates)) and block.depth() == 3
    assert all(run(block.inverse().gates, run(block.gates, s)) == s for s in range(8))
    assert depth_of([X(0), X(1), CX(0, 1), CCX(0, 1, 2), X(3)]) == 3
    assert block.gate_counts()["CCX"] == 1 and block.gate_counts()["total"] == 3


def test_evaluator_truth_tables_and_registers():
    for s in range(8):
        a, b, t = s & 1, (s >> 1) & 1, (s >> 2) & 1
        out = apply_gate(s, CCX(0, 1, 2))
        assert out & 3 == s & 3 and ((out >> 2) & 1) == (t ^ (a & b))
    assert run([X(0), CX(0, 1), CCX(0, 1, 2)]) == 0b111
    r = Register("r", (3, 1, 5))
    s = write(0, r, 0b101)
    assert s == (1 << 3) | (1 << 5) and read(s, r) == 0b101
    with pytest.raises(ValueError):
        write(0, r, 8)
    with pytest.raises(ValueError):
        apply_gate(0, H(0))


@pytest.mark.parametrize("width", WIDTHS)
def test_xor_and_not(width):
    verify_block(
        register_block(P.xor_into, width, out_width=width), lambda v: {"s": v["a"]}
    ).raise_if_failed()
    builder = CircuitBuilder()
    reg = builder.allocate("r", width)
    P.not_register(builder, reg)
    verify_transform(
        builder.finish("not", (), (reg,)), lambda i, s: {"r": s["r"] ^ ((1 << width) - 1)}
    ).raise_if_failed()


def test_or_truth_table_and_cost():
    block = flag_block(lambda b, a, c, t: P.or_into(b, a[0], c[0], t), 1, 1)
    verify_block(block, lambda v: {"t": v["a"] | v["b"]}).raise_if_failed()
    assert block.gate_counts()["total"] == 3


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 6])
def test_mcx_is_a_clean_conjunction(n):
    builder = CircuitBuilder()
    t = builder.allocate("t", 1)
    c = builder.allocate("c", n) if n else None
    P.mcx_into(builder, c.wires if c else (), t[0])
    block = builder.finish("mcx", (c,) if c else (), (t,))
    verify_block(block, lambda v: {"t": int(v.get("c", 0) == (1 << n) - 1)}).raise_if_failed()
    assert len(block.scratch_wires) == max(n - 2, 0)
    assert block.gate_counts()["CCX"] == (0 if n < 2 else 2 * (n - 2) + 1)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("width", WIDTHS)
def test_comparisons_for_every_pair(width, reuse):
    specs = {
        P.equal_into: lambda v: {"t": int(v["a"] == v["b"])},
        P.not_equal_into: lambda v: {"t": int(v["a"] != v["b"])},
        P.equal_into_inplace: lambda v: {"t": int(v["a"] == v["b"])},
        P.not_equal_into_inplace: lambda v: {"t": int(v["a"] != v["b"])},
        P.less_than_into: lambda v: {"t": int(v["a"] < v["b"])},
        P.less_equal_into: lambda v: {"t": int(v["a"] <= v["b"])},
    }
    for emit, spec in specs.items():
        block = flag_block(emit, width, width, reuse=reuse)
        result = verify_block(block, spec)
        result.raise_if_failed()
        assert result.cases == (2**width) ** 2 * 2
    assert len(flag_block(P.equal_into, width, width).scratch_wires) == width + max(width - 2, 0)
    assert len(flag_block(P.equal_into_inplace, width, width).scratch_wires) == max(width - 2, 0)
    assert len(flag_block(P.less_than_into, width, width).scratch_wires) == max(width - 1, 0)


@pytest.mark.parametrize("width", WIDTHS)
def test_adder_wraps_and_keeps_its_operands(width):
    block = register_block(P.add_into, width, width, out_width=width)
    result = verify_block(block, lambda v: {"s": (v["a"] + v["b"]) % (1 << width)})
    result.raise_if_failed()
    assert result.cases == (2**width) ** 3 and len(block.scratch_wires) == max(width - 1, 0)
    assert block.gate_counts()["CCX"] == (0 if width == 1 else 2 * (1 + 2 * (width - 2)))


@pytest.mark.parametrize("width", WIDTHS)
def test_borrow_convention_matches_subtraction(width):
    block = flag_block(P.less_than_into, width, width)
    a, b = block.inputs
    (t,) = block.outputs
    for x in range(1 << width):
        for y in range(1 << width):
            carry_of_not_a_plus_b = (((1 << width) - 1 - x) + y) >> width
            assert (
                int(x < y)
                == carry_of_not_a_plus_b
                == read(run(block.gates, write(write(0, a, x), b, y)), t)
            )


CONSTANT_FLAGS = [  # (primitive taking a register and a constant, expected flag)
    (lambda b, a, k, t: P.equal_const_into(b, a, k, t), lambda a, k: a == k),
    (lambda b, a, k, t: P.not_equal_const_into(b, a, k, t), lambda a, k: a != k),
    (lambda b, a, k, t: P.less_than_const_into(b, a, k, t), lambda a, k: a < k),
    (lambda b, a, k, t: P.const_less_than_into(b, k, a, t), lambda a, k: k < a),
    (lambda b, a, k, t: P.less_equal_const_into(b, a, k, t), lambda a, k: a <= k),
    (lambda b, a, k, t: P.const_less_equal_into(b, k, a, t), lambda a, k: k <= a),
]


@pytest.mark.parametrize("width", WIDTHS)
def test_constant_primitives_for_every_constant(width):
    for k in range(1 << width):
        for emit, expected in CONSTANT_FLAGS:
            block = flag_block(lambda b, a, t: emit(b, a, k, t), width)
            verify_block(block, lambda v: {"t": int(expected(v["a"], k))}).raise_if_failed()
        carry = flag_block(lambda b, a, t: P.carry_out_with_constant(b, a, k, t), width)
        verify_block(carry, lambda v: {"t": (v["a"] + k) >> width}).raise_if_failed()
        add = register_block(lambda b, a, s: P.add_const_into(b, a, k, s), width, out_width=width)
        verify_block(add, lambda v: {"s": (v["a"] + k) & ((1 << width) - 1)}).raise_if_failed()
        assert len(add.scratch_wires) <= max(width - 2, 0)
    below_zero = flag_block(lambda b, a, t: P.less_than_const_into(b, a, 0, t), 3)
    assert len(below_zero.gates) == 0  # nothing is below zero


@pytest.mark.parametrize("width", WIDTHS)
def test_in_place_arithmetic(width):
    mask = (1 << width) - 1
    for k in range(1 << width):
        builder = CircuitBuilder()
        a = builder.allocate("a", width)
        P.add_const_inplace(builder, a, k)
        block = builder.finish("add_const_inplace", (), (a,))
        verify_transform(block, lambda i, s, k=k: {"a": (s["a"] + k) & mask}).raise_if_failed()
        assert len(block.scratch_wires) <= max(width - 2, 0)
        P.sub_const_inplace(builder, a, k)
        verify_transform(
            builder.finish("roundtrip", (), (a,)), lambda i, s: {"a": s["a"]}
        ).raise_if_failed()
    builder = CircuitBuilder()
    a, b = builder.allocate("a", width), builder.allocate("b", width)
    P.add_inplace(builder, a, b)
    block = builder.finish("add_inplace", (a,), (b,))
    verify_transform(block, lambda i, s: {"b": (i["a"] + s["b"]) & mask}).raise_if_failed()
    assert len(block.scratch_wires) == 1 and block.gate_counts()["CCX"] == 2 * width
    P.sub_inplace(builder, a, b)
    verify_transform(
        builder.finish("roundtrip", (a,), (b,)), lambda i, s: {"b": s["b"]}
    ).raise_if_failed()
    with pytest.raises(ValueError, match="disjoint"):
        P.add_inplace(builder, a, a)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_mcz_flips_only_the_all_ones_amplitude(n):
    builder = CircuitBuilder()
    reg = builder.allocate("w", n) if n else None
    P.mcz(builder, reg.wires if reg else [])
    block = builder.finish("mcz", (reg,) if reg else (), ())
    assert block.gate_counts()["H"] == 0 and len(block.scratch_wires) == (
        1 + max(n - 3, 0) if n >= 3 else 0
    )
    if n == 0:
        assert len(block.gates) == 0  # a phase on the only state is global
        return
    statevector = Statevector(block.n_wires).run([H(w) for w in reg.wires]).run(block.gates)
    for k in range(1 << n):
        expected = (-1.0 if k == (1 << n) - 1 else 1.0) / np.sqrt(1 << n)
        assert abs(statevector.amplitudes[k] - expected) < 1e-12
    assert sum(abs(a) ** 2 for a in statevector.amplitudes[1 << n :]) < 1e-12


def test_dirty_scratch_breaks_the_contract():
    """Why scratch must start at zero: with dirty scratch the flag is wrong for some inputs."""
    block = flag_block(P.equal_into, 2, 2)
    a, b = block.inputs
    (t,) = block.outputs
    eq = block.scratch[0]
    wrong = 0
    for x in range(4):
        for y in range(4):
            final = run(block.gates, write(write(write(0, a, x), b, y), eq, 0b01))
            wrong += int(bool(read(final, t)) != (x == y))
    assert wrong > 0
