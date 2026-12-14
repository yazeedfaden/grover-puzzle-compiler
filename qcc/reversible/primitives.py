"""Hand-written reversible building blocks: adders, comparators and multi-controlled gates.

Every ``*_into`` primitive follows the XOR contract ``|x>|y> -> |x>|y ^ f(x)>``: inputs are
preserved, the target is XORed with the result, and scratch is allocated clean, used and
returned to zero by replaying the recorded gates in reverse. Registers are little-endian.
Addition is modulo 2^w. Unsigned ``a < b`` is the carry out of ``(not a) + b``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from .builder import CircuitBuilder
from .ir import Register


def or_into(builder: CircuitBuilder, a: int, b: int, target: int) -> None:
    """``target ^= a or b`` using ``a or b = a ^ b ^ (a and b)``: three gates, no scratch."""
    builder.cx(a, target)
    builder.cx(b, target)
    builder.ccx(a, b, target)


def mcx_into(builder: CircuitBuilder, controls: Sequence[int], target: int) -> None:
    """``target ^= and(controls)`` with a Toffoli tree over ``max(n - 2, 0)`` scratch wires."""
    n = len(controls)
    if n == 0:
        builder.x(target)
        return
    if n == 1:
        builder.cx(controls[0], target)
        return
    if n == 2:
        builder.ccx(controls[0], controls[1], target)
        return
    with builder.scratch("and", n - 2) as acc:
        with builder.record() as rec:
            builder.ccx(controls[0], controls[1], acc[0])
            for i in range(2, n - 1):
                builder.ccx(acc[i - 2], controls[i], acc[i - 1])
        builder.ccx(acc[n - 3], controls[n - 1], target)
        builder.uncompute(rec)


def mcz(builder: CircuitBuilder, wires: Sequence[int]) -> None:
    """Flip the sign of ``|1...1>`` on ``wires``: Z, CZ, or a Toffoli tree into a clean
    ancilla, CZ, and the tree undone. No wires means a global phase: nothing is emitted."""
    n = len(wires)
    if n == 0:
        return
    if n == 1:
        builder.z(wires[0])
        return
    if n == 2:
        builder.cz(wires[0], wires[1])
        return
    with builder.scratch("mcz", 1) as ancilla:
        with builder.record() as rec:
            mcx_into(builder, list(wires[:-1]), ancilla[0])
        builder.cz(ancilla[0], wires[-1])
        builder.uncompute(rec)


def _same_width(a: Register, b: Register, what: str) -> None:
    if a.width != b.width:
        raise ValueError(f"{what}: registers '{a.name}' and '{b.name}' differ in width")


def xor_into(builder: CircuitBuilder, source: Register, target: Register) -> None:
    """``target ^= source`` bitwise; on a clean target this copies a basis value."""
    _same_width(source, target, "xor_into")
    for s, t in zip(source, target):
        builder.cx(s, t)


def not_register(builder: CircuitBuilder, reg: Register) -> None:
    for w in reg:
        builder.x(w)


def equal_into(builder: CircuitBuilder, a: Register, b: Register, target: int) -> None:
    """``target ^= (a == b)``: each bit's XNOR into scratch, their conjunction, undo."""
    _same_width(a, b, "equal_into")
    with builder.scratch("eq", a.width) as eq:
        with builder.record() as rec:
            for i in range(a.width):
                builder.cx(a[i], eq[i])
                builder.cx(b[i], eq[i])
                builder.x(eq[i])
        mcx_into(builder, eq.wires, target)
        builder.uncompute(rec)


def not_equal_into(builder: CircuitBuilder, a: Register, b: Register, target: int) -> None:
    equal_into(builder, a, b, target)
    builder.x(target)


def equal_into_inplace(builder: CircuitBuilder, a: Register, b: Register, target: int) -> None:
    """``target ^= (a == b)`` with ``b`` rewritten to ``not (a ^ b)`` and restored after:
    saves the w scratch wires of equal_into."""
    _same_width(a, b, "equal_into_inplace")
    with builder.record() as rec:
        for i in range(a.width):
            builder.cx(a[i], b[i])
            builder.x(b[i])
    mcx_into(builder, b.wires, target)
    builder.uncompute(rec)


def not_equal_into_inplace(builder: CircuitBuilder, a: Register, b: Register, target: int):
    equal_into_inplace(builder, a, b, target)
    builder.x(target)


def _ripple_carries(builder: CircuitBuilder, a: Register, b: Register, carries: Register) -> None:
    """``carries[i] ^= carry out of bit i`` of ``a + b``, with the MAJ trick of Cuccaro et al.

    The CNOT rewrites ``b[i] := a[i] ^ b[i]`` for ``i >= 1``; callers record this and
    uncompute it afterwards, and may read ``b[i]`` as ``a[i] ^ b[i]`` in between.
    """
    n = len(carries)
    if n == 0:
        return
    builder.ccx(a[0], b[0], carries[0])
    for i in range(1, n):
        builder.ccx(a[i], b[i], carries[i])
        builder.cx(a[i], b[i])
        builder.ccx(b[i], carries[i - 1], carries[i])


def add_into(builder: CircuitBuilder, a: Register, b: Register, s: Register) -> None:
    """Out-of-place ripple-carry addition: ``s ^= (a + b) mod 2^w``, both operands kept."""
    _same_width(a, b, "add_into")
    _same_width(a, s, "add_into")
    w = a.width
    if w == 1:
        builder.cx(a[0], s[0])
        builder.cx(b[0], s[0])
        return
    with builder.scratch("carry", w - 1) as c:
        with builder.record() as chain:
            _ripple_carries(builder, a, b, c)
        builder.cx(a[0], s[0])
        builder.cx(b[0], s[0])
        for i in range(1, w - 1):  # b[i] currently holds a[i] ^ b[i]
            builder.cx(b[i], s[i])
            builder.cx(c[i - 1], s[i])
        builder.cx(a[w - 1], s[w - 1])
        builder.cx(b[w - 1], s[w - 1])
        builder.cx(c[w - 2], s[w - 1])
        builder.uncompute(chain)


def less_than_into(builder: CircuitBuilder, a: Register, b: Register, target: int) -> None:
    """``target ^= (a < b)``, unsigned: the carry out of ``(not a) + b``."""
    _same_width(a, b, "less_than_into")
    w = a.width
    not_register(builder, a)
    if w == 1:
        builder.ccx(a[0], b[0], target)
    else:
        with builder.scratch("borrow", w - 1) as c:
            with builder.record() as chain:
                _ripple_carries(builder, a, b, c)
            builder.ccx(a[w - 1], b[w - 1], target)
            with builder.record() as top:
                builder.cx(a[w - 1], b[w - 1])
            builder.ccx(b[w - 1], c[w - 2], target)
            builder.uncompute(top)
            builder.uncompute(chain)
    not_register(builder, a)


def less_equal_into(builder: CircuitBuilder, a: Register, b: Register, target: int) -> None:
    less_than_into(builder, b, a, target)
    builder.x(target)


# operations with one constant operand: the constant never occupies a register


def _emit_constant_carries(builder: CircuitBuilder, a: Register, k: int, upto: int):
    """Carries of ``a + k`` into bits ``1..upto``; a carry is None when it is known zero."""
    carries: List[Optional[int]] = [None]
    scratch: List[Register] = []
    for i in range(upto):
        bit = (k >> i) & 1
        carry = carries[-1]
        if carry is None:
            carries.append(a[i] if bit else None)
            continue
        s = builder.allocate("kcarry", 1)
        scratch.append(s)
        if bit:
            or_into(builder, a[i], carry, s[0])
        else:
            builder.ccx(a[i], carry, s[0])
        carries.append(s[0])
    return carries, scratch


def _release_all(builder: CircuitBuilder, scratch: List[Register]) -> None:
    for reg in reversed(scratch):
        builder.release(reg)


def carry_out_with_constant(builder: CircuitBuilder, a: Register, k: int, target: int) -> None:
    """``target ^= (a + k) >> w``."""
    w = a.width
    with builder.record() as rec:
        carries, scratch = _emit_constant_carries(builder, a, k, w - 1)
    top_bit = (k >> (w - 1)) & 1
    carry = carries[-1]
    if carry is None:
        if top_bit:
            builder.cx(a[w - 1], target)
    elif top_bit:
        or_into(builder, a[w - 1], carry, target)
    else:
        builder.ccx(a[w - 1], carry, target)
    builder.uncompute(rec)
    _release_all(builder, scratch)


def add_const_into(builder: CircuitBuilder, a: Register, k: int, s: Register) -> None:
    """``s ^= (a + k) mod 2^w``."""
    _same_width(a, s, "add_const_into")
    w = a.width
    with builder.record() as rec:
        carries, scratch = _emit_constant_carries(builder, a, k, w - 1)
    for i in range(w):
        builder.cx(a[i], s[i])
        if (k >> i) & 1:
            builder.x(s[i])
        if carries[i] is not None:
            builder.cx(carries[i], s[i])
    builder.uncompute(rec)
    _release_all(builder, scratch)


def equal_const_into(builder: CircuitBuilder, a: Register, k: int, target: int) -> None:
    """``target ^= (a == k)``: X where ``k`` has a zero bit, conjunction, undo."""
    with builder.record() as rec:
        for i in range(a.width):
            if not (k >> i) & 1:
                builder.x(a[i])
    mcx_into(builder, a.wires, target)
    builder.uncompute(rec)


def not_equal_const_into(builder: CircuitBuilder, a: Register, k: int, target: int) -> None:
    equal_const_into(builder, a, k, target)
    builder.x(target)


def less_than_const_into(builder: CircuitBuilder, a: Register, k: int, target: int) -> None:
    """``target ^= (a < k)``: the carry out of ``(not a) + k``."""
    if k == 0:
        return  # nothing is below zero
    not_register(builder, a)
    carry_out_with_constant(builder, a, k, target)
    not_register(builder, a)


def const_less_than_into(builder: CircuitBuilder, k: int, a: Register, target: int) -> None:
    """``target ^= (k < a)``: the carry out of ``a + (not k)``."""
    if k == a.mask:
        return  # nothing exceeds the maximum
    carry_out_with_constant(builder, a, a.mask - k, target)


def less_equal_const_into(builder: CircuitBuilder, a: Register, k: int, target: int) -> None:
    const_less_than_into(builder, k, a, target)
    builder.x(target)


def const_less_equal_into(builder: CircuitBuilder, k: int, a: Register, target: int) -> None:
    less_than_const_into(builder, a, k, target)
    builder.x(target)


# in-place arithmetic: the operand register itself is transformed, and restored later


def add_const_inplace(builder: CircuitBuilder, a: Register, k: int) -> None:
    """``a := (a + k) mod 2^w`` in place. Carries are computed bottom-up; then each bit from
    the top down absorbs ``k[i] ^ carry[i]`` and its carry is uncomputed immediately."""
    w = a.width
    k &= a.mask
    if k == 0:
        return
    carries: List[Optional[int]] = [None]
    scratch: List[Register] = []
    records = [None]
    for i in range(w - 1):
        bit = (k >> i) & 1
        carry = carries[-1]
        if carry is None:
            carries.append(a[i] if bit else None)
            records.append(None)
            continue
        s = builder.allocate("kcarry", 1)
        scratch.append(s)
        with builder.record() as rec:
            if bit:
                or_into(builder, a[i], carry, s[0])
            else:
                builder.ccx(a[i], carry, s[0])
        carries.append(s[0])
        records.append(rec)
    for i in range(w - 1, 0, -1):
        if (k >> i) & 1:
            builder.x(a[i])
        if carries[i] is not None:
            builder.cx(carries[i], a[i])
        if records[i] is not None:
            builder.uncompute(records[i])
    if k & 1:
        builder.x(a[0])
    _release_all(builder, scratch)


def sub_const_inplace(builder: CircuitBuilder, a: Register, k: int) -> None:
    add_const_inplace(builder, a, (-k) & a.mask)


def add_inplace(builder: CircuitBuilder, a: Register, b: Register) -> None:
    """``b := (a + b) mod 2^w`` with one clean ancilla: the ripple-carry adder of Cuccaro
    et al. (MAJ up the chain, the top carry dropped, UMA back down)."""
    if set(a.wires) & set(b.wires):
        raise ValueError("in-place addition needs disjoint registers")
    _same_width(a, b, "add_inplace")
    w = a.width
    with builder.scratch("cin", 1) as cin:
        chain = [cin[0]] + [a[i] for i in range(w - 1)]
        for i in range(w):
            c = chain[i]
            builder.cx(a[i], b[i])
            builder.cx(a[i], c)
            builder.ccx(c, b[i], a[i])
        for i in range(w - 1, -1, -1):
            c = chain[i]
            builder.ccx(c, b[i], a[i])
            builder.cx(a[i], c)
            builder.cx(c, b[i])


def sub_inplace(builder: CircuitBuilder, a: Register, b: Register) -> None:
    """``b := (b - a) mod 2^w``: two's complement, ``b - a = not (not b + a)``."""
    not_register(builder, b)
    add_inplace(builder, a, b)
    not_register(builder, b)
