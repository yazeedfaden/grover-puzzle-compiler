# The puzzle language

A program declares fixed-width unsigned registers and the conditions they must satisfy.
Its meaning is the set of register assignments for which every `require` holds.

```
uint x : 2;
uint y : 2;
let s = x + y;
require s == 3;
require x < y;
```

## Statements

Every statement ends with `;`. Comments start with `//` and run to the end of the line.

| Statement | Meaning |
| --- | --- |
| `uint NAME : W;` | A search register of `W` bits (1 to 4), holding `0` to `2^W - 1`. |
| `let NAME = EXPR;` | A name for an expression that later statements can use; no search bits. |
| `require EXPR;` | A condition. `EXPR` must be Boolean. |

Names must be declared before use, and each name is defined once. The registers together
form the search register, first declaration in the low bits, at most 10 bits in all.

## Expressions

From loosest to tightest binding:

| Operators | Operands | Result |
| --- | --- | --- |
| `or` | Bool, Bool | Bool |
| `and` | Bool, Bool | Bool |
| `not` | Bool | Bool |
| `==` `!=` `<` `<=` `>` `>=` | two integers of the same width | Bool |
| `+` | two integers of the same width | integer of that width |

Integer literals are decimal (`13`), binary (`0b1101`) or hexadecimal (`0xd`). A literal
takes its width from the register it is combined with, so `x + 1` with `x : 2` makes the
`1` two bits wide, and `x + 7` is an error because 7 does not fit. A comparison of two
literals with no register anywhere in it is an error too, since no width can be inferred.

`a > b` is read as `b < a` and `a >= b` as `b <= a`. Comparisons cannot be chained: write
`a < b and b < c` instead of `a < b < c`. Comparisons are unsigned.

`+` wraps around: on `W` bits the result is taken modulo `2^W`. So with `x : 2`,
`require x == 3 + 1;` is satisfied only by `x = 0`, and `qcc check` prints a note
saying that `3 + 1` wrapped to 0.

There is no subtraction, multiplication, widening or Boolean literal yet.

## Rewrites the compiler is allowed to make

The passes in `qcc/passes/` only use identities that hold under wraparound: `+` is
commutative and associative modulo `2^W`, `x + 0` is `x`, constants fold modulo `2^W`,
`==` and `!=` are symmetric, `x == x` is true, `x < 0` is false, `x <= 2^W - 1` is true,
Boolean algebra, a repeated constraint counts once, and a constant addend can be
cancelled from both sides of an equality (adding a constant is a bijection on residues).
Nothing rewrites `<` or `<=` by cancelling addends, because `u + k < v + k` is not
`u < v` once a sum wraps around.
