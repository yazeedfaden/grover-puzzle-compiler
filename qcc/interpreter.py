"""The plain classical interpreter. Every compilation stage is checked against it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterator, List, Mapping

from .language import ast as A

if TYPE_CHECKING:
    from .language.checker import CheckedProgram

Assignment = Dict[str, int]


def eval_expr(expr: A.Expr, env: Mapping[str, object]):
    """Evaluate a type-checked expression; `+` wraps modulo 2^width."""
    if isinstance(expr, A.Literal):
        return expr.value
    if isinstance(expr, A.Name):
        return env[expr.name]
    if isinstance(expr, A.Add):
        return (eval_expr(expr.left, env) + eval_expr(expr.right, env)) & expr.ty.max_value
    if isinstance(expr, A.Compare):
        left, right = eval_expr(expr.left, env), eval_expr(expr.right, env)
        if expr.op == "==":
            return left == right
        if expr.op == "!=":
            return left != right
        if expr.op == "<":
            return left < right
        return left <= right
    if isinstance(expr, A.And):
        return bool(eval_expr(expr.left, env)) and bool(eval_expr(expr.right, env))
    if isinstance(expr, A.Or):
        return bool(eval_expr(expr.left, env)) or bool(eval_expr(expr.right, env))
    return not eval_expr(expr.operand, env)


def bind(checked: "CheckedProgram", assignment: Mapping[str, int]) -> Dict[str, object]:
    """Register values plus every `let`, evaluated in order."""
    env: Dict[str, object] = dict(assignment)
    for let in checked.lets:
        env[let.name] = eval_expr(let.expr, env)
    return env


def evaluate(checked: "CheckedProgram", assignment: Mapping[str, int]) -> bool:
    """True exactly when every `require` holds."""
    env = bind(checked, assignment)
    return all(bool(eval_expr(req.expr, env)) for req in checked.requires)


def encode(checked: "CheckedProgram", assignment: Mapping[str, int]) -> int:
    """Pack an assignment into one integer: the first register in the low bits."""
    return sum(assignment[reg.name] << reg.offset for reg in checked.registers)


def decode(checked: "CheckedProgram", k: int) -> Assignment:
    return {reg.name: (k >> reg.offset) & reg.mask for reg in checked.registers}


def assignments(checked: "CheckedProgram") -> Iterator[Assignment]:
    for k in range(checked.domain_size):
        yield decode(checked, k)


def solutions(checked: "CheckedProgram") -> List[Assignment]:
    return [a for a in assignments(checked) if evaluate(checked, a)]
