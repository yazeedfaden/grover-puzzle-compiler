"""From the typed graph to a reversible compute circuit: wire ``i`` is bit ``i`` of the
assignment, kept nodes stay in a register, clean nodes are recomputed and uncomputed."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .ir import Graph, Node, build_graph
from .language.checker import CheckedProgram
from .passes.fold import fold_graph
from .passes.liveness import LivenessPlan, liveness_plan
from .passes.options import CompileOptions, LEVELS
from .reversible.builder import CircuitBuilder, WireAllocator
from .reversible.ir import Block, Register
from .reversible.primitives import (
    add_const_inplace,
    add_const_into,
    add_inplace,
    add_into,
    const_less_equal_into,
    const_less_than_into,
    equal_const_into,
    equal_into,
    equal_into_inplace,
    less_equal_const_into,
    less_equal_into,
    less_than_const_into,
    less_than_into,
    mcx_into,
    not_equal_const_into,
    not_equal_into,
    not_equal_into_inplace,
    or_into,
    sub_const_inplace,
    sub_inplace,
    xor_into,
)

LOWERABLE_WITH_CONSTANT = ("add", "eq", "ne", "lt", "le")


@dataclass(frozen=True)
class Resources:
    """Logical resources of a circuit: qubits, elementary gate counts and depth."""

    search_bits: int
    qubits: int
    gates: Dict[str, int]
    depth: int

    def describe(self) -> str:
        g = self.gates
        kinds = ", ".join(f"{k} {v}" for k, v in g.items() if k != "total" and v)
        head = f"{self.qubits} qubits ({self.search_bits} search), {g['total']} gates"
        return f"{head} ({kinds}), depth {self.depth}"


@dataclass
class ComputeLayout:
    """Where the compute circuit put things, and how the oracle applied its phase."""

    flag: Optional[Register]  # None when the oracle marks the phase without a flag qubit
    workspace: List[Register]  # kept node registers, holding values at the end
    registers: Dict[int, Register]  # node id -> register, for registers, kept nodes, the flag
    copies: List[Tuple[int, Register]]  # (node id, copy register) for `x + x`-style operands
    plan: LivenessPlan
    emitted: Dict[int, int]  # how many times each node's computation was emitted
    lowering: str = "flag"  # flag | direct | mask | anf
    lowered_constants: List[Tuple[int, int]] = field(default_factory=list)
    anf: Optional[dict] = None  # summary of the normal form, or of why it was not used
    inplace: List[str] = field(default_factory=list)  # in-place transforms (and their undo)
    peephole_removed: int = 0
    global_phase_dropped: bool = False  # the oracle applies -(-1)^f: a constant term was dropped

    @property
    def workspace_wires(self) -> int:
        return sum(r.width for r in self.workspace)


def allocate_search(builder: CircuitBuilder, checked: CheckedProgram) -> Tuple[Register, ...]:
    """The search registers in declaration order; must be the first allocation."""
    assert builder.n_wires == 0
    return tuple(builder.allocate(r.name, r.width) for r in checked.registers)


def prepare_graph(checked: CheckedProgram, options: CompileOptions) -> Graph:
    """The typed graph after the graph passes the options turn on."""
    graph = build_graph(checked)
    if options.canonical:
        from .passes.canonical import canonicalize_graph

        graph = canonicalize_graph(graph)
    if options.fold:
        graph = fold_graph(graph, cancel_addends=options.cancel_addends)
    return graph


class Emitter:
    """Demand-driven emission of node values into registers."""

    def __init__(
        self,
        builder: CircuitBuilder,
        checked: CheckedProgram,
        graph: Graph,
        search: Tuple[Register, ...],
        options: CompileOptions,
        mode: str = "flag",
    ):
        self.builder = builder
        self.checked = checked
        self.graph = graph
        self.search = search
        self.options = options
        self.mode = mode  # "flag": the flag node goes into the flag register; "roots": no flag
        self.plan = liveness_plan(graph, options.keep, options)
        self.registers: Dict[int, Register] = {}
        self.workspace: List[Register] = []
        self.copies: List[Tuple[int, Register]] = []
        self.emitted: Dict[int, int] = {}
        self.lowered_constants: List[Tuple[int, int]] = []
        self.inplace: List[str] = []
        self.flag: Optional[Register] = None
        for node in graph:
            if node.op == "reg":
                self.registers[node.id] = search[checked.register(node.name).index]

    def run(self) -> ComputeLayout:
        self.flag = self.builder.allocate("flag", 1)
        self.emit(self.graph.node(self.graph.flag))
        return self.layout()

    def layout(self) -> ComputeLayout:
        return ComputeLayout(
            self.flag,
            self.workspace,
            self.registers,
            self.copies,
            self.plan,
            self.emitted,
            "flag" if self.mode == "flag" else "direct",
            self.lowered_constants,
            None,
            self.inplace,
        )

    def _mentions(self, node_id: int, target: int) -> bool:
        stack = [node_id]
        seen = set()
        while stack:
            current = stack.pop()
            if current == target:
                return True
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self.graph.node(current).args)
        return False

    def _inplace_plans(self, node: Node) -> Dict[int, tuple]:
        """Per operand index: ('const', u, k) or ('reg', u, v) when a sum operand can be
        formed by transforming a register in place instead of materialising the sum.
        Only safe when the other operand does not read the transformed register."""
        if not self.options.inplace_arith or node.op not in ("eq", "ne", "lt", "le"):
            return {}
        plans: Dict[int, tuple] = {}
        a, b = node.args
        for index, (this, other) in enumerate(((a, b), (b, a))):
            n = self.graph.node(this)
            if n.op != "add":
                continue
            u, v = n.args
            nu, nv = self.graph.node(u), self.graph.node(v)
            if nv.op == "const" and nu.op != "const":
                if not self._mentions(other, u):
                    plans[index] = ("const", u, nv.value)
            elif nu.op == "const" and nv.op != "const":
                if not self._mentions(other, v):
                    plans[index] = ("const", v, nu.value)
            elif nu.op != "const" and nv.op != "const" and u != v:
                if not self._mentions(other, u) and not self._mentions(other, v):
                    plans[index] = ("reg", u, v)
        if len(plans) == 2:  # both sides are sums: the transformed registers must not overlap
            left, right = plans[0], plans[1]
            touched_left = {left[1]} | ({left[2]} if left[0] == "reg" else set())
            touched_right = {right[1]} | ({right[2]} if right[0] == "reg" else set())
            if touched_left & touched_right:
                del plans[1]
        return plans

    def emit_roots(self) -> List[Tuple[Register, bool]]:
        """Compute the constraint roots (no flag); (register, is_temporary) per root."""
        flag = self.graph.node(self.graph.flag)
        if flag.op == "const":
            return []
        root_ids = list(flag.args) if flag.op == "all" else [flag.id]
        return [self.operand(r) for r in root_ids]

    def operand(self, node_id: int) -> Tuple[Register, bool]:
        """A live register holding the node's value, and whether it must be uncomputed."""
        if node_id in self.registers:
            return self.registers[node_id], False
        node = self.graph.node(node_id)
        reg = self.emit(node)
        if self.plan.is_kept(node_id):
            self.registers[node_id] = reg
            self.workspace.append(reg)
            return reg, False
        return reg, True

    def _constant_operand(self, node: Node) -> Optional[Tuple[int, int]]:
        if not self.options.constants or node.op not in LOWERABLE_WITH_CONSTANT:
            return None
        consts = [
            (i, self.graph.node(a))
            for i, a in enumerate(node.args)
            if self.graph.node(a).op == "const"
        ]
        if len(consts) != 1:
            return None
        index, const = consts[0]
        return index, const.value

    def emit(self, node: Node, out: Optional[Register] = None) -> Register:
        """``out ^= value(node)``; clean operands are computed inside and uncomputed after."""
        builder = self.builder
        self.emitted[node.id] = self.emitted.get(node.id, 0) + 1
        lowered = self._constant_operand(node)
        plans = self._inplace_plans(node)
        operands: List[Optional[Register]] = []
        temporaries: List[Tuple[Node, Register]] = []
        undo: List[Tuple[str, Register, object]] = []
        for i, arg in enumerate(node.args):
            if lowered is not None and i == lowered[0]:
                operands.append(None)
                continue
            plan = plans.get(i)
            if plan is None:
                reg, temporary = self.operand(arg)
                operands.append(reg)
                if temporary:
                    temporaries.append((self.graph.node(arg), reg))
                continue
            if plan[0] == "const":
                _, u, k = plan
                reg_u, temp_u = self.operand(u)
                if temp_u:
                    temporaries.append((self.graph.node(u), reg_u))
                add_const_inplace(builder, reg_u, k)
                undo.append(("const", reg_u, k))
                self.inplace.append(f"`{self.graph.text(u)}` += {k} in place, restored after")
                operands.append(reg_u)
            else:
                _, u, v = plan
                reg_u, temp_u = self.operand(u)
                if temp_u:
                    temporaries.append((self.graph.node(u), reg_u))
                reg_v, temp_v = self.operand(v)
                if temp_v:
                    temporaries.append((self.graph.node(v), reg_v))
                add_inplace(builder, reg_u, reg_v)
                undo.append(("reg", reg_v, reg_u))
                self.inplace.append(
                    f"`{self.graph.text(v)}` += `{self.graph.text(u)}` in place, restored after"
                )
                operands.append(reg_v)
        if out is None:
            if node.id == self.graph.flag and self.mode == "flag":
                out = self.flag
                self.registers[node.id] = out
            else:
                out = builder.allocate(f"n{node.id}", node.width)
        copy: Optional[Register] = None
        if len(operands) == 2 and operands[0] is not None and operands[0] == operands[1]:
            # Both operands are the same register (`x + x`, `x < x`): copy one first.
            copy = builder.allocate(f"n{node.id}.copy", operands[0].width)
            xor_into(builder, operands[0], copy)
            self.copies.append((node.id, copy))
            operands[1] = copy
        if lowered is not None:
            self.lowered_constants.append((node.id, lowered[1]))
        _emit_op(builder, node, operands, out, self.options, lowered)
        if copy is not None:
            xor_into(builder, operands[0], copy)  # XOR again: the copy is zero
            builder.release(copy)
        for kind, reg, extra in reversed(undo):
            if kind == "const":
                sub_const_inplace(builder, reg, extra)
            else:
                sub_inplace(builder, extra, reg)
        for arg_node, reg in reversed(temporaries):
            self.emit(arg_node, out=reg)  # the second emission returns reg to zero
            builder.release(reg)
        return out


def _emit_op(builder, node: Node, operands, out: Register, options, lowered) -> None:
    op = node.op
    if lowered is not None:
        index, k = lowered
        reg = operands[1 - index]
        constant_on_right = index == 1
        if op == "add":
            add_const_into(builder, reg, k, out)
        elif op == "eq":
            equal_const_into(builder, reg, k, out[0])
        elif op == "ne":
            not_equal_const_into(builder, reg, k, out[0])
        elif op == "lt":
            if constant_on_right:
                less_than_const_into(builder, reg, k, out[0])
            else:
                const_less_than_into(builder, k, reg, out[0])
        elif constant_on_right:
            less_equal_const_into(builder, reg, k, out[0])
        else:
            const_less_equal_into(builder, k, reg, out[0])
        return
    if op == "const":
        for i in range(node.width):
            if (node.value >> i) & 1:
                builder.x(out[i])
    elif op == "all":
        mcx_into(builder, [r[0] for r in operands], out[0])
    elif op == "not":
        builder.cx(operands[0][0], out[0])
        builder.x(out[0])
    elif op == "add":
        add_into(builder, operands[0], operands[1], out)
    elif op == "eq":
        fn = equal_into_inplace if options.inplace_equality else equal_into
        fn(builder, operands[0], operands[1], out[0])
    elif op == "ne":
        fn = not_equal_into_inplace if options.inplace_equality else not_equal_into
        fn(builder, operands[0], operands[1], out[0])
    elif op == "lt":
        less_than_into(builder, operands[0], operands[1], out[0])
    elif op == "le":
        less_equal_into(builder, operands[0], operands[1], out[0])
    elif op == "and":
        builder.ccx(operands[0][0], operands[1][0], out[0])
    else:
        or_into(builder, operands[0][0], operands[1][0], out[0])


def emit_compute(builder, checked, graph, search, options) -> ComputeLayout:
    """Emit the compute circuit into ``builder``; allocates the flag and the workspace."""
    return Emitter(builder, checked, graph, search, options).run()


@dataclass
class ComputeCircuit:
    checked: CheckedProgram
    graph: Graph
    block: Block
    search: Tuple[Register, ...]
    layout: ComputeLayout
    options: CompileOptions

    @property
    def flag(self) -> Register:
        return self.layout.flag

    @property
    def node_registers(self) -> Dict[int, Register]:
        return self.layout.registers

    def report(self) -> Resources:
        block = self.block
        search_bits = sum(r.width for r in self.search)
        return Resources(search_bits, block.n_wires, block.gate_counts(), block.depth())


def compile_program(checked: CheckedProgram, options: Optional[CompileOptions] = None):
    """Compile a checked program to its compute circuit ``C`` (flag = the condition)."""
    options = options or LEVELS[2]
    graph = prepare_graph(checked, options)
    builder = CircuitBuilder(WireAllocator(reuse_released=options.reuse_scratch))
    search = allocate_search(builder, checked)
    layout = emit_compute(builder, checked, graph, search, options)
    block = builder.finish("compute", search, (layout.flag,), tuple(layout.workspace))
    if options.peephole:
        from .passes.peephole import cleanup

        cleaned = cleanup(block.gates)
        layout.peephole_removed = len(block.gates) - len(cleaned)
        block = Block(
            block.name,
            cleaned,
            block.inputs,
            block.outputs,
            block.scratch,
            block.n_wires,
            block.dirty_scratch,
        )
    return ComputeCircuit(checked, graph, block, search, layout, options)
