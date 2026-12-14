import pytest
from conftest import ALL_FILES, X_PLUS_Y, load, names, program

from qcc.interpreter import assignments, evaluate
from qcc.ir import build_graph
from qcc.language.types import Bool, UInt


def graph_of(source):
    return build_graph(program(source))


def test_example_graph_structure():
    g = graph_of(X_PLUS_Y)
    assert [n.op for n in g] == ["reg", "reg", "add", "const", "eq", "lt", "all"]
    assert g.uses[0] == 2 and g.uses[1] == 2  # x and y feed the addition and the comparison
    assert g.node(2).ty == UInt(2) and g.node(4).ty == Bool() and g.node(4).width == 1
    assert g.roots == [4, 5] and g.flag == 6
    assert g.text(6) == "x + y == 3 and x < y" and g.node(2).span.line == 3
    assert g.register_nodes == {"x": 0, "y": 1}


def test_identical_subexpressions_are_shared():
    g = graph_of("uint x:2; uint y:2; require x + y == 3; require x + y < 2 or x + y == 0;")
    adds = [n for n in g if n.op == "add"]
    assert len(adds) == 1 and g.uses[adds[0].id] == 3


def test_named_expressions_and_repeated_constraints():
    g = graph_of("uint a:3; uint b:3; let s = a + b; require s == 5; require s != 0;")
    assert g.lets == {"s": 2} and g.uses[2] == 2 and g.text(g.flag) == "a + b == 5 and a + b != 0"
    g = graph_of("uint x:2; uint y:2; require x < y; require x < y;")
    assert g.roots[0] == g.roots[1] and g.node(g.flag).args == (g.roots[0],)


def test_ids_are_topological_and_stable():
    a, b = graph_of(X_PLUS_Y), graph_of(X_PLUS_Y)
    assert [(n.id, n.op, n.args) for n in a] == [(n.id, n.op, n.args) for n in b]
    assert all(arg < n.id for n in a for arg in n.args)


def test_no_requires_means_constant_true_flag():
    g = graph_of("uint x:1;")
    assert g.node(g.flag).args == () and g.text(g.flag) == "true" and g.satisfied({"x": 1})


@pytest.mark.parametrize("path", ALL_FILES, ids=names(ALL_FILES))
def test_graph_evaluation_matches_interpreter(path):
    checked = load(path)
    g = build_graph(checked)
    for assignment in assignments(checked):
        assert g.satisfied(assignment) == evaluate(checked, assignment)
