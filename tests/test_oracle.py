"""The phase oracle: every lowering, checked on every basis state."""

import dataclasses

import pytest
from conftest import EXAMPLE_FILES, ROOT, X_PLUS_Y, example, load, names, program

from qcc import LEVELS, build_oracle
from qcc.reversible import CZ, Z
from qcc.verify import verify_oracle_signs

O0, O1, O2 = LEVELS[0], LEVELS[1], LEVELS[2]
BENCH = ROOT / "benchmarks"


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=names(EXAMPLE_FILES))
def test_oracle_has_the_right_sign_on_every_basis_state(path, level):
    oracle = build_oracle(load(path), LEVELS[level])
    assert verify_oracle_signs(oracle).ok
    assert oracle.block.outputs == () and oracle.block.gate_counts()["H"] == 0
    assert oracle.block.scratch_wires == set(range(oracle.search_bits, oracle.block.n_wires))


def test_flag_oracle_is_compute_z_uncompute():
    oracle = build_oracle(program(X_PLUS_Y), O0)
    gates, n = oracle.block.gates, oracle.compute_gate_count
    assert len(gates) == 2 * n + 1 and gates[n] == Z(oracle.layout.flag[0])
    assert gates[n + 1 :] == tuple(reversed(gates[:n])) and "flag" in oracle.structure()


def test_sign_check_catches_a_wrong_sign_pattern():
    oracle = build_oracle(program(X_PLUS_Y), O0)
    gates = list(oracle.block.gates)
    z_index = next(i for i, g in enumerate(gates) if g.kind == "Z")
    gates[z_index] = Z(0)  # a phase on a search bit instead of the flag: labels still untouched
    wrong = dataclasses.replace(oracle, block=dataclasses.replace(oracle.block, gates=tuple(gates)))
    check = verify_oracle_signs(wrong)
    assert not check.ok and "sign" in check.detail


def test_programs_without_constraints_or_registers():
    for source in ("uint x : 1;", ""):
        for options in (O0, O1, O2):
            oracle = build_oracle(program(source), options)
            assert verify_oracle_signs(oracle).ok


def test_mask_lowering_is_one_cz_for_tiny_and():
    oracle = build_oracle(example("tiny_and.qc"), O1)
    assert (
        oracle.lowering == "mask"
        and list(oracle.block.gates) == [CZ(0, 1)]
        and oracle.block.n_wires == 2
    )
    assert build_oracle(example("tiny_and.qc"), O2).lowering == "mask"


def test_mask_lowering_with_zero_bits_and_its_fallback():
    oracle = build_oracle(program("uint a : 2; uint b : 3; require a == 2 and b == 5;"), O1)
    assert oracle.lowering == "mask" and [g.kind for g in oracle.block.gates].count("X") == 4
    assert verify_oracle_signs(oracle).ok
    assert build_oracle(example("boolean_mix.qc"), O1).lowering == "direct"
    assert (
        build_oracle(
            program("uint p : 1; uint q : 1; require p != 0; require q == 1;"), O1
        ).lowering
        == "mask"
    )


def test_direct_lowering_has_no_flag_qubit():
    for path in EXAMPLE_FILES:
        oracle = build_oracle(load(path), dataclasses.replace(O1, phase="direct"))
        assert (
            oracle.layout.flag is None
            and oracle.lowering == "direct"
            and verify_oracle_signs(oracle).ok
        )


def test_boolean_oracles_become_a_few_phase_gates():
    oracle = build_oracle(example("boolean_mix.qc"), O2)
    counts = oracle.block.gate_counts()
    assert (
        oracle.lowering == "anf" and counts["total"] == 4 and counts["Z"] == 1 and counts["CZ"] == 3
    )
    wide = build_oracle(load(BENCH / "wide_boolean.qc"), O2)  # p*r ^ q*s ^ p*(q^r)*s
    counts = wide.block.gate_counts()
    assert wide.lowering == "anf" and counts["CZ"] == 2 and counts["CCZ"] == 1 and counts["CX"] == 2
    assert "3 monomials" in wide.structure() and "p*r" in wide.structure()


def test_global_phase_is_dropped_and_recorded():
    taut = build_oracle(load(ROOT / "examples" / "edge_cases" / "tautology.qc"), O2)
    assert len(taut.block.gates) == 0 and taut.global_phase_dropped and verify_oracle_signs(taut).ok
    assert build_oracle(
        load(ROOT / "examples" / "edge_cases" / "tautology.qc"), O1
    ).global_phase_dropped
    negated = build_oracle(program("uint p : 1; uint q : 1; require not (p == 1 and q == 1);"), O2)
    assert (
        negated.lowering == "anf"
        and negated.global_phase_dropped
        and verify_oracle_signs(negated).ok
    )
    assert not build_oracle(example("boolean_mix.qc"), O2).global_phase_dropped
    assert not build_oracle(example("x_plus_y.qc"), O1).global_phase_dropped


def test_structure_labels_the_dropped_phase_and_never_claims_a_gate_for_nothing():
    tautology = load(ROOT / "examples" / "edge_cases" / "tautology.qc")
    for options in (O1, O2):
        text = build_oracle(tautology, options).structure()
        assert text == "identity up to a global phase: fine for Grover, not for controlled use"
    negated = build_oracle(program("uint p : 1; uint q : 1; require not (p == 1 and q == 1);"), O2)
    assert negated.block.gates and negated.structure().endswith(
        "(-1)^f up to a global phase: fine for Grover, not for controlled use"
    )
    unsat = build_oracle(program("uint x : 2; require x < 0;"), O1)  # folds to false
    assert (
        "multi-controlled Z" not in unsat.structure() and "nothing is marked" in unsat.structure()
    )
    assert "global phase" not in build_oracle(example("boolean_mix.qc"), O2).structure()


def test_the_cheaper_lowering_is_chosen_and_the_decision_recorded():
    direct = build_oracle(load(BENCH / "six_ones_or_two.qc"), O2)  # a degree-8 monomial
    assert direct.lowering == "direct" and direct.layout.anf["decision"] == "direct"
    assert "exceed" in direct.layout.anf["reason"] and direct.layout.anf["direct_estimate"] > 0
    mix = build_oracle(example("boolean_mix.qc"), O2)
    assert (
        mix.layout.anf["decision"] == "anf"
        and mix.layout.anf["estimate"] <= mix.layout.anf["direct_estimate"]
    )
    assert build_oracle(load(BENCH / "two_constants.qc"), O2).layout.anf["decision"] == "mask"


def test_opaque_predicates_appear_in_monomials_and_are_uncomputed():
    oracle = build_oracle(load(BENCH / "four_bit_sum.qc"), O2)
    assert oracle.lowering == "anf" and oracle.layout.anf["opaque_nodes"]
    assert any("[" in text for text in oracle.layout.anf["monomial_texts"])
    assert verify_oracle_signs(oracle).ok
