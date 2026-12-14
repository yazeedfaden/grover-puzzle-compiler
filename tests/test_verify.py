"""The combined verification, on every puzzle at every level and on random programs."""

import dataclasses
import random
import time

import pytest
from conftest import ALL_FILES, example, load, names, random_program

from qcc import LEVELS, build_oracle, build_search, check, parse, verify_program
from qcc.reversible import Z
from qcc.verify import first_failure, verify_oracle_signs, verify_search

O2 = LEVELS[2]


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize("path", ALL_FILES, ids=names(ALL_FILES))
def test_every_puzzle_passes_every_check(path, level):
    checks = verify_program(load(path), LEVELS[level])
    assert first_failure(checks) is None, first_failure(checks)
    assert [c.name for c in checks] == ["compute circuit", "oracle signs", "search simulation"]


def test_a_wrong_relative_phase_fails_the_sign_check():
    oracle = build_oracle(example("boolean_mix.qc"), O2)
    wrong = dataclasses.replace(
        oracle, block=dataclasses.replace(oracle.block, gates=oracle.block.gates + (Z(0),))
    )
    check_ = verify_oracle_signs(wrong)
    assert not check_.ok and "sign" in check_.detail and "FAILED" in check_.summary()


def test_a_broken_diffuser_fails_the_search_simulation():
    search = build_search(example("x_plus_y.qc"), options=O2)
    diffusion = search.diffusion_gates[:-1]
    broken = dataclasses.replace(
        search,
        diffusion_gates=diffusion,
        block=dataclasses.replace(
            search.block,
            gates=search.prep_gates + (search.oracle_gates + diffusion) * search.iterations,
        ),
    )
    check_ = verify_search(broken)
    assert not check_.ok and "deviates" in check_.detail


def test_wide_circuits_are_sign_checked_but_not_simulated():
    checked = example("max_width.qc")
    checks = verify_program(checked, LEVELS[0])  # 46 qubits at -O0
    assert checks[1].ok and checks[1].cases == 256
    assert checks[2].skipped and "limit" in checks[2].summary()
    assert first_failure(checks) is None


def test_two_hundred_random_programs_at_every_level_in_under_a_minute():
    started = time.time()
    rng = random.Random(2026)
    programs = 0
    while programs < 200:
        source = random_program(rng)
        try:
            checked = check(parse(source))
        except Exception:
            continue  # a literal too wide for its register: not a compiler case
        programs += 1
        for level in (0, 1, 2):
            oracle = build_oracle(checked, LEVELS[level])
            check_ = verify_oracle_signs(oracle)
            assert check_.ok, (source, level, check_.detail)
    assert time.time() - started < 60
