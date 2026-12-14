from conftest import ROOT

from qcc.cli import main

EXAMPLE = str(ROOT / "examples" / "x_plus_y.qc")
TINY = str(ROOT / "examples" / "tiny_and.qc")


def test_check_prints_layout_and_condition(capsys):
    assert main(["check", EXAMPLE]) == 0
    out = capsys.readouterr().out
    assert "Search bits: 4" in out and "x + y == 3 and x < y" in out and "modulo 4" in out


def test_enumerate_lists_the_two_answers(capsys):
    assert main(["enumerate", EXAMPLE]) == 0
    out = capsys.readouterr().out
    assert "2 of 16" in out and "x=0, y=3" in out and "encoding 12 (1100)" in out


def test_invalid_and_missing_files_report_to_stderr(capsys):
    assert main(["check", str(ROOT / "examples" / "invalid" / "mixed_width.qc")]) == 1
    assert "type error: mixed widths" in capsys.readouterr().err
    assert main(["check", "examples/does_not_exist.qc"]) == 1
    assert "cannot read file" in capsys.readouterr().err


def test_compile_defaults_to_o2_and_verifies(capsys):
    assert main(["compile", EXAMPLE, "--verify"]) == 0
    out = capsys.readouterr().out
    assert "O2:" in out and "Grover iterations: 2" in out and "normal form" in out
    assert "Verification: pass" in out and "oracle signs: passed (16 cases)" in out


def test_compile_writes_qasm(capsys, tmp_path):
    out_file = tmp_path / "x_plus_y.qasm"
    assert main(["compile", EXAMPLE, "-O1", "--qasm", str(out_file)]) == 0
    text = out_file.read_text(encoding="utf-8")
    assert text.startswith("OPENQASM 3") and "measure" in text and "O1:" in capsys.readouterr().out


def test_compile_best_picks_a_candidate(capsys):
    assert main(["compile", TINY, "--best"]) == 0
    out = capsys.readouterr().out
    assert "Candidates" in out and "Chosen: O" in out


def test_search_simulates_and_samples(capsys):
    assert main(["search", EXAMPLE, "--shots", "300", "--seed", "2"]) == 0
    out = capsys.readouterr().out
    assert "2 solutions" in out and "Grover iterations: 2" in out and "Exact simulation" in out
    assert "observed success" in out and "x=0, y=3" in out


def test_search_on_the_widest_example_uses_o2_and_simulates(capsys):
    assert main(["search", str(ROOT / "examples" / "max_width.qc")]) == 0
    out = capsys.readouterr().out
    assert "Search circuit: 13 qubits" in out and "Exact simulation" in out and "skipped" not in out


def test_search_without_the_solution_count(capsys):
    assert main(["search", EXAMPLE, "--unknown-count", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "not used" in out and "Found a solution" in out and "oracle calls" in out


def test_native_counts_gates_and_runs_with_noise(capsys):
    assert main(["native", TINY, "--noisy", "--shots", "100"]) == 0
    out = capsys.readouterr().out
    assert "native two-qubit gates" in out and "noise model" in out and "guessing 0.2500" in out
