"""Draw every figure in figures/ from the files in results/ (python scripts/make_figures.py)."""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

BLUE, VERMILLION, BLACK = "#0072B2", "#D55E00", "#000000"  # Okabe-Ito colours

plt.rcParams.update(
    {"font.size": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10}
)


def read_rows():
    with (RESULTS / "benchmarks.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            if key in ("program", "best_choice", "o2_oracle_lowering"):
                continue
            row[key] = float(value) if value not in ("", "None") else None
    return rows


def wilson(successes, trials, z=1.959964):
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)
    print("wrote", name)


def gates_by_level(rows):
    rows = sorted(rows, key=lambda r: r["o0_2q"])
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(x, [r["o0_2q"] for r in rows], "o", color=BLACK, label="-O0: straight lowering")
    ax.plot(
        x,
        [r["o1_2q"] for r in rows],
        "s",
        color=BLUE,
        label="-O1: folding, constants, cheaper predicates",
    )
    ax.plot(
        x,
        [r["o2_2q"] for r in rows],
        "^",
        color=VERMILLION,
        label="-O2: normal form, in-place sums, planner",
    )
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels([r["program"] for r in rows], rotation=90)
    ax.set_ylabel("native two-qubit gates (log)")
    ax.set_xlabel("benchmark puzzle, sorted by the -O0 count")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")
    save(fig, "gates_by_level.png")
    ratios = [r["o0_2q"] / r["o2_2q"] for r in rows]
    span = f"range {min(ratios):.1f}x to {max(ratios):.1f}x"
    print(f"  median reduction -O0 to -O2: {statistics.median(ratios):.1f}x; {span}")
    worse = [r for r in rows if r["o1_2q"] > r["o0_2q"]]
    worst = max(worse, key=lambda r: r["o1_2q"] / r["o0_2q"])
    gap = f"{worst['program']} {worst['o1_2q']:.0f} against {worst['o0_2q']:.0f}"
    print(f"  -O1 loses to -O0 on {len(worse)} of {len(rows)} puzzles; worst {gap}")
    helped = [r for r in rows if r["best_2q"] < r["o2_2q"]]
    saving = max((1 - r["best_2q"] / r["o2_2q"] for r in helped), default=0)
    print(f"  --best helps on {len(helped)} puzzles, by up to {100 * saving:.0f} percent")
    qiskit = sum(1 for r in rows if r["o2_2q"] < r["o2_toffoli_2q"])
    toffoli = sum(1 for r in rows if r["o2_toffoli_2q"] < r["o2_2q"])
    print(f"  -O2 diffusers: Qiskit lower on {qiskit}, Toffoli lower on {toffoli} of {len(rows)}")


def vs_phaseoracle(rows):
    rows = [r for r in rows if r["phaseoracle_2q"]]
    boolean = [r for r in rows if _is_boolean(r)]
    arithmetic = [r for r in rows if r not in boolean]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(
        [r["phaseoracle_2q"] for r in boolean],
        [r["o2_oracle_2q"] for r in boolean],
        "o",
        color=BLUE,
        label="Boolean puzzles",
    )
    ax.plot(
        [r["phaseoracle_2q"] for r in arithmetic],
        [r["o2_oracle_2q"] for r in arithmetic],
        "^",
        color=VERMILLION,
        label="puzzles with +",
    )
    lo = min(min(r["phaseoracle_2q"], r["o2_oracle_2q"]) for r in rows) * 0.7
    hi = max(max(r["phaseoracle_2q"], r["o2_oracle_2q"]) for r in rows) * 1.4
    ax.plot([lo, hi], [lo, hi], "--", color=BLACK, linewidth=1, label="same count")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Qiskit PhaseOracleGate, native two-qubit gates (log)")
    ax.set_ylabel("my -O2 oracle, native two-qubit gates (log)")
    worse = [r for r in rows if r["o2_oracle_2q"] > r["phaseoracle_2q"]]
    ratios = sorted(rows, key=lambda r: r["phaseoracle_2q"] / r["o2_oracle_2q"])
    for r in worse + ratios[-2:] + [max(rows, key=lambda r: r["phaseoracle_2q"])]:
        ax.annotate(
            r["program"],
            (r["phaseoracle_2q"], r["o2_oracle_2q"]),
            textcoords="offset points",
            xytext=(6, -3),
            fontsize=9,
        )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    save(fig, "vs_phaseoracle.png")
    factors = [r["phaseoracle_2q"] / r["o2_oracle_2q"] for r in rows]
    names = [(r["program"], r["phaseoracle_2q"], r["o2_oracle_2q"]) for r in worse]
    print(f"  {len(rows)} puzzles; PhaseOracleGate lower on {len(worse)}: {names}")
    span = f"range {min(factors):.2f}x to {max(factors):.0f}x"
    print(f"  PhaseOracleGate / mine: median {statistics.median(factors):.1f}x, {span}")
    best = max(arithmetic, key=lambda r: r["phaseoracle_2q"] / r["o2_oracle_2q"])
    mine = sum(1 for r in arithmetic if r not in worse)
    gap = f"{best['program']} {best['o2_oracle_2q']:.0f} against {best['phaseoracle_2q']:.0f}"
    print(f"  arithmetic puzzles: mine lower on {mine} of {len(arithmetic)}; largest gap {gap}")


def _is_boolean(row):
    source = (ROOT / "benchmarks" / f"{row['program']}.qc").read_text(encoding="utf-8")
    return "+" not in "".join(line.split("//")[0] for line in source.splitlines())


def grover_success():
    data = json.loads((RESULTS / "grover_success.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, colour, marker in (("x_plus_y", BLUE, "o"), ("three_registers", VERMILLION, "s")):
        entry = data[name]
        m, n = entry["solutions"], entry["assignments"]
        theta = math.asin(math.sqrt(m / n))
        rs = [i / 20 for i in range(0, 20 * (len(entry["success"]) - 1) + 1)]
        ax.plot(
            rs, [math.sin((2 * r + 1) * theta) ** 2 for r in rs], "-", color=colour, linewidth=1.5
        )
        ax.plot(
            range(len(entry["success"])),
            entry["success"],
            marker,
            color=colour,
            label=f"{name}: M = {m} of {n}, best r = {entry['best_iterations']}",
        )
    ax.set_xlabel("Grover iterations r")
    ax.set_ylabel("probability of measuring a solution")
    ax.set_ylim(0, 1.5)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center")
    save(fig, "grover_success.png")
    for name, entry in data.items():
        s, r = entry["success"], entry["best_iterations"]
        print(f"  {name}: r = {r} gives {s[r]:.3f}, r = {r + 1} gives {s[r + 1]:.3f}")


def noise_vs_size(rows):
    rows = sorted((r for r in rows if r["noisy_shots"]), key=lambda r: r["o2_2q"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [r["o2_2q"] for r in rows]
    ys = [r["noisy_success"] for r in rows]
    errors = [
        [y - wilson(r["noisy_successes"], r["noisy_shots"])[0] for r, y in zip(rows, ys)],
        [wilson(r["noisy_successes"], r["noisy_shots"])[1] - y for r, y in zip(rows, ys)],
    ]
    ax.errorbar(
        xs,
        ys,
        yerr=errors,
        fmt="o",
        color=VERMILLION,
        capsize=2,
        label="noisy success on Torino's model (95% interval)",
    )
    ax.plot(
        xs,
        [r["guess"] for r in rows],
        "_",
        color=BLACK,
        markersize=11,
        markeredgewidth=2,
        label="random guess M/N",
    )
    ax.plot(
        xs,
        [r["ideal_success"] for r in rows],
        "x",
        color=BLUE,
        markersize=5,
        label="noise-free success",
    )
    ax.set_xscale("log")
    ax.set_xlabel("native two-qubit gates at -O2 (log)")
    ax.set_ylabel("probability of measuring a solution")
    ax.set_ylim(-0.02, 1.45)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center")
    save(fig, "noise_vs_size.png")
    above = [r for r in rows if wilson(r["noisy_successes"], r["noisy_shots"])[0] > r["guess"]]
    print(f"  {len(above)} of {len(rows)} puzzles beat guessing with noise")
    largest = max(above, key=lambda r: r["o2_2q"])
    smallest = min((r for r in rows if r not in above), key=lambda r: r["o2_2q"])
    print(
        f"  largest that does: {largest['program']} at {largest['o2_2q']:.0f} gates; smallest "
        f"that does not: {smallest['program']} at {smallest['o2_2q']:.0f}"
    )
    low = min(rows, key=lambda r: r["o2_2q"])
    print(f"  smallest circuit {low['program']}: {low['noisy_success']:.2f} vs {low['guess']:.2f}")


def unknown_m():
    data = json.loads((RESULTS / "unknown_m.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    ms = [r["solutions"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        ms,
        [r["guessing"] for r in rows],
        "--",
        color=BLACK,
        marker="x",
        label="random guessing (N/M tries)",
    )
    ax.plot(
        ms, [r["known"] for r in rows], "-", color=BLUE, marker="o", label="Grover with M known"
    )
    ax.errorbar(
        ms,
        [r["unknown_mean"] for r in rows],
        yerr=[r["unknown_stderr"] for r in rows],
        fmt="s",
        color=VERMILLION,
        capsize=2,
        label=f"search without M (mean of {data['runs']} runs)",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(f"number of solutions M out of N = {data['assignments']}")
    ax.set_ylabel("oracle calls until a solution (log)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    save(fig, "unknown_m.png")
    factors = [r["unknown_mean"] / r["known"] for r in rows]
    print(f"  unknown over known: {min(factors):.2f}x to {max(factors):.2f}x")


def main() -> int:
    FIGURES.mkdir(exist_ok=True)
    rows = read_rows()
    gates_by_level(rows)
    vs_phaseoracle(rows)
    grover_success()
    noise_vs_size(rows)
    unknown_m()
    return 0


if __name__ == "__main__":
    sys.exit(main())
