"""Monte Carlo accuracy study and the seed-bug demo (report material, member 3).

Run from the project root:

    python -m benchmark.monte_carlo_accuracy                 # accuracy study 1e3 .. 1e7
    python -m benchmark.monte_carlo_accuracy --seed-bug      # what goes wrong with one shared seed
    python -m benchmark.monte_carlo_accuracy --quick         # tiny sizes, a few seconds

The study runs the real chunk function and combiner in this process (the
executors do not change the numbers, see tests/test_monte_carlo.py) and compares
every statistic with the exact formula for normal returns.
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np

from algorithms.monte_carlo import (_COMPARED, analytic_reference, build_settings,
                                    combine_partials, simulate_local, split_into_chunks)
from data.monte_carlo_generator import generate_portfolio

DEFAULT_SIZES = (1_000, 10_000, 100_000, 1_000_000, 10_000_000)
DEFAULT_SEEDS = tuple(range(1, 11))


def _estimate(model, n, seed, chunk_size, var_level, worst_pct, seed_mode="chunk"):
    """Statistics of one simulation of n scenarios (tail mode: exact, little memory)."""
    s = build_settings(model, n, seed, var_level, worst_pct, seed_mode=seed_mode, tail_mode="tail")
    chunks = [(i, a, b) for i, (a, b) in enumerate(split_into_chunks(n, chunk_size))]
    return combine_partials(simulate_local(s, chunks), s)


def run_accuracy_study(sizes=DEFAULT_SIZES, seeds=DEFAULT_SEEDS, n_assets=3, chunk_size=1_000_000,
                       var_level=0.95, worst_pct=1.0, model_seed=0):
    """One row per (N, seed): the estimate and its absolute error for every statistic."""
    model = generate_portfolio(n_assets, model_seed)
    ref = analytic_reference(model, var_level, worst_pct)
    rows = []
    for n in sizes:
        for seed in seeds:
            est = _estimate(model, n, seed, min(chunk_size, n), var_level, worst_pct)
            row = {"n": n, "seed": seed}
            for key in _COMPARED:
                row[key] = est[key]
                row["err_" + key] = abs(est[key] - ref[key])
            rows.append(row)
    return rows, ref


def summarize(rows):
    """Root-mean-square error over the seeds for each N, and the log-log slope per statistic."""
    sizes = sorted({r["n"] for r in rows})
    rms = {k: [] for k in _COMPARED}
    for n in sizes:
        group = [r for r in rows if r["n"] == n]
        for k in _COMPARED:
            rms[k].append(math.sqrt(sum(r["err_" + k] ** 2 for r in group) / len(group)))
    slopes = {}
    if len(sizes) >= 2:
        x = np.log(np.array(sizes, dtype=float))
        for k in _COMPARED:
            slopes[k] = float(np.polyfit(x, np.log(np.array(rms[k])), 1)[0])
    return sizes, rms, slopes


def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_study(sizes, rms, slopes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = {"mean_return": "average return", "std_return": "std of return",
              "prob_loss": "probability of loss", "var": "VaR 95%",
              "worst_case_return": "worst-1% average"}
    for k in _COMPARED:
        ax.loglog(sizes, rms[k], "o-", label=f"{labels[k]} (slope {slopes.get(k, float('nan')):.2f})")
    n = np.array(sizes, dtype=float)
    ax.loglog(n, rms["mean_return"][0] * math.sqrt(n[0]) / np.sqrt(n), "k--", label="1/sqrt(N)")
    ax.set_xlabel("number of simulations N")
    ax.set_ylabel("RMS absolute error vs exact value")
    ax.set_title("Monte Carlo error shrinks like 1/sqrt(N)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# The seed-bug demo: every worker uses the same seed
# ----------------------------------------------------------------------
def seed_bug_demo(n_total=400_000, chunk_size=10_000, seeds=range(1, 9), n_assets=3,
                  var_level=0.95, worst_pct=1.0, model_seed=0):
    """Compare seeds that follow chunks (correct) with one shared seed (the bug).

    With the bug, all n_total / chunk_size chunks contain the SAME scenarios, so
    the result is only as accurate as chunk_size scenarios, however many you ask
    for, and it looks perfectly normal.
    """
    model = generate_portfolio(n_assets, model_seed)
    ref = analytic_reference(model, var_level, worst_pct)
    out = {"n_total": n_total, "chunk_size": chunk_size, "n_chunks": math.ceil(n_total / chunk_size),
           "effective_scenarios_with_bug": chunk_size}
    for mode, label in (("chunk", "correct"), ("same", "bug")):
        errs = {k: [] for k in _COMPARED}
        for seed in seeds:
            est = _estimate(model, n_total, seed, chunk_size, var_level, worst_pct, seed_mode=mode)
            for k in _COMPARED:
                errs[k].append(est[k] - ref[k])
        out[label] = {k: math.sqrt(sum(e * e for e in v) / len(v)) for k, v in errs.items()}
    out["error_ratio_bug_over_correct"] = {k: out["bug"][k] / out["correct"][k] for k in _COMPARED}
    return out


def _print_study(sizes, rms, slopes):
    print(f"{'N':>12} " + " ".join(f"{k:>18}" for k in _COMPARED))
    for i, n in enumerate(sizes):
        print(f"{n:>12,} " + " ".join(f"{rms[k][i]:>18.3e}" for k in _COMPARED))
    print(f"{'slope':>12} " + " ".join(f"{slopes.get(k, float('nan')):>18.3f}" for k in _COMPARED))
    print("(a slope near -0.5 means the error shrinks like 1/sqrt(N))")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seed-bug", action="store_true", help="run the shared-seed demo instead")
    ap.add_argument("--quick", action="store_true", help="small sizes (for a fast check)")
    ap.add_argument("--seeds", type=int, default=len(DEFAULT_SEEDS), help="number of seeds per size")
    ap.add_argument("--out", default=os.path.join("docs", "report", "mc_accuracy"),
                    help="folder for the CSV and PNG")
    args = ap.parse_args(argv)

    if args.seed_bug:
        r = seed_bug_demo()
        print(f"{r['n_total']:,} scenarios in {r['n_chunks']} chunks of {r['chunk_size']:,}")
        print(f"With one shared seed only {r['effective_scenarios_with_bug']:,} scenarios are really different.")
        print(f"{'statistic':>20} {'RMS error correct':>20} {'RMS error bug':>16} {'bug / correct':>14}")
        for k in _COMPARED:
            print(f"{k:>20} {r['correct'][k]:>20.3e} {r['bug'][k]:>16.3e} "
                  f"{r['error_ratio_bug_over_correct'][k]:>14.1f}")
        return 0

    sizes = (1_000, 10_000, 100_000) if args.quick else DEFAULT_SIZES
    seeds = tuple(range(1, args.seeds + 1))
    rows, ref = run_accuracy_study(sizes, seeds)
    sizes, rms, slopes = summarize(rows)
    os.makedirs(args.out, exist_ok=True)
    save_csv(rows, os.path.join(args.out, "accuracy_runs.csv"))
    plot_study(sizes, rms, slopes, os.path.join(args.out, "accuracy.png"))
    print("exact values:", {k: round(v, 6) for k, v in ref.items()})
    _print_study(sizes, rms, slopes)
    print(f"saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
