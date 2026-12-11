"""benchmark.py - run grids of experiments through the real controller (Member 7).

    run_grid(configs) -> list[RunResult]

Every config is run `repeats` times (default 3). Each repetition is its own
controller run with repetitions=1, so every RunResult holds the task records of
ONE run (clean worker timelines) and `RunResult.repetition` says which one.
summarize() averages the repetitions.

Command line (from the project root):
    python -m benchmark.benchmark --preset tiny                # a few seconds per mode
    python -m benchmark.benchmark --preset full --dry-run      # only list the grid
    python -m benchmark.benchmark --preset reduced --out results\exports\reduced.jsonl --resume    # long, unattended, restartable
    python -m benchmark.benchmark --preset tiny --fake         # FakeExecutor, no engines

Results are appended to a JSON-lines file after EVERY run (so a crash or a
reboot loses at most one run; --resume skips the runs already saved), and a
summary CSV is written at the end.

FAIR TIMING (read before comparing modes)
  * The controller creates a NEW executor for every repetition and closes it
    afterwards (ExperimentController._run_one). So the Dask LocalCluster and the
    multiprocessing Pool are NOT reused across repetitions: each run pays its
    own startup.
  * That startup is measured separately: executor.start() runs before
    problem.run(), and its duration is RunResult.startup_time.
  * The time we compare ("time" in the summary) is the algorithm time measured
    inside problem.run (quality["elapsed"], the same value results/performance.py
    uses). It excludes data generation and pool/cluster startup.
  * RunResult.total_time is everything (data generation + startup + algorithm).
  * K-Means: in multi-core and Dask modes every worker builds the dataset on its
    first task (algorithms/kmeans.py, assign_partial). That cost lands in the
    first iteration and therefore inside the algorithm time of the parallel
    modes only. Keep it in mind for small datasets.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from controller.contracts import (ExperimentConfig, RunResult, result_from_dict,
                                  result_to_dict, to_jsonable)
from controller.experiment_controller import ExperimentController
from results.performance import run_time

DEFAULT_REPEATS = 3
MODES = ("sequential", "multicore", "distributed")
DEFAULT_OUT_DIR = Path("results") / "exports"     # .gitignore intends results/exports/* to be ignored


# ======================================================================
# Running
# ======================================================================
def quiet_monitor(cfg=None, event_queue=None, stop_event=None):
    """Monitor for unattended runs: collects CPU/RAM/events but does not fill a queue
    nobody reads (the GUI uses the normal queue-based monitor)."""
    from monitoring.monitor import Monitor
    return Monitor(use_queue=False)


def fake_executor_factory(delay: float = 0.0) -> Callable[..., Any]:
    """Executor factory that uses controller/fake.py, to test the grid without engines."""
    from controller.fake import FakeExecutor

    def factory(cfg=None, monitor=None, stop_event=None):
        return FakeExecutor(cfg=cfg, monitor=monitor, stop_event=stop_event, delay=delay)
    return factory


def config_signature(cfg: ExperimentConfig) -> str:
    """A stable text key for one config (used by --resume)."""
    data = to_jsonable(asdict(replace(cfg, repetitions=1)))
    return json.dumps(data, sort_keys=True)


def run_error(result: RunResult) -> str | None:
    """The error message of a failed run, or None if it finished normally."""
    for event in result.events or []:
        if isinstance(event, dict) and event.get("kind") == "experiment_error":
            return str(event.get("error") or "unknown error")
    reps = (result.answer or {}).get("repetitions") or []
    if not reps or any(rep is None for rep in reps):
        return "the problem returned no answer"
    return None


def run_grid(configs: Iterable[ExperimentConfig], repeats: int = DEFAULT_REPEATS,
             executor_factory: Callable[..., Any] | None = None,
             monitor_factory: Callable[..., Any] | None = quiet_monitor,
             out_path: str | Path | None = None, resume: bool = False,
             verbose: bool = True,
             on_result: Callable[[RunResult], None] | None = None) -> list[RunResult]:
    """Run every config `repeats` times through the real ExperimentController.

    executor_factory: None = the real engines from controller/registry.py;
                      fake_executor_factory() = FakeExecutor (no engines needed).
    out_path:         if given, every result is appended to this JSON-lines file
                      as soon as it finishes.
    resume:           skip (config, repetition) pairs already saved in out_path.
    A run that fails is kept (its error is in result.events) and the grid goes on.

    Windows: call this under `if __name__ == "__main__":` (the engines start processes).
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    configs = list(configs)
    done: set[tuple[str, int]] = set()
    results: list[RunResult] = []
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if resume and out_path.exists():
            for old in load_results(out_path):
                done.add((config_signature(old.config), old.repetition))
                results.append(old)
            if verbose and done:
                print(f"resume: {len(done)} run(s) already in {out_path}, skipping them")

    total = len(configs) * repeats
    count = 0
    for cfg in configs:
        one_run_cfg = replace(cfg, repetitions=1)
        signature = config_signature(cfg)
        for repetition in range(repeats):
            count += 1
            if (signature, repetition) in done:
                continue
            controller = ExperimentController(executor_factory=executor_factory,
                                              monitor_factory=monitor_factory)
            result = controller.run(one_run_cfg)
            result.repetition = repetition
            result.config = cfg                    # keep the caller's config (with its repetitions)
            results.append(result)
            if out_path is not None:
                append_result(result, out_path)
            if on_result is not None:
                on_result(result)
            if verbose:
                error = run_error(result)
                status = f"ERROR {error}" if error else f"{run_time(result):.4f}s"
                print(f"[{count}/{total}] {describe(cfg)} rep {repetition + 1}: {status}", flush=True)
    return results


def describe(cfg: ExperimentConfig) -> str:
    """One short line for progress output."""
    k = cfg.params.get("k")
    text = (f"{cfg.problem} {cfg.mode} n={cfg.dataset_size} w={cfg.n_workers} "
            f"chunk={cfg.chunk_size} {cfg.scheduling}")
    if k is not None:
        text += f" k={k}"
    if cfg.uneven_chunks:
        text += " uneven"
    if cfg.load_balancing:
        text += " balanced"
    return text


# ======================================================================
# Saving and loading
# ======================================================================
def append_result(result: RunResult, path: str | Path, max_records: int = 3000) -> None:
    """Append one result as one JSON line (task records thinned to max_records)."""
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result_to_dict(result, max_records=max_records)) + "\n")


def load_results(path: str | Path) -> list[RunResult]:
    """Read a JSON-lines file written by run_grid. Broken lines are skipped."""
    results = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                results.append(result_from_dict(json.loads(line)))
            except (ValueError, KeyError, TypeError):
                continue                         # e.g. a line cut by a crash
    return results


def write_csv(rows: Sequence[dict], path: str | Path) -> None:
    """Rows of dicts -> CSV (columns = union of keys, in first-seen order)."""
    columns: list[str] = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# ======================================================================
# Overhead, utilization and memory helpers
# ======================================================================
def workers_used(result: RunResult) -> int:
    """Sequential always counts as one worker."""
    return 1 if result.config.mode == "sequential" else max(1, int(result.config.n_workers))


def _ok_records(result: RunResult):
    return [r for r in result.task_records or [] if getattr(r, "status", "ok") == "ok"]


def compute_time(result: RunResult) -> float:
    """Sum of the time spent inside the chunk function, over all tasks."""
    return float(sum(max(0.0, r.end - r.start) for r in _ok_records(result)))


def overhead(result: RunResult) -> dict[str, float]:
    """Estimate of the parallel overhead of one run.

    overhead = algorithm time - (sum of task compute times / number of workers)

    i.e. the wall time that is NOT explained by perfectly shared computing:
    task creation, sending chunks and results, waiting, combining, idle
    workers. overhead_ratio compares it with the ideal compute time.
    Also returned: the mean time a result waited between the end of its task
    and its arrival in the main process (result_latency, communication), and
    the mean wait between submission and start (queue_wait, which also
    includes time spent behind other tasks).
    """
    records = _ok_records(result)
    wall = run_time(result)
    compute = compute_time(result)
    ideal = compute / workers_used(result)
    latency = [r.received - r.end for r in records if r.received and r.end]
    waiting = [r.start - r.submitted for r in records if r.start and r.submitted]
    over = wall - ideal
    return {
        "wall_time": wall,
        "compute_sum": compute,
        "ideal_parallel_time": ideal,
        "overhead": over,
        "overhead_ratio": over / ideal if ideal > 0 else float("nan"),
        "startup_time": float(result.startup_time or 0.0),
        "result_latency_mean": statistics.fmean(latency) if latency else 0.0,
        "queue_wait_mean": statistics.fmean(waiting) if waiting else 0.0,
        "n_tasks": len(records),
    }


def worker_busy_times(result: RunResult) -> dict[str, float]:
    """{worker_id: seconds spent computing} from the task records."""
    busy: dict[str, float] = {}
    for r in _ok_records(result):
        busy[str(r.worker_id)] = busy.get(str(r.worker_id), 0.0) + max(0.0, r.end - r.start)
    return busy


def utilization(result: RunResult) -> dict[str, float]:
    """How busy the workers were while tasks were running.

    span        = for every map() call (K-Means iteration), first task start to
                  last task end, added up (the time spent combining between
                  iterations is not counted)
    utilization = total busy time / (workers x span)
    imbalance   = busiest worker / average worker (1.0 = perfectly balanced)
    idle_time   = time the workers spent waiting while another one still worked
    """
    records = _ok_records(result)
    n = workers_used(result)
    if not records:
        return {"utilization": 0.0, "imbalance": float("nan"), "idle_time": 0.0, "span": 0.0}
    by_iteration: dict[int, list] = {}
    for r in records:
        by_iteration.setdefault(r.iteration, []).append(r)
    span = sum(max(r.end for r in group) - min(r.start for r in group)
               for group in by_iteration.values())
    busy = list(worker_busy_times(result).values())
    busy += [0.0] * max(0, n - len(busy))           # workers that never got a task
    total_busy = sum(busy)
    mean_busy = total_busy / len(busy)
    return {
        "utilization": total_busy / (n * span) if span > 0 else 1.0,
        "imbalance": max(busy) / mean_busy if mean_busy > 0 else float("nan"),
        "idle_time": max(0.0, n * span - total_busy),
        "span": span,
    }


def peak_ram_by_mode(results: Iterable[RunResult]) -> dict[str, dict[str, float]]:
    """{mode: {"max": MB, "mean": MB}} over the successful runs."""
    groups: dict[str, list[float]] = {}
    for r in results:
        if run_error(r) is None:
            groups.setdefault(r.config.mode, []).append(float(r.peak_ram_mb or 0.0))
    return {mode: {"max": max(v), "mean": statistics.fmean(v)} for mode, v in groups.items()}


def problem_output(result: RunResult) -> dict[str, Any]:
    """The main numbers of the answer, to check that every mode agrees."""
    reps = (result.answer or {}).get("repetitions") or []
    rep = reps[0] if reps and isinstance(reps[0], dict) else {}
    answer, quality = rep.get("answer") or {}, rep.get("quality") or {}
    if result.config.problem == "kmeans":
        return {"sse": quality.get("sse"), "iterations": quality.get("iterations")}
    return {"mean_return": answer.get("mean_return"), "prob_loss": answer.get("prob_loss"),
            "var": answer.get("var"), "worst_case_loss": answer.get("worst_case_loss"),
            "bytes_sent": quality.get("bytes_sent")}


# ======================================================================
# Summary table (averages over the repetitions)
# ======================================================================
def group_key(cfg: ExperimentConfig) -> tuple:
    workers = 1 if cfg.mode == "sequential" else cfg.n_workers
    return (cfg.problem, cfg.mode, cfg.dataset_size, cfg.params.get("k"), workers,
            cfg.chunk_size, cfg.scheduling, cfg.load_balancing, cfg.uneven_chunks)


def _mean(values):
    values = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
    return statistics.fmean(values) if values else None


def summarize(results: Iterable[RunResult]) -> list[dict[str, Any]]:
    """One row per distinct config: mean/std of the algorithm time, overhead,
    utilization, memory, plus speedup and efficiency against the sequential run
    with the same problem, size, K and chunk size."""
    groups: dict[tuple, list[RunResult]] = {}
    for r in results:
        groups.setdefault(group_key(r.config), []).append(r)

    rows = []
    for key, runs in groups.items():
        problem, mode, size, k, workers, chunk, scheduling, balanced, uneven = key
        good = [r for r in runs if run_error(r) is None]
        times = [run_time(r) for r in good]
        over = [overhead(r) for r in good]
        util = [utilization(r) for r in good]
        outputs = [problem_output(r) for r in good]
        row = {
            "problem": problem, "mode": mode, "size": size, "k": k, "workers": workers,
            "chunk_size": chunk, "scheduling": scheduling, "load_balancing": balanced,
            "uneven_chunks": uneven, "runs": len(runs), "errors": len(runs) - len(good),
            "time_mean": _mean(times),
            "time_std": statistics.stdev(times) if len(times) > 1 else 0.0 if times else None,
            "time_min": min(times) if times else None,
            "total_time_mean": _mean([r.total_time for r in good]),
            "startup_mean": _mean([o["startup_time"] for o in over]),
            "compute_sum_mean": _mean([o["compute_sum"] for o in over]),
            "overhead_mean": _mean([o["overhead"] for o in over]),
            "overhead_ratio_mean": _mean([o["overhead_ratio"] for o in over]),
            "result_latency_mean": _mean([o["result_latency_mean"] for o in over]),
            "n_tasks": _mean([o["n_tasks"] for o in over]),
            "utilization_mean": _mean([u["utilization"] for u in util]),
            "imbalance_mean": _mean([u["imbalance"] for u in util]),
            "peak_ram_mb_max": max((r.peak_ram_mb for r in good), default=None),
            "cpu_avg_mean": _mean([r.cpu_avg for r in good]),
        }
        for name in (outputs[0] if outputs else {}):
            row[name] = _mean([o.get(name) for o in outputs])
        if len(runs) != len(good):
            row["first_error"] = next(run_error(r) for r in runs if run_error(r))
        rows.append(row)

    # speedup = T1 / Tn and efficiency = speedup / n, T1 = sequential with same problem/size/K/chunk
    sequential = {}
    for row in rows:
        if row["mode"] == "sequential" and row["time_mean"]:
            sequential.setdefault((row["problem"], row["size"], row["k"], row["chunk_size"]), row["time_mean"])
            sequential.setdefault((row["problem"], row["size"], row["k"], None), row["time_mean"])
    for row in rows:
        t1 = sequential.get((row["problem"], row["size"], row["k"], row["chunk_size"]),
                            sequential.get((row["problem"], row["size"], row["k"], None)))
        if t1 and row["time_mean"]:
            row["speedup"] = t1 / row["time_mean"]
            row["efficiency"] = row["speedup"] / row["workers"]
        else:
            row["speedup"] = row["efficiency"] = None
    rows.sort(key=lambda r: (r["problem"], r["size"], str(r["k"]), MODES.index(r["mode"])
                             if r["mode"] in MODES else 9, r["workers"], r["chunk_size"]))
    return rows


def format_table(rows: Sequence[dict], columns: Sequence[str] | None = None) -> str:
    """Plain text table for the console."""
    if not rows:
        return "(no results)"
    columns = list(columns or ["problem", "mode", "size", "k", "workers", "chunk_size",
                               "time_mean", "time_std", "speedup", "efficiency",
                               "overhead_mean", "peak_ram_mb_max", "errors"])

    def cell(value):
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.4g}"
        return str(value)

    table = [[cell(row.get(c)) for c in columns] for row in rows]
    widths = [max(len(c), *(len(line[i]) for line in table)) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.ljust(w) for v, w in zip(line, widths)) for line in table]
    return "\n".join(lines)


# ======================================================================
# Grids and presets
# ======================================================================
def logical_cores() -> int:
    return os.cpu_count() or 1


def worker_counts(max_workers: int | None = None, reduced: bool = False) -> list[int]:
    """full: 1, 2, 4, 8, ... up to the logical cores (and the core count itself);
    reduced: {1, 2, 4, max}."""
    top = max(1, int(max_workers or logical_cores()))
    if reduced:
        return sorted({w for w in (1, 2, 4, top) if w <= top})
    counts, w = [], 1
    while w <= top:
        counts.append(w)
        w *= 2
    return sorted(set(counts + [top]))


def auto_chunk_size(size: int, n_chunks: int = 32) -> int:
    """About n_chunks chunks, the SAME for every mode and worker count, so the
    Monte Carlo statistics stay identical across modes (seeds follow chunks)."""
    return max(1, math.ceil(size / n_chunks))


def kmeans_configs(sizes=(10_000, 100_000, 1_000_000), ks=(3, 5, 8), modes=MODES,
                   workers=None, chunk_size: int | None = None, seed: int = 42,
                   scheduling: str = "dynamic", max_iter: int = 100, tol: float = 1e-6,
                   dims: int = 2, true_clusters: int = 5) -> list[ExperimentConfig]:
    """K-Means grid. Sequential gets one config per (size, K); the other modes one per worker count."""
    workers = list(workers or worker_counts())
    configs = []
    for size in sizes:
        chunk = chunk_size or auto_chunk_size(size)
        for k in ks:
            params = {"k": k, "max_iter": max_iter, "tol": tol, "dims": dims,
                      "true_clusters": true_clusters, "dataset_path": None}
            for mode in modes:
                for w in ([1] if mode == "sequential" else workers):
                    configs.append(ExperimentConfig(
                        problem="kmeans", mode=mode, n_workers=w, chunk_size=chunk,
                        scheduling=scheduling, repetitions=1, seed=seed,
                        dataset_size=size, params=dict(params)))
    return configs


def montecarlo_configs(sizes=(100_000, 1_000_000, 10_000_000), modes=MODES, workers=None,
                       chunk_size: int | None = None, seed: int = 42,
                       scheduling: str = "dynamic", params: dict | None = None,
                       workers_by_size: dict[int, Sequence[int]] | None = None
                       ) -> list[ExperimentConfig]:
    """Monte Carlo grid. workers_by_size limits the worker counts for some sizes
    (the reduced preset runs 10M simulations only with 1, 4 and max workers)."""
    workers = list(workers or worker_counts())
    params = dict(params or {})
    configs = []
    for size in sizes:
        chunk = chunk_size or auto_chunk_size(size)
        size_workers = list((workers_by_size or {}).get(size, workers))
        for mode in modes:
            for w in ([1] if mode == "sequential" else size_workers):
                configs.append(ExperimentConfig(
                    problem="montecarlo", mode=mode, n_workers=w, chunk_size=chunk,
                    scheduling=scheduling, repetitions=1, seed=seed,
                    dataset_size=size, params=dict(params)))
    return configs


def preset_configs(preset: str, problem: str = "both", max_workers: int | None = None,
                   modes: Sequence[str] = MODES, chunk_size: int | None = None,
                   seed: int = 42) -> list[ExperimentConfig]:
    """tiny    : seconds; to check that everything works.
    full    : K-Means 10k/100k/1M x K {3,5,8}; Monte Carlo 100k/1M/10M;
              workers 1, 2, 4, 8, ... up to the logical cores.
    reduced : workers {1, 2, 4, max}, K {3, 5, 8}; 10M simulations only with 1, 4 and max workers."""
    top = max(1, int(max_workers or logical_cores()))
    common = dict(modes=modes, chunk_size=chunk_size, seed=seed)
    if preset == "tiny":
        km = kmeans_configs(sizes=(2_000,), ks=(3,), workers=[1, 2], max_iter=10, **common)
        mc = montecarlo_configs(sizes=(20_000,), workers=[1, 2], **common)
    elif preset == "full":
        km = kmeans_configs(workers=worker_counts(top), **common)
        mc = montecarlo_configs(workers=worker_counts(top), **common)
    elif preset == "reduced":
        reduced = worker_counts(top, reduced=True)
        km = kmeans_configs(workers=reduced, **common)
        mc = montecarlo_configs(workers=reduced, **common,
                                workers_by_size={10_000_000: sorted({1, min(4, top), top})})
    else:
        raise ValueError(f"unknown preset {preset!r} (tiny, full or reduced)")
    if problem == "kmeans":
        return km
    if problem == "montecarlo":
        return mc
    return km + mc


# ======================================================================
# Command line
# ======================================================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the benchmark grid through the controller.")
    parser.add_argument("--preset", choices=("tiny", "full", "reduced"), default="tiny")
    parser.add_argument("--problem", choices=("kmeans", "montecarlo", "both"), default="both")
    parser.add_argument("--modes", default=",".join(MODES),
                        help="comma separated, e.g. sequential,multicore")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS,
                        help=f"runs per config (default {DEFAULT_REPEATS})")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="highest worker count (default: logical cores)")
    parser.add_argument("--chunk-size", type=int, default=None,
                        help="fixed chunk size (default: about 32 chunks per dataset)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None,
                        help="JSON-lines result file (default results/exports/benchmark_<preset>_<time>.jsonl)")
    parser.add_argument("--resume", action="store_true", help="skip runs already saved in --out")
    parser.add_argument("--dry-run", action="store_true", help="only list the grid")
    parser.add_argument("--fake", action="store_true", help="use FakeExecutor instead of the engines")
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        parser.error(f"unknown mode(s): {', '.join(unknown)}")
    configs = preset_configs(args.preset, args.problem, args.max_workers, modes,
                             args.chunk_size, args.seed)
    print(f"{len(configs)} configs x {args.repeats} repeats = {len(configs) * args.repeats} runs")
    if args.dry_run:
        for cfg in configs:
            print("  " + describe(cfg))
        return 0

    out = Path(args.out) if args.out else (
        DEFAULT_OUT_DIR / f"benchmark_{args.preset}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    try:
        from benchmark.machine_info import get_machine_info
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".machine.json").write_text(json.dumps(get_machine_info(), indent=2))
    except Exception as exc:                       # never block a run because of this
        print(f"(machine info not saved: {exc})")

    results = run_grid(configs, repeats=args.repeats, out_path=out, resume=args.resume,
                       executor_factory=fake_executor_factory() if args.fake else None)
    rows = summarize(results)
    summary_path = out.with_suffix(".summary.csv")
    write_csv(rows, summary_path)
    print()
    print(format_table(rows))
    print()
    print("peak RAM per mode (MB):", {m: round(v["max"], 1) for m, v in peak_ram_by_mode(results).items()})
    print(f"results: {out}\nsummary: {summary_path}")
    return 1 if any(row["errors"] for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
