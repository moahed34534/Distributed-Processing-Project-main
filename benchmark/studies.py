"""studies.py - the three studies of section 6 of the project (Member 6).

    6.1  static vs dynamic scheduling   (equal chunk costs and unequal chunk costs)
    6.2  load balancing                 (even chunks / uneven chunks / uneven + load balancing)
    6.3  chunk size                     (100, 1,000, 10,000, 50,000 points or simulations per chunk)

Each study_* function only BUILDS a list of ExperimentConfig. run_study() runs it through
benchmark.run_grid (real engines, or FakeExecutor with fake=True) and turns the results into a
table, so the repetitions, the saving to a file and --resume work exactly as in the benchmark.

Command line (run from the project root, inside the .venv):
    python -m benchmark.studies --dry-run                              # only list the experiments
    python -m benchmark.studies --fake --repeats 1                     # test the code, no engines
    python -m benchmark.studies --study 6.1 --problem kmeans           # one study, one problem
    python -m benchmark.studies --tag run1 --resume                    # everything; can be restarted
    python -m benchmark.studies --study 6.3 --size 1000000 --problem montecarlo --workers 8

From other code (for example the GUI or a report script):
    from benchmark.studies import run_study, timeline_rows
    results, rows = run_study("6.2", problem="kmeans", repeats=3)

What is saved (folder --out-dir, default results/exports; the name carries --tag):
    study_6_2_kmeans_<tag>.jsonl            every run (task records are thinned to 3000 per run)
    study_6_2_kmeans_<tag>.summary.csv      the study table, one row per config
    study_6_2_kmeans_<tag>.workers.csv      6.2 only: busy seconds of every worker
    study_6_2_kmeans_<tag>.timeline.csv     6.2 only: every task (worker, start, end) for chart 4
With --fake the tag starts with "fake_" so test files are never confused with real results.

How to read the results (the points the report must explain):
  6.1  Dynamic scheduling should be clearly better with UNEQUAL chunks (a free worker takes the
       next chunk, so nobody waits) and about the same with equal chunks.
  6.2  Look at 'imbalance' (busiest worker / average worker, 1.0 = perfect), 'utilization' (share
       of the time the workers were busy) and 'idle_time'. Uneven chunks make the imbalance grow;
       load balancing cuts the big chunks and brings it back down. The worker timeline chart
       (timeline_rows / the .timeline.csv) shows the same thing as a picture.
  6.3  Small chunks: many tasks, so large task-creation and communication overhead. Large chunks:
       few tasks, so some workers sit idle at the end (low utilization) and each task holds more
       memory. The best total time is usually in the middle.
  Monte Carlo note: the random streams belong to the chunk ids, so runs that change the chunking
  (6.2 uneven/balanced and every size in 6.3) give statistics that are close but NOT identical.
  That is expected; compare them within the statistical error. Runs with the same chunking
  (6.1 static vs dynamic) give identical statistics.
  --resume note: runs loaded back from the .jsonl have thinned task records, so their
  utilization / idle numbers are approximate. For the final report run each study in one go.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from benchmark.benchmark import (DEFAULT_REPEATS, MODES, auto_chunk_size, describe,
                                 fake_executor_factory, format_table, group_key, logical_cores,
                                 run_grid, summarize, utilization, worker_busy_times, write_csv)
from controller.contracts import ExperimentConfig, RunResult

PARALLEL_MODES = ("multicore", "distributed")
CHUNK_SIZES = (100, 1_000, 10_000, 50_000)          # section 6.3 of the project
STUDY_IDS = ("6.1", "6.2", "6.3")
DEFAULT_OUT_DIR = Path("results") / "exports"
N_CHUNKS = 64                                       # chunks per run in 6.1 and 6.2 (same for all modes)

# Sizes chosen so every study finishes in minutes, not hours.
DEFAULT_SIZE = {"kmeans": 100_000, "montecarlo": 1_000_000}


def default_params(problem: str) -> dict[str, Any]:
    """Problem parameters used by the studies (override with params=...)."""
    if problem == "kmeans":
        return {"k": 5, "max_iter": 20, "tol": 1e-6, "dims": 2, "true_clusters": 5,
                "dataset_path": None}
    if problem == "montecarlo":
        return {"n_assets": 3, "var_level": 0.95, "worst_pct": 1.0, "tail_mode": "full",
                "seed_mode": "chunk", "dataset_path": None}
    raise ValueError(f"unknown problem {problem!r} (kmeans or montecarlo)")


def default_workers() -> int:
    """A parallel comparison needs at least 2 workers; 4 if the machine has them."""
    return max(2, min(4, logical_cores()))


# ======================================================================
# 1. The three studies: lists of configs
# ======================================================================
def _setup(problem, size, workers, chunk_size, params):
    if problem not in DEFAULT_SIZE:
        raise ValueError(f"unknown problem {problem!r} (kmeans or montecarlo)")
    size = size or DEFAULT_SIZE[problem]
    workers = workers or default_workers()
    chunk = chunk_size or auto_chunk_size(size, N_CHUNKS)      # about 64 chunks: enough for make_uneven
    return size, workers, chunk, (default_params(problem) if params is None else params)


def _config(problem, mode, workers, size, chunk, scheduling, uneven, balanced, seed,
            params) -> ExperimentConfig:
    return ExperimentConfig(problem=problem, mode=mode, n_workers=workers, chunk_size=chunk,
                            scheduling=scheduling, load_balancing=balanced,
                            uneven_chunks=uneven, repetitions=1, seed=seed,
                            dataset_size=size, params=dict(params))


def study_scheduling(problem: str = "kmeans", size: int | None = None,
                     workers: int | None = None, chunk_size: int | None = None,
                     modes: Sequence[str] = PARALLEL_MODES, seed: int = 42,
                     params: dict | None = None) -> list[ExperimentConfig]:
    """6.1: static vs dynamic, once with equal chunk costs and once with unequal
    costs (uneven_chunks=True). Load balancing stays off."""
    size, workers, chunk, params = _setup(problem, size, workers, chunk_size, params)
    return [_config(problem, mode, workers, size, chunk, scheduling, uneven, False, seed, params)
            for mode in modes
            for uneven in (False, True)
            for scheduling in ("static", "dynamic")]


LOAD_BALANCING_VARIANTS = (          # (label, uneven_chunks, load_balancing)
    ("even chunks", False, False),
    ("uneven chunks", True, False),
    ("uneven + load balancing", True, True),
)


def study_load_balancing(problem: str = "kmeans", size: int | None = None,
                         workers: int | None = None, chunk_size: int | None = None,
                         modes: Sequence[str] = PARALLEL_MODES, scheduling: str = "static",
                         seed: int = 42, params: dict | None = None) -> list[ExperimentConfig]:
    """6.2: uneven off; uneven on; uneven on + load balancing.

    Static scheduling by default: that is where uneven chunks hurt most (a worker stuck
    with the big chunks while the others sit idle), so the before/after difference is
    easiest to see on the timeline."""
    size, workers, chunk, params = _setup(problem, size, workers, chunk_size, params)
    return [_config(problem, mode, workers, size, chunk, scheduling, uneven, balanced, seed, params)
            for mode in modes
            for _, uneven, balanced in LOAD_BALANCING_VARIANTS]


def study_chunk_size(problem: str = "kmeans", size: int | None = None,
                     workers: int | None = None, chunk_sizes: Sequence[int] = CHUNK_SIZES,
                     modes: Sequence[str] = PARALLEL_MODES, scheduling: str = "dynamic",
                     seed: int = 42, params: dict | None = None) -> list[ExperimentConfig]:
    """6.3: the same work cut into chunks of 100, 1000, 10000 and 50000.
    Chunk sizes that are not smaller than the dataset are skipped (they would be one chunk)."""
    size, workers, _, params = _setup(problem, size, workers, None, params)
    sizes = [c for c in chunk_sizes if c < size] or [max(1, size // 4)]
    return [_config(problem, mode, workers, size, c, scheduling, False, False, seed, params)
            for mode in modes for c in sizes]


STUDIES = {"6.1": study_scheduling, "6.2": study_load_balancing, "6.3": study_chunk_size}
TITLES = {"6.1": "Study 6.1 - static vs dynamic scheduling",
          "6.2": "Study 6.2 - load balancing",
          "6.3": "Study 6.3 - chunk size"}
# the names used by the earlier draft, kept so old code keeps working
study_6_1_configs, study_6_2_configs, study_6_3_configs = (
    study_scheduling, study_load_balancing, study_chunk_size)


def variant_name(uneven: bool, balanced: bool) -> str:
    """Readable name of a 6.2 variant."""
    for label, u, b in LOAD_BALANCING_VARIANTS:
        if uneven == u and balanced == b:
            return label
    return "even chunks + load balancing"


def variant_label(cfg: ExperimentConfig) -> str:
    return variant_name(cfg.uneven_chunks, cfg.load_balancing)


# ======================================================================
# 2. Turning results into study tables
# ======================================================================
def timeline_rows(result: RunResult) -> list[dict[str, Any]]:
    """Task records of one run, ready for the worker timeline chart
    (times in seconds from the first task start)."""
    records = [r for r in result.task_records or [] if r.end or r.start]
    if not records:
        return []
    t0 = min(r.start for r in records)
    return [{"worker": str(r.worker_id), "chunk_id": r.chunk_id, "iteration": r.iteration,
             "start": r.start - t0, "end": r.end - t0, "status": r.status}
            for r in sorted(records, key=lambda r: (str(r.worker_id), r.start))]


def _first_runs(results: Sequence[RunResult]):
    """The first repetition (with task records) of every distinct config."""
    seen = set()
    for r in results:
        key = group_key(r.config)
        if key in seen or not r.task_records:
            continue
        seen.add(key)
        yield r


def worker_table(results: Sequence[RunResult]) -> list[dict[str, Any]]:
    """6.2 'measure the execution time of each worker': busy seconds per worker,
    for the first repetition of every config."""
    return [{"problem": r.config.problem, "mode": r.config.mode,
             "variant": variant_label(r.config), "scheduling": r.config.scheduling,
             "worker": worker, "busy_time": busy}
            for r in _first_runs(results)
            for worker, busy in sorted(worker_busy_times(r).items())]


def timeline_table(results: Sequence[RunResult]) -> list[dict[str, Any]]:
    """All tasks of the first repetition of every config, labelled, for the timeline chart."""
    return [{"problem": r.config.problem, "mode": r.config.mode,
             "variant": variant_label(r.config), "scheduling": r.config.scheduling, **row}
            for r in _first_runs(results) for row in timeline_rows(r)]


TABLE_COLUMNS = {
    "6.1": ["problem", "mode", "workers", "chunks", "scheduling", "n_tasks", "time_mean",
            "time_std", "utilization_mean", "imbalance_mean", "idle_time_mean",
            "overhead_mean", "errors"],
    "6.2": ["problem", "mode", "workers", "variant", "scheduling", "n_tasks", "time_mean",
            "time_std", "utilization_mean", "imbalance_mean", "idle_time_mean", "errors"],
    "6.3": ["problem", "mode", "workers", "chunk_size", "n_tasks", "time_mean",
            "total_time_mean", "overhead_mean", "overhead_per_task", "result_latency_mean",
            "utilization_mean", "peak_ram_mb_max", "sse", "var", "errors"],
}


def study_rows(study: str, results: Sequence[RunResult]) -> list[dict[str, Any]]:
    """benchmark.summarize() rows (repetitions averaged), plus the chunk kind, the variant name,
    the mean idle time and the overhead per task."""
    idle: dict[tuple, list[float]] = {}
    for r in results:
        if r.task_records:
            idle.setdefault(group_key(r.config), []).append(utilization(r)["idle_time"])
    rows = summarize(results)
    for row in rows:
        key = (row["problem"], row["mode"], row["size"], row["k"], row["workers"],
               row["chunk_size"], row["scheduling"], row["load_balancing"], row["uneven_chunks"])
        values = idle.get(key, [])
        row["idle_time_mean"] = sum(values) / len(values) if values else None
        row["chunks"] = "uneven" if row["uneven_chunks"] else "equal"              # for 6.1
        row["variant"] = variant_name(row["uneven_chunks"], row["load_balancing"])  # for 6.2
        tasks = row.get("n_tasks")
        row["overhead_per_task"] = (row["overhead_mean"] / tasks
                                    if row.get("overhead_mean") is not None and tasks else None)
    order = {"6.1": lambda r: (r["problem"], r["mode"], r["uneven_chunks"], r["scheduling"]),
             "6.2": lambda r: (r["problem"], r["mode"], r["uneven_chunks"], r["load_balancing"]),
             "6.3": lambda r: (r["problem"], r["mode"], r["chunk_size"])}[study]
    return sorted(rows, key=order)


def study_table(study: str, results: Sequence[RunResult]) -> str:
    return format_table(study_rows(study, results), TABLE_COLUMNS[study])


# ======================================================================
# 3. Running
# ======================================================================
def run_study(study: str, problem: str = "kmeans", repeats: int = DEFAULT_REPEATS,
              fake: bool = False, executor_factory=None, out_path: str | Path | None = None,
              resume: bool = False, verbose: bool = True,
              **options) -> tuple[list[RunResult], list[dict[str, Any]]]:
    """Build the configs of one study for one problem, run them with run_grid and return
    (results, table rows).

    options go to the study function (size, workers, chunk_size, chunk_sizes, modes,
    scheduling, seed, params). Windows: call under `if __name__ == "__main__":`."""
    if study not in STUDIES:
        raise ValueError(f"unknown study {study!r}; choose from {', '.join(STUDIES)}")
    configs = STUDIES[study](problem, **options)
    factory = executor_factory or (fake_executor_factory() if fake else None)
    results = run_grid(configs, repeats=repeats, executor_factory=factory,
                       out_path=out_path, resume=resume, verbose=verbose)
    return results, study_rows(study, results)


# ======================================================================
# 4. Command line
# ======================================================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the studies of section 6 (6.1, 6.2, 6.3).")
    parser.add_argument("--study", choices=STUDY_IDS + ("all",), default="all")
    parser.add_argument("--problem", choices=("kmeans", "montecarlo", "both"), default="both")
    parser.add_argument("--modes", default=",".join(PARALLEL_MODES),
                        help="comma separated, e.g. multicore (default: multicore,distributed)")
    parser.add_argument("--workers", type=int, default=None,
                        help="number of workers (default: 4, or the logical cores if fewer)")
    parser.add_argument("--size", type=int, default=None,
                        help="points / simulations (default: 100,000 K-Means; 1,000,000 Monte Carlo)")
    parser.add_argument("--chunk-size", type=int, default=None,
                        help="for 6.1 and 6.2 (default: about 64 chunks)")
    parser.add_argument("--chunk-sizes", default=",".join(map(str, CHUNK_SIZES)), help="for 6.3")
    parser.add_argument("--scheduling", choices=("static", "dynamic"), default=None,
                        help="for 6.2 (default static) and 6.3 (default dynamic)")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None,
                        help="name part of the result files; use the same tag with --resume")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--resume", action="store_true",
                        help="skip the runs already saved under the same --tag")
    parser.add_argument("--dry-run", action="store_true", help="only list the experiments")
    parser.add_argument("--fake", action="store_true",
                        help="use FakeExecutor (tests the code, the times mean nothing)")
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES or m == "sequential"]
    if bad or not modes:
        parser.error(f"--modes must be multicore and/or distributed, got: {args.modes!r}")
    try:
        chunk_sizes = [int(c) for c in args.chunk_sizes.split(",") if c.strip()]
    except ValueError:
        parser.error("--chunk-sizes must be whole numbers separated by commas")
    if (args.size is not None and args.size < 1) or (args.workers is not None and args.workers < 1) \
            or (args.chunk_size is not None and args.chunk_size < 1) \
            or not chunk_sizes or any(c < 1 for c in chunk_sizes) or args.repeats < 1:
        parser.error("size, workers, chunk sizes and repeats must be at least 1")
    if args.resume and not args.tag:
        parser.error("--resume needs --tag (the same tag as the run you want to continue)")

    studies = STUDY_IDS if args.study == "all" else (args.study,)
    problems = ("kmeans", "montecarlo") if args.problem == "both" else (args.problem,)
    tag = args.tag or time.strftime("%Y%m%d_%H%M%S")
    if args.fake:
        tag = "fake_" + tag

    failed = False
    for study in studies:
        for problem in problems:
            options: dict[str, Any] = dict(size=args.size, workers=args.workers,
                                           modes=tuple(modes), seed=args.seed)
            if study in ("6.1", "6.2"):
                options["chunk_size"] = args.chunk_size
            if study == "6.3":
                options["chunk_sizes"] = chunk_sizes
            if study in ("6.2", "6.3") and args.scheduling:
                options["scheduling"] = args.scheduling

            configs = STUDIES[study](problem, **options)
            print(f"\n=== {TITLES[study]} ({problem}, n={configs[0].dataset_size}, "
                  f"workers={configs[0].n_workers}): {len(configs)} configs x {args.repeats} "
                  f"repeats = {len(configs) * args.repeats} runs ===")
            if args.dry_run:
                for cfg in configs:
                    print("  ", describe(cfg))
                continue

            out = Path(args.out_dir) / f"study_{study.replace('.', '_')}_{problem}_{tag}.jsonl"
            results, rows = run_study(study, problem, repeats=args.repeats, fake=args.fake,
                                      out_path=out, resume=args.resume, **options)
            print()
            print(format_table(rows, TABLE_COLUMNS[study]))
            write_csv(rows, out.with_suffix(".summary.csv"))
            saved = [out, out.with_suffix(".summary.csv")]
            if study == "6.2":
                workers_rows = worker_table(results)
                print("\nBusy time per worker (first repetition):")
                print(format_table(workers_rows,
                                   ["problem", "mode", "variant", "worker", "busy_time"]))
                write_csv(workers_rows, out.with_suffix(".workers.csv"))
                write_csv(timeline_table(results), out.with_suffix(".timeline.csv"))
                saved += [out.with_suffix(".workers.csv"), out.with_suffix(".timeline.csv")]
            print("\nsaved: " + ", ".join(str(p) for p in saved))
            if problem == "montecarlo" and study != "6.1":
                print("note: with a different chunking the Monte Carlo statistics differ slightly "
                      "(seeds follow the chunk ids): compare them within the statistical error")
            failed = failed or any(row["errors"] for row in rows)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
