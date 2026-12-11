"""Distributed Processing: sequential, multi-core and Dask.

    python main.py                                  open the window
    python main.py run --problem kmeans --mode sequential,multicore,distributed
    python main.py report --preset tiny             CSVs, charts and PDF report
    python main.py smoke                            six-combination smoke test
"""
import argparse
import json
import math
import multiprocessing
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

MODES = ("sequential", "multicore", "distributed")
PROBLEMS = ("kmeans", "montecarlo")
DEFAULT_SIZE = {"kmeans": 20_000, "montecarlo": 200_000}


def gui(args):
    from gui.main_window import main
    return main(["--fake", "--fake-delay", str(args.fake_delay)] if args.fake else [])


def run(args):
    from controller.contracts import ExperimentConfig, result_to_dict
    from controller.experiment_controller import ExperimentController
    from monitoring.monitor import Monitor
    from results.performance import run_time

    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad or not modes:
        print(f"Unknown mode: {', '.join(bad) or '(none)'}. Choose from {', '.join(MODES)}.")
        return 2

    size = args.size or DEFAULT_SIZE[args.problem]
    chunk = args.chunk_size or max(1, math.ceil(size / 32))
    if args.problem == "kmeans":
        params = {"k": args.k, "max_iter": args.max_iter, "tol": args.tol, "dims": args.dims,
                  "true_clusters": args.clusters, "dataset_path": None}
    else:
        params = {"n_assets": args.assets, "weights": "", "var_level": args.var_level,
                  "worst_pct": args.worst_pct, "tail_mode": "full", "seed_mode": "chunk",
                  "block_size": 10_000, "dataset_path": None}

    factory = None
    if args.fake:
        from controller.fake import FakeExecutor
        factory = lambda cfg=None, monitor=None, stop_event=None: FakeExecutor(
            cfg=cfg, monitor=monitor, stop_event=stop_event, delay=0.0)

    rows, failed = [], 0
    for mode in modes:
        cfg = ExperimentConfig(
            problem=args.problem, mode=mode, n_workers=1 if mode == "sequential" else args.workers,
            chunk_size=chunk, scheduling=args.scheduling, load_balancing=args.balanced,
            uneven_chunks=args.uneven, repetitions=args.repetitions, seed=args.seed,
            dataset_size=size, params=dict(params))
        print(f"\n[{mode}] running ...", flush=True)
        controller = ExperimentController(executor_factory=factory,
                                           monitor_factory=lambda *a, **k: Monitor(use_queue=False))
        result = controller.run(cfg)

        error = next((e.get("error") for e in result.events
                      if isinstance(e, dict) and e.get("kind") == "experiment_error"), None)
        reps = (result.answer or {}).get("repetitions") or []
        if error or not reps or reps[-1] is None:
            failed += 1
            print(f"  FAILED: {error or 'the problem returned no answer'}")
            if "No module named" in str(error):
                print("  Install the dependencies: python -m pip install -r requirements.txt")
            continue

        seconds = run_time(result)
        bad_tasks = sum(1 for t in result.task_records if t.status != "ok")
        print(f"  algorithm time {seconds:.4f} s   (total {result.total_time:.4f} s, "
              f"startup {result.startup_time:.4f} s)")
        print(f"  chunks {len(result.chunk_plan)}, tasks {len(result.task_records) - bad_tasks} ok / "
              f"{bad_tasks} failed, peak RAM {result.peak_ram_mb:.1f} MB")
        answer, quality = reps[-1].get("answer") or {}, reps[-1].get("quality") or {}
        shown = quality if args.problem == "kmeans" else answer
        for key in ("sse", "iterations", "converged", "mean_return", "prob_loss", "var",
                    "worst_case_loss"):
            if key in shown:
                print(f"  {key:<16}{shown[key]}")
        if args.fake:
            print("  note: FakeExecutor, the timings are not measurements")
        if args.save:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            with open(args.save, "a", encoding="utf-8") as f:
                f.write(json.dumps(result_to_dict(result)) + "\n")
        rows.append((mode, cfg.n_workers, seconds))

    base = next((s for m, _, s in rows if m == "sequential"), None)
    if len(rows) > 1:
        print(f"\n{'mode':<12}{'workers':>8}{'time (s)':>12}{'speedup':>10}")
        for mode, workers, seconds in rows:
            print(f"{mode:<12}{workers:>8}{seconds:>12.4f}{(base / seconds if base else 0):>10.2f}")
    print(f"\n{failed} mode(s) failed." if failed else "\nDone.")
    return 1 if failed else 0


def report(args):
    from benchmark import benchmark as bench
    from results import export_csv
    from results.charts import all_charts
    from results.pdf_report import write_pdf_report

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if any(m not in MODES for m in modes):
        print(f"Unknown mode in --modes. Choose from {', '.join(MODES)}.")
        return 2
    top = args.max_workers or bench.logical_cores()
    configs = bench.preset_configs(args.preset, args.problem, top, modes, args.chunk_size, args.seed)
    out = Path(args.out_dir) if args.out_dir else ROOT / "results" / "exports"
    out.mkdir(parents=True, exist_ok=True)
    record = out / f"report_{args.preset}.jsonl"
    print(f"{len(configs)} configs x {args.repeats} repetitions, record: {record}")
    if args.dry_run:
        for cfg in configs:
            print("  " + bench.describe(cfg))
        return 0

    results = bench.run_grid(configs, repeats=args.repeats, out_path=record,
                             resume=not args.no_resume, verbose=True)
    rows = bench.summarize(results)
    bench.write_csv(rows, out / "summary.csv")
    export_csv.export_runs_csv(results, out / "runs.csv")
    export_csv.export_tasks_csv(results, out / "tasks.csv")
    (out / "figures").mkdir(exist_ok=True)
    for problem in PROBLEMS:
        subset = [r for r in results if r.config.problem == problem]
        for name, figure in all_charts(subset, problem=problem) if subset else []:
            figure.savefig(out / "figures" / f"{problem}_{name}.png", dpi=300, bbox_inches="tight")
    write_pdf_report(results, out / "report.pdf")
    print("\n" + bench.format_table(rows))
    print(f"\n{len(results)} runs. Files are in {out}. Run the same command again to resume.")
    return 0


def smoke(_args):
    from tests import smoke as smoke_test
    return int(smoke_test.main() or 0)


def build_parser():
    p = argparse.ArgumentParser(prog="main.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command")

    g = sub.add_parser("gui", help="open the window (default)")
    g.add_argument("--fake", action="store_true", help="use FakeExecutor (interface test)")
    g.add_argument("--fake-delay", type=float, default=0.02)
    g.set_defaults(func=gui)

    r = sub.add_parser("run", help="run one experiment without the window")
    r.add_argument("--problem", choices=PROBLEMS, default="kmeans")
    r.add_argument("--mode", default="sequential", help="one mode or several, comma separated")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--chunk-size", type=int, default=0, help="default: about 32 chunks")
    r.add_argument("--size", type=int, default=0, help="points (kmeans) or simulations (montecarlo)")
    r.add_argument("--repetitions", type=int, default=1)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--scheduling", choices=("static", "dynamic"), default="dynamic")
    r.add_argument("--uneven", action="store_true", help="a few chunks 5-10x larger")
    r.add_argument("--balanced", action="store_true", help="rebalance the chunk plan")
    r.add_argument("--k", type=int, default=3)
    r.add_argument("--max-iter", type=int, default=20)
    r.add_argument("--tol", type=float, default=1e-6)
    r.add_argument("--dims", type=int, default=2)
    r.add_argument("--clusters", type=int, default=5, help="clusters in the generated data")
    r.add_argument("--assets", type=int, default=3)
    r.add_argument("--var-level", type=float, default=0.95)
    r.add_argument("--worst-pct", type=float, default=1.0)
    r.add_argument("--fake", action="store_true", help="use FakeExecutor (interface test)")
    r.add_argument("--save", metavar="FILE", help="append the result to a JSON-lines file")
    r.set_defaults(func=run)

    b = sub.add_parser("report", help="run the grid, write CSVs, charts and the PDF report")
    b.add_argument("--preset", choices=("tiny", "reduced", "full"), default="reduced")
    b.add_argument("--problem", choices=("both",) + PROBLEMS, default="both")
    b.add_argument("--modes", default=",".join(MODES))
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--max-workers", type=int, default=None)
    b.add_argument("--chunk-size", type=int, default=None)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--out-dir", default=None)
    b.add_argument("--no-resume", action="store_true")
    b.add_argument("--dry-run", action="store_true", help="list the grid and stop")
    b.set_defaults(func=report)

    s = sub.add_parser("smoke", help="run the six-combination smoke test")
    s.set_defaults(func=smoke)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["gui"] + argv
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0) if hasattr(args, "func") else 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
