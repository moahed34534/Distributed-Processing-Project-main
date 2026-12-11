from __future__ import annotations

import statistics
from typing import Iterable

from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from controller.contracts import RunResult
from results.performance import is_demo, run_time
from results.store import status_of

MODES = ("sequential", "multicore", "distributed")
MODE_LABELS = {"sequential": "Sequential", "multicore": "Multi-core", "distributed": "Distributed (Dask)"}
MODE_COLORS = {"sequential": "#7a8799", "multicore": "#2f6db5", "distributed": "#e08a1e"}
STATUS_COLORS = {"ok": "#2f6db5", "retried": "#e08a1e", "failed": "#c0392b"}
PROBLEM_LABELS = {"kmeans": "K-Means", "montecarlo": "Monte Carlo"}

FAILED_WORKER_EVENTS = ("worker_failed", "worker_lost", "worker_down", "failure_triggered")


def _usable(results: Iterable[RunResult], problem: str | None) -> list[RunResult]:
    runs = list(results)
    if problem is None:
        counts: dict[str, int] = {}
        for r in runs:
            counts[r.config.problem] = counts.get(r.config.problem, 0) + 1
        problem = max(counts, key=counts.get) if counts else None
    good = [r for r in runs if status_of(r) == "ok" and (problem is None or r.config.problem == problem)]
    real = [r for r in good if not is_demo(r)]
    return real or good


def _workers(r: RunResult) -> int:
    return 1 if r.config.mode == "sequential" else max(1, int(r.config.n_workers))


def _mean(values):
    return statistics.fmean(values) if values else None


def _title(base: str, problem: str | None) -> str:
    return f"{base} - {PROBLEM_LABELS.get(problem, problem)}" if problem else base


def _empty(fig: Figure, title: str, message: str = "No data yet.\nRun an experiment first.") -> Figure:
    ax = fig.add_subplot(111)
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", color="#5b6878", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    return fig


def _size_label(n: int) -> str:
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1_000 and n % 1_000 == 0:
        return f"{n // 1_000}k"
    return str(n)


def _new_figure(figsize=(7.5, 4.5)) -> Figure:
    return Figure(figsize=figsize, dpi=100, layout="constrained")


def chart_execution_time(results: Iterable[RunResult], problem: str | None = None,
                         figsize=(7.5, 4.5)) -> Figure:
    fig = _new_figure(figsize)
    title = _title("Execution time by dataset size", problem)
    runs = _usable(results, problem)
    groups: dict[tuple, list[float]] = {}
    for r in runs:
        groups.setdefault((r.config.dataset_size, r.config.mode), []).append(run_time(r))
    if not groups:
        return _empty(fig, title)
    sizes = sorted({s for s, _ in groups})
    modes = [m for m in MODES if any((s, m) in groups for s in sizes)]
    ax = fig.add_subplot(111)
    width = 0.8 / len(modes)
    for i, mode in enumerate(modes):
        xs = [j + (i - (len(modes) - 1) / 2) * width for j in range(len(sizes))]
        ys = [_mean(groups.get((s, mode), [])) or 0 for s in sizes]
        bars = ax.bar(xs, ys, width * 0.92, label=MODE_LABELS[mode], color=MODE_COLORS[mode])
        for bar, y, s in zip(bars, ys, sizes):
            if (s, mode) in groups:
                ax.annotate(f"{y:.3g}", (bar.get_x() + bar.get_width() / 2, y), ha="center",
                            va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([_size_label(s) for s in sizes])
    ax.set_xlabel("Dataset size (points / simulations)")
    ax.set_ylabel("Algorithm time (seconds)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    return fig


def _speedup_points(runs: list[RunResult]) -> dict[tuple, dict[int, float]]:
    base: dict[tuple, list[float]] = {}
    for r in runs:
        if r.config.mode == "sequential":
            base.setdefault((r.config.problem, r.config.dataset_size, r.config.params.get("k")), []).append(run_time(r))
    t1 = {k: _mean(v) for k, v in base.items()}
    acc: dict[tuple, dict[int, list[float]]] = {}
    for r in runs:
        if r.config.mode == "sequential":
            continue
        ref = t1.get((r.config.problem, r.config.dataset_size, r.config.params.get("k")))
        t = run_time(r)
        if ref and t:
            acc.setdefault((r.config.mode, r.config.dataset_size), {}).setdefault(_workers(r), []).append(ref / t)
    return {key: {w: _mean(v) for w, v in sorted(d.items())} for key, d in acc.items()}


def chart_speedup_efficiency(results: Iterable[RunResult], problem: str | None = None,
                             figsize=(9.5, 4.5)) -> Figure:
    fig = _new_figure(figsize)
    title = _title("Speedup and efficiency", problem)
    points = _speedup_points(_usable(results, problem))
    if not points:
        return _empty(fig, title, "No speedup data yet.\nRun the sequential mode AND a parallel mode\n"
                                  "with the same dataset size.")
    ax1, ax2 = fig.subplots(1, 2)
    sizes = sorted({s for _, s in points})
    styles = ["-", "--", ":", "-."]
    max_w = 1
    for (mode, size), by_workers in sorted(points.items(), key=lambda kv: (MODES.index(kv[0][0]), kv[0][1])):
        ws = list(by_workers)
        max_w = max(max_w, max(ws))
        style = styles[sizes.index(size) % len(styles)]
        label = f"{MODE_LABELS[mode]}, {_size_label(size)}"
        ax1.plot(ws, [by_workers[w] for w in ws], style, marker="o", color=MODE_COLORS[mode], label=label)
        ax2.plot(ws, [by_workers[w] / w for w in ws], style, marker="o", color=MODE_COLORS[mode], label=label)
    ideal = list(range(1, max_w + 1))
    ax1.plot(ideal, ideal, color="#2e8b57", linestyle="-", linewidth=1, alpha=0.7, label="Ideal (speedup = n)")
    ax2.axhline(1.0, color="#2e8b57", linewidth=1, alpha=0.7, label="Ideal (1.0)")
    ax1.set_title("Speedup S(n) = T(1) / T(n)")
    ax1.set_xlabel("Workers (n)")
    ax1.set_ylabel("Speedup (x)")
    ax2.set_title("Efficiency E(n) = S(n) / n")
    ax2.set_xlabel("Workers (n)")
    ax2.set_ylabel("Efficiency (1.0 = perfect)")
    ax2.set_ylim(bottom=0)
    for ax in (ax1, ax2):
        ax.set_xticks(sorted({w for d in points.values() for w in d} | {1}))
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=7)
    fig.suptitle(title)
    return fig


def chart_chunk_size(results: Iterable[RunResult], problem: str | None = None,
                     size: int | None = None, figsize=(7.5, 4.5)) -> Figure:
    fig = _new_figure(figsize)
    runs = _usable(results, problem)
    by_size: dict[int, set[int]] = {}
    for r in runs:
        by_size.setdefault(r.config.dataset_size, set()).add(r.config.chunk_size)
    if size is None and by_size:
        size = max(by_size, key=lambda s: (len(by_size[s]), s))
    runs = [r for r in runs if size is None or r.config.dataset_size == size]
    noun = "simulations" if runs and runs[0].config.problem == "montecarlo" else "points"
    title = _title("Total time vs chunk size", problem)
    if size is not None:
        title += f" ({_size_label(size)} {noun})"
    groups: dict[tuple, list[float]] = {}
    for r in runs:
        groups.setdefault((r.config.mode, r.config.chunk_size), []).append(
            r.total_time / max(1, r.config.repetitions))
    chunk_sizes = {c for _, c in groups}
    if len(chunk_sizes) < 2:
        return _empty(fig, title, "Needs runs with at least two different chunk sizes\n"
                                  "(study 6.3 in benchmark/studies.py).")
    ax = fig.add_subplot(111)
    for mode in MODES:
        pts = sorted((c, _mean(v)) for (m, c), v in groups.items() if m == mode)
        if len(pts) >= 1:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                    color=MODE_COLORS[mode], label=MODE_LABELS[mode])
    ax.set_xscale("log")
    ax.set_xlabel("Chunk size (items per chunk, log scale)")
    ax.set_ylabel("Total time (data + startup + algorithm, seconds)")
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    return fig


def _short_worker_names(records, events) -> dict[str, str]:
    seen: list[str] = []
    for rec in sorted(records, key=lambda x: (x.start, x.task_id)):
        if str(rec.worker_id) not in seen:
            seen.append(str(rec.worker_id))
    for ev in events:
        wid = ev.get("worker_id") if isinstance(ev, dict) else None
        if wid is not None and str(wid) not in seen:
            seen.append(str(wid))
    def name(index: int, worker: str) -> str:
        if not worker:
            return "main process"
        if len(seen) == 1 and len(worker) <= 14:
            return worker
        return worker if len(worker) <= 10 else f"Worker {index + 1}"

    return {w: name(i, w) for i, w in enumerate(seen)}


def chart_worker_timeline(result: RunResult, figsize=(9.5, 4.8)) -> Figure:
    fig = _new_figure(figsize)
    c = result.config
    title = (f"Worker timeline - {PROBLEM_LABELS.get(c.problem, c.problem)}, "
             f"{MODE_LABELS.get(c.mode, c.mode)}, {_workers(result)} worker(s), chunk {c.chunk_size}")
    records = list(result.task_records or [])
    if not records:
        return _empty(fig, title, "This run has no task records.")
    events = [e for e in (result.events or []) if isinstance(e, dict)]
    names = _short_worker_names(records, events)
    failed_workers = {str(e.get("worker_id")) for e in events
                      if e.get("kind") in FAILED_WORKER_EVENTS and e.get("worker_id") is not None}
    failed_workers |= {str(r.worker_id) for r in records if r.status == "failed"}
    order = list(names)
    row_of = {w: i for i, w in enumerate(order)}

    origin = min([r.start for r in records if r.start] +
                 [r.submitted for r in records if r.submitted] or [0.0])

    ax = fig.add_subplot(111)
    total = max(max(r.end for r in records) - origin, 1e-9)
    last_end: dict[str, float] = {}
    for rec in records:
        w = str(rec.worker_id)
        y = row_of[w]
        dur = rec.end - rec.start
        if dur <= 0:
            at = max(0.0, (rec.received or rec.submitted or origin) - origin)
            ax.plot([at], [y], marker="|", markersize=10, color=STATUS_COLORS["retried"], zorder=4)
            last_end[w] = max(last_end.get(w, 0.0), at)
            continue
        start = max(0.0, rec.start - origin)
        wide = dur > total * 0.004
        ax.broken_barh([(start, dur)], (y - 0.35, 0.7), facecolors=STATUS_COLORS.get(rec.status, "#2f6db5"),
                       edgecolor="white" if wide else "none", linewidth=0.6 if wide else 0.0,
                       hatch="//" if rec.status == "failed" else None)
        last_end[w] = max(last_end.get(w, 0.0), start + dur)
    if len(records) <= 60:
        for rec in records:
            dur = rec.end - rec.start
            if dur > total * 0.025:
                ax.text(max(0.0, rec.start - origin) + dur / 2, row_of[str(rec.worker_id)], str(rec.chunk_id),
                        ha="center", va="center", fontsize=7, color="white")
    for w in failed_workers:
        if w in row_of:
            at = last_end.get(w, 0.0)
            ax.plot([at], [row_of[w]], marker="X", color="#c0392b", markersize=13,
                    markeredgecolor="white", zorder=5)
            retried_here = sum(1 for r in records
                               if str(r.worker_id) == w and r.status == "retried")
            note = (f"worker failed, {retried_here} task(s) rescheduled" if retried_here
                    else "worker failed")
            ax.annotate(note, (at, row_of[w]), xytext=(9, 0), textcoords="offset points",
                        fontsize=8, color="#c0392b", va="center", zorder=6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[w] + ("  (FAILED)" if w in failed_workers else "") for w in order])
    for label, w in zip(ax.get_yticklabels(), order):
        if w in failed_workers:
            label.set_color("#c0392b")
    ax.invert_yaxis()
    ax.set_xlim(0, total * 1.03)
    ax.set_xlabel("Time since the run started (seconds)")
    ax.set_ylabel("Worker")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    handles = [Patch(color=STATUS_COLORS["ok"], label="Task ok"),
               Patch(color=STATUS_COLORS["retried"], label="Task retried (rescheduled)"),
               Patch(facecolor=STATUS_COLORS["failed"], hatch="//", label="Task failed")]
    if failed_workers:
        handles.append(Line2D([], [], marker="X", color="#c0392b", linestyle="", markersize=10,
                              label="Worker failed"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(handles), fontsize=8)
    return fig


def all_charts(results: list[RunResult], timeline_result: RunResult | None = None,
               problem: str | None = None) -> list[tuple[str, Figure]]:
    out = [("execution_time", chart_execution_time(results, problem)),
           ("speedup_efficiency", chart_speedup_efficiency(results, problem)),
           ("chunk_size", chart_chunk_size(results, problem))]
    target = timeline_result or (results[-1] if results else None)
    if target is not None:
        out.append(("worker_timeline", chart_worker_timeline(target)))
    return out
