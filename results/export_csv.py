from __future__ import annotations

import csv
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

from controller.contracts import RunResult
from results.performance import is_demo, run_time
from results.store import status_of


def _workers(r: RunResult) -> int:
    return 1 if r.config.mode == "sequential" else max(1, int(r.config.n_workers))


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def _answer_numbers(r: RunResult) -> dict[str, Any]:
    reps = (r.answer or {}).get("repetitions") or []
    rep = reps[-1] if reps and isinstance(reps[-1], dict) else {}
    answer, quality = rep.get("answer") or {}, rep.get("quality") or {}
    if r.config.problem == "kmeans":
        return {"sse": quality.get("sse"), "iterations": quality.get("iterations"),
                "converged": quality.get("converged")}
    return {"mean_return": answer.get("mean_return"), "prob_loss": answer.get("prob_loss"),
            "var": answer.get("var"), "worst_case_loss": answer.get("worst_case_loss")}


def _sequential_baseline(results: Sequence[RunResult]) -> dict[tuple, float]:
    groups: dict[tuple, list[float]] = {}
    for r in results:
        if r.config.mode != "sequential" or is_demo(r) or status_of(r) != "ok":
            continue
        key = (r.config.problem, r.config.dataset_size, r.config.params.get("k"))
        groups.setdefault(key, []).append(run_time(r))
    return {k: statistics.fmean(v) for k, v in groups.items() if v}


def run_rows(results: Iterable[RunResult]) -> list[dict[str, Any]]:
    results = list(results)
    baseline = _sequential_baseline(results)
    rows = []
    for index, r in enumerate(results, start=1):
        c = r.config
        t = _safe(lambda: run_time(r))
        n = _workers(r)
        t1 = baseline.get((c.problem, c.dataset_size, c.params.get("k")))
        ok = status_of(r) == "ok" and not is_demo(r) and t and t1
        speedup = t1 / t if ok else None
        records = r.task_records or []
        row = {
            "run": index,
            "date": datetime.fromtimestamp(r.timestamp).strftime("%Y-%m-%d %H:%M:%S")
            if r.timestamp else "",
            "problem": c.problem, "mode": c.mode, "workers": n,
            "dataset_size": c.dataset_size, "k": c.params.get("k"),
            "chunk_size": c.chunk_size, "scheduling": c.scheduling,
            "load_balancing": c.load_balancing, "uneven_chunks": c.uneven_chunks,
            "seed": c.seed, "repetitions": c.repetitions, "repetition_index": r.repetition,
            "demo_run": is_demo(r), "status": status_of(r),
            "algorithm_time_s": t, "total_time_s": r.total_time, "startup_time_s": r.startup_time,
            "speedup": speedup, "efficiency": (speedup / n) if speedup else None,
            "peak_ram_mb": r.peak_ram_mb, "cpu_avg_percent": r.cpu_avg,
            "n_chunks": len(r.chunk_plan or []), "n_tasks": len(records),
            "failed_tasks": sum(1 for x in records if x.status == "failed"),
            "retried_tasks": sum(1 for x in records if x.status == "retried"),
        }
        row.update(_answer_numbers(r))
        rows.append(row)
    return rows


def _write(rows: Sequence[dict], path: str | Path) -> int:
    columns: list[str] = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def export_runs_csv(results: Iterable[RunResult], path: str | Path) -> int:
    return _write(run_rows(results), path)


def export_summary_csv(results: Iterable[RunResult], path: str | Path) -> int:
    from benchmark.benchmark import summarize
    return _write(summarize(list(results)), path)


def export_tasks_csv(results: Iterable[RunResult], path: str | Path) -> int:
    rows = []
    for index, r in enumerate(results, start=1):
        records = list(r.task_records or [])
        origin = min([rec.start for rec in records if rec.start] +
                     [rec.submitted for rec in records if rec.submitted] or [0.0])
        for rec in records:
            rows.append({"run": index, "problem": r.config.problem, "mode": r.config.mode,
                         "task_id": rec.task_id, "chunk_id": rec.chunk_id,
                         "iteration": rec.iteration, "worker_id": rec.worker_id,
                         "run_start_epoch": origin,
                         "submitted": rec.submitted - origin,
                         "start": rec.start - origin,
                         "end": rec.end - origin,
                         "received": (rec.received - origin) if rec.received else None,
                         "duration": rec.end - rec.start,
                         "status": rec.status})
    return _write(rows, path)
