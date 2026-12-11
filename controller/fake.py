"""Deterministic local executor and synthetic results for UI/chart development."""
from __future__ import annotations

from random import Random
from time import perf_counter, sleep
from typing import Any, Sequence

from controller.contracts import ExperimentConfig, RunResult, TaskRecord


class FakeExecutor:
    """Runs the actual supplied chunk function locally; timings are simulated lightly."""
    def __init__(self, cfg: ExperimentConfig | None = None, monitor: Any = None,
                 stop_event: Any = None, delay: float = 0.0):
        self.cfg = cfg or ExperimentConfig("kmeans", "sequential", 1, 10, "static",
                                           False, False, 1, 0, 10)
        self.monitor = monitor
        self.stop_event = stop_event
        self.delay = max(0.0, float(delay))
        self.task_records: list[TaskRecord] = []
        self.startup_time = 0.0
        self._rng = Random(self.cfg.seed)
        self._iteration = 0
        self._closed = False
        self.chunk_plan: list[Any] | None = None

    def start(self, data: Any = None) -> None:
        self._closed = False

    def set_chunk_plan(self, chunks: Sequence[Any]) -> None:
        self.chunk_plan = list(chunks)

    def _stopped(self) -> bool:
        return bool(self.stop_event is not None and self.stop_event.is_set())

    def map(self, func, chunks: Sequence[Any], shared: Any = None) -> list[Any]:
        results = []
        self._iteration += 1
        base = perf_counter()
        begin = getattr(self.monitor, "begin_map", None)
        if callable(begin):
            begin(len(chunks))
        for task_id, chunk in enumerate(chunks):
            if self._stopped():
                from controller.contracts import StopRequested
                raise StopRequested("Experiment stopped by user.")
            submitted = perf_counter()
            start = perf_counter()
            try:
                # Contract C requires func(chunk, shared), including shared=None.
                result = func(chunk, shared)
                if self.delay:
                    sleep(self._rng.uniform(0, self.delay))
                end = perf_counter()
                worker_id = "fake-worker-0"
                record = TaskRecord(
                    task_id=len(self.task_records), chunk_id=_chunk_id(chunk, task_id),
                    iteration=self._iteration, worker_id=worker_id,
                    submitted=submitted-base, start=start-base, end=end-base,
                    received=perf_counter()-base, status="ok")
                results.append(result)
            except Exception:
                end = perf_counter()
                record = TaskRecord(
                    task_id=len(self.task_records), chunk_id=_chunk_id(chunk, task_id),
                    iteration=self._iteration, worker_id="fake-worker-0",
                    submitted=submitted-base, start=start-base, end=end-base,
                    received=perf_counter()-base, status="failed")
                self.task_records.append(record)
                self._notify(record)
                raise
            self.task_records.append(record)
            self._notify(record)
        end_map = getattr(self.monitor, "end_map", None)
        if callable(end_map):
            end_map()
        return results

    def _notify(self, record: TaskRecord) -> None:
        callback = getattr(self.monitor, "on_task_finished", None)
        if callable(callback):
            callback(record)

    def close(self) -> None:
        self._closed = True


def _chunk_id(chunk: Any, fallback: int) -> int:
    if isinstance(chunk, (tuple, list)) and len(chunk) == 3:
        try:
            return int(chunk[0])
        except (TypeError, ValueError):
            pass
    return fallback


def fake_run_results(seed: int = 7) -> list[RunResult]:
    """Generate chart fixtures including uneven work and a worker failure/retry."""
    rng = Random(seed)
    results: list[RunResult] = []
    for problem in ("kmeans", "montecarlo"):
        for mode in ("sequential", "multicore", "distributed"):
            cfg = ExperimentConfig(
                problem=problem, mode=mode, n_workers=1 if mode == "sequential" else 4,
                chunk_size=1000, scheduling="dynamic", load_balancing=True,
                uneven_chunks=True, repetitions=1, seed=seed, dataset_size=10_000,
                params={})
            plan = [(0, 0, 1000), (1, 1000, 2000), (2, 2000, 8000),
                    (3, 8000, 9000), (4, 9000, 10_000)]
            records = []
            t = 0.0
            events = []
            for i, task in enumerate(plan):
                duration = rng.uniform(0.01, 0.08) * (6 if i == 2 else 1)
                worker = f"worker-{i % cfg.n_workers}"
                status = "ok"
                if mode == "distributed" and i == 2:
                    status = "retried"
                    events.extend([
                        {"kind": "worker_failed", "worker_id": worker, "chunk_id": i},
                        {"kind": "task_rescheduled", "worker_id": f"worker-{(i+1)%cfg.n_workers}",
                         "chunk_id": i},
                    ])
                records.append(TaskRecord(i, i, 0, worker, t, t, t+duration,
                                          t+duration+0.002, status))
                t += duration
            results.append(RunResult(cfg, t, records, answer={}, quality={},
                                     peak_ram_mb=rng.uniform(20, 100),
                                     cpu_avg=rng.uniform(10, 90), events=events,
                                     chunk_plan=plan))
    return results
