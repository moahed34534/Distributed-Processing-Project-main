"""Experiment orchestration shared by the GUI, CLI and benchmark runner."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from time import time
from queue import Queue
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Any

from controller.contracts import ExperimentConfig, RunResult, StopRequested
from controller import registry


class ExperimentController:
    def __init__(self, executor_factory=None, monitor_factory=None, results_store=None,
                 event_queue=None, scheduler_modules=None):
        self.executor_factory = executor_factory
        self.monitor_factory = monitor_factory
        self.results_store = results_store
        self.event_queue = event_queue if event_queue is not None else Queue()
        self.stop_event = Event()
        self._run_lock = Lock()
        self._thread: Thread | None = None
        self.running = False
        self.scheduler_modules = scheduler_modules or {}

    def stop(self) -> None:
        self.stop_event.set()
        self._emit("stop_requested")

    def run_async(self, cfg: ExperimentConfig) -> Thread:
        if self.running:
            raise RuntimeError("An experiment is already running.")
        self._thread = Thread(target=self.run, args=(cfg,), daemon=True,
                               name="experiment-controller")
        self._thread.start()
        return self._thread

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _emit(self, kind: str, **payload: Any) -> None:
        self.event_queue.put({"kind": kind, "time": datetime.now(timezone.utc).isoformat(),
                              **payload})

    def _is_stopped(self) -> bool:
        return self.stop_event.is_set()

    def _make_monitor(self, cfg: ExperimentConfig):
        if self.monitor_factory is None:
            return None
        try:
            return self.monitor_factory(cfg, self.event_queue, self.stop_event)
        except TypeError:
            try:
                return self.monitor_factory(cfg, self.event_queue)
            except TypeError:
                return self.monitor_factory(cfg)

    def _make_executor(self, cfg, monitor):
        if self.executor_factory is not None:
            try:
                return self.executor_factory(cfg=cfg, monitor=monitor,
                                             stop_event=self.stop_event)
            except TypeError as exc:
                if "stop_event" not in str(exc):
                    raise
                return self.executor_factory(cfg=cfg, monitor=monitor)
        return registry.create_executor(cfg.mode, cfg, monitor, self.stop_event)

    def _prepare_chunks(self, problem, data, cfg):
        chunks = list(problem.make_chunks(data, cfg))
        if not chunks:
            raise ValueError("Problem.make_chunks returned no chunks.")
        # Preserve the team's standard chunk representation where available.
        plan = chunks
        if cfg.uneven_chunks:
            fn = self._scheduler_function("make_uneven")
            if fn:
                plan = list(fn(plan, cfg.seed))
        if cfg.load_balancing:
            fn = self._scheduler_function("rebalance")
            if fn:
                plan = list(fn(plan, cfg.n_workers))
        _validate_chunk_plan(plan)
        return plan

    def _scheduler_function(self, function_name):
        if function_name in self.scheduler_modules:
            return self.scheduler_modules[function_name]
        # The contract defines pure functions, but the team has not fixed one
        # module layout. Try common module names without requiring processing/.
        import importlib
        module_names = (
            "scheduling.load_balancer",
            "scheduling.scheduler",
            "scheduling.static_scheduler",
            "scheduling.dynamic_scheduler",
            "scheduling.chunk_scheduler",
        )
        for module_name in module_names:
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                continue
            candidate = getattr(module, function_name, None)
            if callable(candidate):
                return candidate
        return None

    def run(self, cfg: ExperimentConfig, stop_event=None) -> RunResult:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("An experiment is already running.")
        self.stop_event.clear()
        if stop_event is not None and stop_event.is_set():
            self.stop_event.set()
        self.running = True
        started = perf_counter()
        all_records, all_events, answers = [], [], []
        chunk_plan = []
        error = None
        stopped = False
        peak_ram = cpu_avg = startup_total = 0.0
        try:
            self._emit("experiment_started", problem=cfg.problem, mode=cfg.mode,
                       repetitions=cfg.repetitions)
            problem = registry.get_problem(cfg.problem)
            data = problem.generate_data(cfg)
            chunk_plan = self._prepare_chunks(problem, data, cfg)
            self._emit("chunks_prepared", count=len(chunk_plan))
            effective_cfg = replace(cfg, n_workers=1) if cfg.mode == "sequential" else cfg

            for repetition in range(cfg.repetitions):
                if self._is_stopped():
                    stopped = True
                    break
                self._emit("repetition_started", repetition=repetition + 1)
                one = self._run_one(problem, data, effective_cfg, chunk_plan, repetition)
                all_records.extend(one["task_records"])
                all_events.extend(one["events"])
                answers.append(one["answer"])
                startup_total += one["startup_time"]
                peak_ram = max(peak_ram, one["peak_ram_mb"])
                cpu_avg = max(cpu_avg, one["cpu_avg"])
                if one["error"]:
                    error = one["error"]
                    self._emit("repetition_failed", repetition=repetition + 1, error=error)
                    # A failed repetition is recorded; later repetitions may still run.
                if one["stopped"]:
                    stopped = True
                    break

            elapsed = perf_counter() - started
            if error:
                all_events.append({"kind": "experiment_error", "error": error})
            if stopped:
                all_events.append({"kind": "experiment_stopped"})
            result = RunResult(
                config=cfg, total_time=elapsed, task_records=all_records,
                answer={"repetitions": answers}, quality={},
                peak_ram_mb=peak_ram, cpu_avg=cpu_avg, events=all_events,
                chunk_plan=chunk_plan, startup_time=startup_total,
                timestamp=time())
            if self.results_store is not None:
                self.results_store.add(result)
            self._emit("experiment_error" if error else "experiment_finished",
                       stopped=stopped, error=error, total_time=elapsed)
            return result
        except StopRequested:
            stopped = True
            elapsed = perf_counter() - started
            all_events.append({"kind": "experiment_stopped"})
            result = RunResult(
                config=cfg, total_time=elapsed, task_records=all_records,
                answer={"repetitions": answers}, quality={},
                peak_ram_mb=peak_ram, cpu_avg=cpu_avg, events=all_events,
                chunk_plan=chunk_plan, startup_time=startup_total,
                timestamp=time())
            if self.results_store is not None:
                self.results_store.add(result)
            self._emit("experiment_finished", stopped=True, total_time=elapsed)
            return result
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._emit("experiment_error", error=error)
            elapsed = perf_counter() - started
            all_events.append({"kind": "experiment_error", "error": error})
            result = RunResult(
                config=cfg, total_time=elapsed, task_records=all_records,
                answer={"repetitions": answers}, quality={},
                peak_ram_mb=peak_ram, cpu_avg=cpu_avg, events=all_events,
                chunk_plan=chunk_plan, startup_time=startup_total,
                timestamp=time())
            if self.results_store is not None:
                self.results_store.add(result)
            return result
        finally:
            self.running = False
            self._run_lock.release()

    def _run_one(self, problem, data, cfg, chunk_plan, repetition):
        monitor = self._make_monitor(cfg)
        executor = None
        started = perf_counter()
        error = None
        stopped = False
        answer = None
        try:
            executor = self._make_executor(cfg, monitor)
            if hasattr(executor, "set_chunk_plan"):
                executor.set_chunk_plan(chunk_plan)
            if hasattr(executor, "start"):
                executor.start(data)
            if monitor is not None and hasattr(monitor, "start"):
                monitor.start()
            # Frozen Contract B: exactly four arguments after self.
            answer = problem.run(executor, data, cfg, monitor)
        except StopRequested:
            stopped = True
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._emit("run_failed", repetition=repetition + 1, error=error)
        finally:
            if monitor is not None and hasattr(monitor, "stop"):
                try:
                    monitor.stop()
                except Exception as exc:
                    self._emit("monitor_cleanup_error", error=str(exc))
            if executor is not None and hasattr(executor, "close"):
                try:
                    executor.close()
                except Exception as exc:
                    self._emit("executor_cleanup_error", error=str(exc))

        records = list(getattr(executor, "task_records", []) or [])
        events = list(getattr(monitor, "events", []) or [])
        metrics = getattr(monitor, "snapshot", None)
        if callable(metrics):
            try:
                metrics = metrics()
            except Exception:
                metrics = {}
        metrics = metrics if isinstance(metrics, dict) else {}
        peak_ram = float(metrics.get("peak_ram_mb", getattr(monitor, "peak_ram_mb", 0.0)) or 0.0)
        cpu_avg = float(metrics.get("cpu_avg", getattr(monitor, "cpu_avg", 0.0)) or 0.0)
        startup = float(getattr(executor, "startup_time", 0.0) or 0.0)
        self._emit("repetition_finished", repetition=repetition + 1,
                   stopped=stopped, error=error, elapsed=perf_counter()-started)
        return {"answer": answer, "task_records": records, "events": events,
                "peak_ram_mb": peak_ram, "cpu_avg": cpu_avg,
                "startup_time": startup, "error": error, "stopped": stopped}


def _validate_chunk_plan(plan):
    if not plan:
        raise ValueError("Chunk plan is empty.")
    for index, task in enumerate(plan):
        if not isinstance(task, (tuple, list)) or len(task) != 3:
            # The project's canonical scheduler task is (chunk_id, start, end).
            # Some early problem plugins return (start, end); accept those only
            # as raw chunks, but don't pretend they are scheduler triples.
            if isinstance(task, (tuple, list)) and len(task) == 2:
                continue
            raise ValueError(f"Invalid chunk at index {index}: {task!r}")
        chunk_id, start, end = task
        if end <= start:
            raise ValueError(f"Invalid chunk range at index {index}: {task!r}")
