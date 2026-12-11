"""monitor_screen.py - Screen 2: Live Monitor.

The main window reads the controller/monitor event queue every ~200 ms and
passes each event (a dict with a "kind") to handle_event(). Nothing here runs
in another thread and nothing here may raise: an unexpected payload is logged
as text, never a crash.

"progress" events come in three shapes and are told apart by their keys:
    Monitor snapshot  {"completed", "failed", "active_workers", "cpu_percent", "ram_mb", ...}
    K-Means iteration {"iteration", "sse", "shift"}            (algorithms/kmeans.py)
    Monte Carlo stage {"stage", "chunks", "scenarios"}          (algorithms/monte_carlo.py)

The engines do not tell the monitor the total number of tasks, so the
progress bar is estimated here from the chunk count (controller event
"chunks_prepared"), the task_done events and, for K-Means, the iteration
number against max_iter (K-Means usually converges earlier and then jumps to 100 %).
"""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk
from typing import Any

SNAPSHOT_KEYS = ("completed", "failed", "active_workers", "cpu_percent", "ram_mb", "elapsed")
MAX_LOG_LINES = 2000

# Event log colors (tag -> color); failures and recovery stand out.
TAG_COLORS = {
    "failure": "#b42318",      # worker failed / lost / killed, task failed, errors
    "recovery": "#c2620a",     # tasks rescheduled / retried
    "good": "#2e7d4f",         # worker up, experiment finished
    "info": "#1f4f8a",
    "muted": "#6b7787",
}

MODE_NAMES = {"sequential": "Sequential", "multicore": "Multi-core (multiprocessing)",
              "distributed": "Distributed (Dask)"}


def _num(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default   # NaN -> default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _worker(value: Any) -> str:
    """'tcp://127.0.0.1:34197' -> '127.0.0.1:34197' (a Dask worker address, easier to read)."""
    return str(value).split("://")[-1]


def _short(value: Any, limit: int = 160) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit - 3] + "..."


class MonitorScreen(ttk.Frame):
    def __init__(self, parent: tk.Misc):
        super().__init__(parent, padding=10)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        self._build()
        self.reset(None)

    # ---------------- layout ----------------
    def _build(self) -> None:
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(top, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=0, sticky="ew")
        self.progress_label = ttk.Label(top, text="0 %", width=8, anchor="e")
        self.progress_label.grid(row=0, column=1, padx=(8, 0))
        self.detail_label = ttk.Label(top, text="")
        self.detail_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        stats = ttk.LabelFrame(self, text="Live values", padding=8)
        stats.grid(row=1, column=0, sticky="ew", pady=8)
        self.values: dict[str, ttk.Label] = {}
        items = [("status", "Status"), ("mode", "Current mode"), ("elapsed", "Elapsed time"),
                 ("workers", "Active workers"), ("completed", "Completed tasks"),
                 ("failed", "Failed tasks"), ("retried", "Rescheduled tasks"),
                 ("cpu", "CPU usage"), ("ram", "RAM usage"), ("peak", "Peak RAM"),
                 ("repetition", "Repetition")]
        for i, (key, title) in enumerate(items):
            row, col = divmod(i, 3)
            ttk.Label(stats, text=title + ":").grid(row=row, column=col * 2, sticky="w", padx=(0, 6), pady=2)
            label = ttk.Label(stats, text="-", width=26)
            label.grid(row=row, column=col * 2 + 1, sticky="w", pady=2)
            self.values[key] = label

        log_box = ttk.LabelFrame(self, text="Event log", padding=4)
        log_box.grid(row=2, column=0, sticky="nsew")
        log_box.rowconfigure(0, weight=1)
        log_box.columnconfigure(0, weight=1)
        self.log = tk.Text(log_box, height=14, wrap="word", state="disabled",
                           font=("Consolas", 9), background="#f7f9fb", foreground="#1e2a38",
                           highlightbackground="#b4bfcc", highlightcolor="#2f6db5")
        scroll = ttk.Scrollbar(log_box, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        for tag, color in TAG_COLORS.items():
            self.log.tag_configure(tag, foreground=color)
        self.log.tag_configure("failure", foreground=TAG_COLORS["failure"], font=("Consolas", 9, "bold"))
        self.log.tag_configure("recovery", foreground=TAG_COLORS["recovery"], font=("Consolas", 9, "bold"))

    # ---------------- state ----------------
    def reset(self, cfg: Any) -> None:
        """Clear everything for a new run (cfg may be None)."""
        self.cfg = cfg
        self.problem = getattr(cfg, "problem", "")
        self.repetitions = max(1, _int(getattr(cfg, "repetitions", 1), 1))
        params = getattr(cfg, "params", None)
        self.max_iter = max(1, _int(params.get("max_iter", 100), 100)) if isinstance(params, dict) else 100
        self.n_chunks = 0
        self.repetition = 1
        self.iteration = 0
        self.done_in_iteration: dict[Any, int] = {}
        self.completed_total = 0
        self.failed_total = 0
        self.retried_seen = 0          # retried count of the current repetition's monitor
        self.retried_total = 0
        self._failed_workers: set[str] = set()
        self.started_at: float | None = None
        self.finished = False
        self.fraction = 0.0
        self._set_progress(0.0)
        self.detail_label.configure(text="")
        for label in self.values.values():
            label.configure(text="-")
        if cfg is not None:
            self.values["mode"].configure(text=MODE_NAMES.get(cfg.mode, str(cfg.mode)))
            self.values["status"].configure(text="Starting...")
            self.values["repetition"].configure(text=f"1 / {self.repetitions}")
            for key in ("completed", "failed", "retried", "workers"):
                self.values[key].configure(text="0")
            self.started_at = time.perf_counter()

    def clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    # ---------------- updates from the main window ----------------
    def tick(self) -> None:
        """Called on every poll: keeps the elapsed time moving."""
        if self.started_at is not None and not self.finished:
            self.values["elapsed"].configure(text=f"{time.perf_counter() - self.started_at:.1f} s")

    def handle_event(self, event: Any) -> None:
        """Update the screen from one queue item. Never raises."""
        try:
            if not isinstance(event, dict):
                self.add_log(f"(unexpected item: {_short(event)})", "muted")
                return
            self._dispatch(str(event.get("kind", "")), event)
        except Exception as exc:                          # defensive: the GUI must survive
            self.add_log(f"(could not show event {_short(event, 80)}: {exc})", "muted")

    def _dispatch(self, kind: str, e: dict) -> None:
        if kind == "progress":
            if any(key in e for key in SNAPSHOT_KEYS):
                self._snapshot(e)
            elif "iteration" in e:
                self._kmeans_iteration(e)
            elif "stage" in e:
                self.detail_label.configure(text=f"Monte Carlo: {e.get('stage')} "
                                                 f"({e.get('chunks', '?')} chunks, "
                                                 f"{e.get('scenarios', '?')} scenarios)")
                self.add_log(f"Monte Carlo stage: {e.get('stage')}", "info")
            return
        if kind == "task_done":
            self._task_done(e)
            return
        handler = {
            "experiment_started": lambda: self._line(
                f"Experiment started: {e.get('problem')} / {e.get('mode')}, "
                f"{e.get('repetitions')} repetition(s)", "info", "Running"),
            "chunks_prepared": lambda: self._chunks(e),
            "repetition_started": lambda: self._repetition(e),
            "repetition_finished": lambda: self._line(
                f"Repetition {e.get('repetition')} finished in {_num(e.get('elapsed')):.3f} s"
                + (" (stopped)" if e.get("stopped") else "")
                + (f" - error: {e.get('error')}" if e.get("error") else ""),
                "failure" if e.get("error") else "muted"),
            "worker_up": lambda: self._line(f"Worker up: {_worker(e.get('worker_id'))}", "good"),
            "worker_down": lambda: self._worker_down(e),
            "worker_lost": lambda: self._worker_lost(e),
            "failure_triggered": lambda: self._line(
                f"Killing worker {_worker(e.get('worker_id'))} (pid {e.get('pid')}) on request", "failure"),
            "task_failed": lambda: self._task_failed(e),
            "run_failed": lambda: self._line(f"Run failed: {e.get('error')}", "failure"),
            "repetition_failed": lambda: self._line(
                f"Repetition {e.get('repetition')} failed: {e.get('error')}", "failure"),
            "stop_requested": lambda: self._line("Stop requested...", "recovery", "Stopping..."),
            "experiment_finished": lambda: self._finished(e),
            "experiment_error": lambda: self._error(e),
            "monitor_cleanup_error": lambda: self._line(f"Monitor cleanup error: {e.get('error')}", "muted"),
            "executor_cleanup_error": lambda: self._line(f"Executor cleanup error: {e.get('error')}", "muted"),
        }.get(kind)
        if handler is not None:
            handler()
            return
        extra = {k: v for k, v in e.items() if k not in ("kind", "time")}
        self.add_log(f"{kind or 'event'}: {_short(extra)}", "muted")

    def _line(self, text: str, tag: str, status: str | None = None) -> None:
        self.add_log(text, tag)
        if status:
            self.values["status"].configure(text=status)

    def _worker_down(self, e: dict) -> None:
        self._failed_workers.add(_worker(e.get("worker_id")))
        self.add_log(f"WORKER FAILED: worker {_worker(e.get('worker_id'))} is down - its unfinished "
                     "tasks will be rescheduled", "failure")
        self.values["status"].configure(text="Running (worker lost)")

    def _worker_lost(self, e: dict) -> None:
        wid = _worker(e.get("worker_id"))
        if wid not in self._failed_workers:               # worker_down already reported it
            self._worker_down(e)

    def _snapshot(self, e: dict) -> None:
        if "active_workers" in e:
            self.values["workers"].configure(text=str(_int(e.get("active_workers"))))
        if "cpu_percent" in e:
            self.values["cpu"].configure(text=f"{_num(e.get('cpu_percent')):.0f} %")
        if "ram_mb" in e:
            self.values["ram"].configure(text=f"{_num(e.get('ram_mb')):.0f} MB")
        if "peak_ram_mb" in e:
            self.values["peak"].configure(text=f"{_num(e.get('peak_ram_mb')):.0f} MB")
        if "failed" in e:
            self.failed_total = max(self.failed_total, _int(e.get("failed")))
            self.values["failed"].configure(text=str(self.failed_total))
        if "retried" in e:
            retried = _int(e.get("retried"))
            if retried > self.retried_seen:
                new = retried - self.retried_seen
                self.retried_total += new
                self.add_log(f"TASKS RESCHEDULED: {new} unfinished task(s) moved to the "
                             "remaining workers", "recovery")
                self.retried_seen = retried
            self.values["retried"].configure(text=str(self.retried_total))

    def _kmeans_iteration(self, e: dict) -> None:
        self.iteration = max(self.iteration, _int(e.get("iteration")))
        sse, shift = _num(e.get("sse"), float("nan")), _num(e.get("shift"), float("nan"))
        text = f"K-Means iteration {self.iteration}: SSE = {sse:.6g}, center shift = {shift:.3g}"
        self.detail_label.configure(text=text)
        self.add_log(text, "info")
        self._update_progress()

    def _chunks(self, e: dict) -> None:
        self.n_chunks = max(0, _int(e.get("count")))
        self.add_log(f"Chunks prepared: {self.n_chunks}", "info")

    def _repetition(self, e: dict) -> None:
        self.repetition = max(1, _int(e.get("repetition"), 1))
        self.iteration = 0
        self.done_in_iteration = {}
        self.retried_seen = 0                    # a new monitor starts counting again
        self.values["repetition"].configure(text=f"{self.repetition} / {self.repetitions}")
        self.add_log(f"Repetition {self.repetition} started", "muted")
        self._update_progress()

    def _task_done(self, e: dict) -> None:
        self.completed_total += 1
        key = e.get("iteration")
        self.done_in_iteration[key] = self.done_in_iteration.get(key, 0) + 1
        self.values["completed"].configure(text=str(self.completed_total))
        self._update_progress()

    def _task_failed(self, e: dict) -> None:
        self.failed_total += 1
        self.values["failed"].configure(text=str(self.failed_total))
        self.add_log(f"TASK FAILED: chunk {e.get('chunk_id')} on worker {e.get('worker_id') or '?'}",
                     "failure")

    def _finished(self, e: dict) -> None:
        stopped = bool(e.get("stopped"))
        self.finished = True
        if not stopped:
            self._set_progress(1.0)
        self.values["status"].configure(text="Stopped" if stopped else "Finished")
        total = e.get("total_time")
        self.add_log(("Experiment stopped" if stopped else "Experiment finished")
                     + (f" after {_num(total):.3f} s" if total is not None else ""),
                     "recovery" if stopped else "good")

    def _error(self, e: dict) -> None:
        self.finished = True
        self.values["status"].configure(text="Error")
        self.add_log(f"ERROR: {e.get('error') or 'unknown error'}", "failure")

    # ---------------- progress ----------------
    def _update_progress(self) -> None:
        if self.finished:
            return
        if self.n_chunks <= 0:
            return
        if self.problem == "kmeans":
            current = max(self.done_in_iteration, key=lambda k: _int(k), default=None)
            done_now = self.done_in_iteration.get(current, 0) if current is not None else 0
            iteration = max(self.iteration, _int(current))
            part = (max(0, iteration - 1) + min(1.0, done_now / self.n_chunks)) / self.max_iter
        else:
            part = sum(self.done_in_iteration.values()) / self.n_chunks
        overall = (self.repetition - 1 + min(1.0, part)) / self.repetitions
        self._set_progress(min(0.99, overall))

    def _set_progress(self, fraction: float) -> None:
        self.fraction = max(self.fraction if fraction > 0 else 0.0, fraction)
        self.progress.configure(value=self.fraction * 100)
        self.progress_label.configure(text=f"{self.fraction * 100:.0f} %")

    # ---------------- log ----------------
    def add_log(self, text: str, tag: str = "info") -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log.configure(state="normal")
        self.log.insert("end", f"[{stamp}] {text}\n", tag if tag in TAG_COLORS else "info")
        lines = int(self.log.index("end-1c").split(".")[0])
        if lines > MAX_LOG_LINES:
            self.log.delete("1.0", f"{lines - MAX_LOG_LINES}.0")
        self.log.see("end")
        self.log.configure(state="disabled")
