"""main_window.py - the application window with three tabs.

    Configure & Run | Live Monitor | Results

Threading rule: the experiment NEVER runs in the GUI thread. Start builds an
ExperimentConfig and runs ExperimentController.run(cfg) in a background
thread. The controller, the Monitor and the engines put events in one queue;
the GUI reads that queue every POLL_MS milliseconds with after() and only then
touches widgets. Stop sets the controller's stop_event; the form comes back to
the ready state as soon as the run thread ends.

Launch (from the project root):
    python -m gui.main_window            # real engines
    python -m gui.main_window --fake     # FakeExecutor (controller/fake.py), no engines

main.py only needs:
    from gui.main_window import main
    if __name__ == "__main__":
        main()
"""
from __future__ import annotations

import argparse
import importlib
import multiprocessing
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from controller.contracts import ExperimentConfig, RunResult
from controller.experiment_controller import ExperimentController
from gui.configure_screen import ConfigureScreen
from gui.monitor_screen import MonitorScreen
from monitoring.monitor import make_monitor

POLL_MS = 200                 # how often the GUI reads the event queue
POLL_BUDGET_S = 0.08          # at most this long per poll, so the window never freezes
CLOSE_WAIT_S = 15.0           # on closing, wait this long for a running experiment to stop
APP_TITLE = "Parallel K-Means & Monte Carlo Benchmark"

# Window colours: slate gray background with blue highlights.
COLORS = {
    "bg": "#e4e8ee",          # window and panels
    "tab": "#d3d9e2",         # tabs that are not selected
    "field": "#ffffff",       # text boxes and dropdowns
    "text": "#1e2a38",
    "muted": "#5b6878",
    "disabled": "#98a3b0",
    "border": "#b4bfcc",
    "accent": "#2f6db5",      # blue: progress bar, selected tab, check marks
    "accent_dark": "#1f4f8a",
    "accent_light": "#cfdff2",
    "button": "#f1f4f8",
}


def apply_colors(root: tk.Misc) -> None:
    """Gray / blue look for every ttk widget. The 'clam' theme is used because the
    default Windows theme ignores most colour settings."""
    c = COLORS
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        return
    root.configure(background=c["bg"])
    style.configure(".", background=c["bg"], foreground=c["text"], fieldbackground=c["field"],
                    bordercolor=c["border"], lightcolor=c["bg"], darkcolor=c["border"],
                    troughcolor=c["tab"], focuscolor=c["accent"], selectbackground=c["accent"],
                    selectforeground="#ffffff", insertcolor=c["text"])
    style.map(".", foreground=[("disabled", c["disabled"])])
    style.configure("TLabelframe", background=c["bg"], bordercolor=c["border"])
    style.configure("TLabelframe.Label", background=c["bg"], foreground=c["accent_dark"])
    style.configure("TButton", background=c["button"], bordercolor=c["border"],
                    lightcolor=c["button"], darkcolor=c["border"])
    style.map("TButton",
              background=[("disabled", c["bg"]), ("pressed", c["accent_dark"]), ("active", c["accent_light"])],
              foreground=[("disabled", c["disabled"]), ("pressed", "#ffffff")],
              lightcolor=[("pressed", c["accent_dark"]), ("active", c["accent_light"])])
    style.configure("TNotebook", background=c["bg"], bordercolor=c["border"])
    style.configure("TNotebook.Tab", background=c["tab"], foreground=c["muted"], bordercolor=c["border"],
                    lightcolor=c["tab"])
    style.map("TNotebook.Tab", background=[("selected", c["bg"])],
              foreground=[("selected", c["accent_dark"])], lightcolor=[("selected", c["accent"])])
    style.configure("Horizontal.TProgressbar", background=c["accent"], troughcolor=c["tab"],
                    bordercolor=c["border"], lightcolor=c["accent"], darkcolor=c["accent_dark"])
    for name in ("TEntry", "TSpinbox", "TCombobox"):
        style.map(name, fieldbackground=[("disabled", c["bg"]), ("readonly", c["field"])],
                  foreground=[("disabled", c["disabled"])],
                  bordercolor=[("focus", c["accent"])])
    style.map("TCombobox", selectbackground=[("readonly", c["field"])],
              selectforeground=[("readonly", c["text"])])
    for name in ("TCheckbutton", "TRadiobutton"):
        style.configure(name, indicatorforeground=c["accent"], indicatorbackground=c["field"])
        style.map(name, background=[("active", c["bg"])],
                  indicatorbackground=[("disabled", c["bg"]), ("pressed", c["accent_light"])])
    style.configure("Vertical.TScrollbar", background=c["button"], troughcolor=c["bg"],
                    bordercolor=c["border"], arrowcolor=c["muted"])
    root.option_add("*TCombobox*Listbox.background", c["field"])
    root.option_add("*TCombobox*Listbox.foreground", c["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["accent"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")


def build_results_tab(parent: tk.Misc) -> tuple[tk.Widget, Any]:
    """Screen 3 belongs to Member 9 (gui/results_screen.py).

    If that module defines a ResultsScreen widget class it is used (and, if it
    has add_result(result), every finished RunResult is passed to it).
    Otherwise a friendly placeholder is shown. Returns (widget, screen or None)."""
    try:
        module = importlib.import_module("gui.results_screen")
        screen_class = getattr(module, "ResultsScreen", None)
        if isinstance(screen_class, type):
            screen = screen_class(parent)
            return screen, screen
        reason = "gui/results_screen.py has no ResultsScreen class yet."
    except Exception as exc:                      # a broken Results screen must not stop the app
        reason = f"gui/results_screen.py could not be loaded: {exc}"
    frame = ttk.Frame(parent, padding=30)
    ttk.Label(frame, text="Results screen not available yet",
              font=("Segoe UI", 14, "bold")).pack(anchor="w")
    ttk.Label(frame, text="This tab will show the four charts, the history of past "
                          "experiments and the CSV export (Screen 3, Member 9).",
              wraplength=700).pack(anchor="w", pady=(10, 4))
    ttk.Label(frame, text=reason, foreground=COLORS["muted"], wraplength=700).pack(anchor="w")
    return frame, None


class MainWindow:
    def __init__(self, root: tk.Tk | None = None, use_fake: bool = False, fake_delay: float = 0.02):
        self.root = root or tk.Tk()
        self.root.title(APP_TITLE + (" - FakeExecutor" if use_fake else ""))
        apply_colors(self.root)
        self.root.geometry("1000x760")
        self.root.minsize(860, 640)
        self.use_fake, self.fake_delay = use_fake, fake_delay

        self.events: queue.Queue = queue.Queue()
        self.controller = ExperimentController(executor_factory=self._make_executor,
                                               monitor_factory=make_monitor,
                                               event_queue=self.events)
        self.results: list[RunResult] = []
        self._thread: threading.Thread | None = None
        self._executor = None
        self._executor_lock = threading.Lock()
        self._cfg: ExperimentConfig | None = None
        self._kill_pending = False
        self._closing_since: float | None = None

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=6, pady=6)
        self.configure_screen = ConfigureScreen(self.notebook, on_start=self.start,
                                                on_stop=self.stop, on_kill=self.kill_worker)
        self.configure_screen.set_kill_enabled(False)   # from now on the poll loop decides (cluster ready)
        self.monitor_screen = MonitorScreen(self.notebook)
        results_widget, self.results_screen = build_results_tab(self.notebook)
        self.notebook.add(self.configure_screen, text="  Configure & Run  ")
        self.notebook.add(self.monitor_screen, text="  Live Monitor  ")
        self.notebook.add(results_widget, text="  Results  ")
        if use_fake:
            self.configure_screen.set_message("Development mode: every mode runs on FakeExecutor.", error=False)

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(POLL_MS, self._poll)

    # ---------------- executor (called by the controller, in the run thread) ----------------
    def _make_executor(self, cfg=None, monitor=None, stop_event=None):
        if self.use_fake:
            from controller.fake import FakeExecutor
            executor = FakeExecutor(cfg=cfg, monitor=monitor, stop_event=stop_event,
                                    delay=self.fake_delay)
        else:
            from controller import registry
            executor = registry.create_executor(cfg.mode, cfg, monitor, stop_event)
        with self._executor_lock:
            self._executor = executor            # kept so 'Kill a worker' can reach the Dask engine
        return executor

    def _current_executor(self):
        with self._executor_lock:
            return self._executor

    # ---------------- buttons ----------------
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, cfg: ExperimentConfig) -> None:
        if self.is_running():
            self.configure_screen.set_message("An experiment is already running.")
            return
        self._cfg = cfg
        with self._executor_lock:
            self._executor = None
        self._drain_stale_events()
        self.monitor_screen.reset(cfg)
        self.monitor_screen.clear_log()
        self.configure_screen.set_running(True)
        self.configure_screen.set_status(f"Running {cfg.problem} in {cfg.mode} mode...")
        self._thread = threading.Thread(target=self._run_in_background, args=(cfg,),
                                        name="experiment-run", daemon=True)
        self._thread.start()
        self.notebook.select(self.monitor_screen)

    def _run_in_background(self, cfg: ExperimentConfig) -> None:
        """Runs in the background thread: never touches a widget, only the queue."""
        try:
            result = self.controller.run(cfg)
            self.events.put({"kind": "_gui_run_done", "result": result})
        except BaseException as exc:             # report everything, the GUI decides what to show
            self.events.put({"kind": "_gui_run_crashed", "error": f"{type(exc).__name__}: {exc}"})

    def stop(self) -> None:
        if not self.is_running():
            self.configure_screen.set_running(False)
            return
        self.controller.stop()
        self.configure_screen.set_stopping()
        self.configure_screen.set_status("Stopping...")

    def kill_worker(self):
        """Called by the Configure screen in ITS background thread (Dask calls can block).
        Never touches a widget: it returns the killed process id or raises, and the screen
        shows the outcome; the Live Monitor learns about it through the event queue."""
        executor = self._current_executor()
        if not self.is_running() or executor is None or not hasattr(executor, "trigger_failure"):
            raise RuntimeError("'Kill a worker' needs a running distributed (Dask) experiment.")
        self._kill_pending = True
        try:
            pid = executor.trigger_failure()
        except Exception as exc:
            self.events.put({"kind": "_gui_kill_failed", "error": f"{type(exc).__name__}: {exc}"})
            raise
        self.events.put({"kind": "_gui_kill_done", "pid": pid})
        return pid

    # ---------------- the poll loop (GUI thread) ----------------
    def _poll(self) -> None:
        try:
            deadline = time.perf_counter() + POLL_BUDGET_S
            while time.perf_counter() < deadline:
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    break
                self._handle(event)
            self.monitor_screen.tick()
            self._update_kill_button()
            if self._closing_since is not None:
                self._continue_closing()
                return
        except Exception as exc:                  # never let the poll loop die
            try:
                self.monitor_screen.add_log(f"(GUI error while updating: {exc})", "muted")
            except Exception:
                pass
        self.root.after(POLL_MS, self._poll)

    def _handle(self, event: Any) -> None:
        kind = event.get("kind") if isinstance(event, dict) else None
        if kind == "_gui_run_done":
            self._run_finished(event.get("result"))
        elif kind == "_gui_run_crashed":
            self._run_finished(None, crash=event.get("error"))
        elif kind == "_gui_kill_done":
            self._kill_pending = False
            self.monitor_screen.add_log(f"Worker process {event.get('pid')} was killed. Waiting for "
                                        "Dask to detect it and reschedule its tasks...", "failure")
        elif kind == "_gui_kill_failed":
            self._kill_pending = False
            self.monitor_screen.add_log(f"Could not kill a worker: {event.get('error')}", "failure")
        else:
            self.monitor_screen.handle_event(event)

    def _update_kill_button(self) -> None:
        executor = self._current_executor()
        ready = (self.is_running() and not self._kill_pending
                 and self._cfg is not None and self._cfg.mode == "distributed"
                 and not self.controller.stop_event.is_set()
                 and hasattr(executor, "trigger_failure")
                 and getattr(executor, "client", None) is not None)   # cluster already started
        self.configure_screen.set_kill_enabled(ready)

    def _run_finished(self, result: RunResult | None, crash: str | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None
        with self._executor_lock:
            self._executor = None
        self._kill_pending = False
        self.configure_screen.set_running(False)

        error = crash
        stopped = False
        if result is not None:
            self.results.append(result)
            for event in result.events or []:
                if isinstance(event, dict) and event.get("kind") == "experiment_error" and not error:
                    error = str(event.get("error") or "unknown error")
                if isinstance(event, dict) and event.get("kind") == "experiment_stopped":
                    stopped = True
            self._give_to_results_screen(result)

        if error:
            self.configure_screen.set_status("Ready. The last run failed.")
            self.monitor_screen.values["status"].configure(text="Error")
            messagebox.showerror("Experiment failed", error, parent=self.root)
        elif stopped:
            self.configure_screen.set_status("Ready. The last run was stopped.")
        elif result is not None:
            self.configure_screen.set_status(f"Ready. Last run: {result.total_time:.3f} s in total.")
            self.monitor_screen.add_log(_answer_summary(result), "good")

    def _give_to_results_screen(self, result: RunResult) -> None:
        add = getattr(self.results_screen, "add_result", None)
        if callable(add):
            try:
                add(result)
            except Exception as exc:
                self.monitor_screen.add_log(f"(Results screen could not take the result: {exc})", "muted")

    def _drain_stale_events(self) -> None:
        while True:
            try:
                self.events.get_nowait()
            except queue.Empty:
                return

    # ---------------- closing ----------------
    def close(self) -> None:
        if not self.is_running():
            self.root.destroy()
            return
        if not messagebox.askyesno("Experiment running",
                                   "An experiment is still running. Stop it and close?",
                                   parent=self.root):
            return
        self.controller.stop()
        self.configure_screen.set_stopping()
        self.configure_screen.set_status("Stopping before closing...")
        self._closing_since = time.perf_counter()

    def _continue_closing(self) -> None:
        if not self.is_running() or time.perf_counter() - self._closing_since > CLOSE_WAIT_S:
            self.root.destroy()
            return
        self.root.after(POLL_MS, self._poll)

    def run(self) -> None:
        self.root.mainloop()


def _answer_summary(result: RunResult) -> str:
    """One line with the main answer of the last repetition."""
    try:
        reps = (result.answer or {}).get("repetitions") or []
        last = reps[-1] if reps else None
        if not isinstance(last, dict):
            return "Finished."
        answer, quality = last.get("answer") or {}, last.get("quality") or {}
        if result.config.problem == "kmeans":
            return (f"Result: SSE = {quality.get('sse', float('nan')):.6g}, "
                    f"{quality.get('iterations')} iterations, converged = {quality.get('converged')}")
        return (f"Result: mean return = {answer.get('mean_return', float('nan')):.5f}, "
                f"P(loss) = {answer.get('prob_loss', float('nan')):.4f}, "
                f"VaR {answer.get('var_level')} = {answer.get('var', float('nan')):.5f}, "
                f"worst {answer.get('worst_pct')} % avg loss = {answer.get('worst_case_loss', float('nan')):.5f}")
    except Exception:
        return "Finished."


def main(argv: list[str] | None = None) -> int:
    """Entry point for main.py (Member 1)."""
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--fake", action="store_true",
                        help="development mode: run every mode on FakeExecutor")
    parser.add_argument("--fake-delay", type=float, default=0.02,
                        help="max random delay per fake task, seconds")
    args = parser.parse_args(argv)
    MainWindow(use_fake=args.fake, fake_delay=max(0.0, args.fake_delay)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
