"""configure_screen.py - Screen 1 "Configure & Run".

This screen only collects the settings and checks them. It never runs the experiment:
when the user presses Start it builds an ExperimentConfig and calls on_start(cfg); the main
window starts the controller in another thread (so this window never freezes).

    screen = ConfigureScreen(parent, on_start=..., on_stop=..., on_kill=...)
    screen.get_config()          # -> ExperimentConfig, or raises ConfigError with a clear message
    screen.set_running(True)     # lock the inputs while an experiment runs, False when it ends
    screen.set_status("...")     # one line of text under the buttons

Used by gui/main_window.py, which also calls:
    screen.build_config()        # same as get_config()
    screen.set_message(text)     # same as set_status(text, error=True)
    screen.set_stopping()        # Stop was pressed: Stop and Kill are disabled until the run ends
    screen.set_kill_enabled(ok)  # the main window decides when a worker can be killed
                                 # (only once the Dask cluster has really started)

on_kill runs in a background thread (killing a Dask worker waits for the cluster, so it must never
run in the window thread). It may block and may raise; if it returns the process id, the status
line shows it. The screen reports the real outcome ("killed" or the error) when the call ends.
(on_kill_worker= is accepted as another name for on_kill.)

Try it alone (prints the config when you press Start):
    python -m gui.configure_screen

Two run modes (this is the "demo time" rule of the team):
  * Benchmark - the default. task_delay is ALWAYS 0, so the times are real measurements and
    can be used for speedup and efficiency.
  * Demo      - for the live discussion. Every task sleeps `task_delay` seconds so the Live
    Monitor can be watched (and a worker can be killed) before the run ends. Demo runs are
    NOT measurements and must not be used for speedup: every RunResult keeps
    params["task_delay"], so the results code can recognise and skip them. The screen shows an
    estimate of how long the demo will take and asks for confirmation if it is long.

The input boxes of "Problem parameters" are built from each problem's param_spec. Every key of
a spec entry is optional (type, default, label, choices): "choices" gives a read-only dropdown,
type bool gives a checkbox, everything else a text box. "dataset_path" and "task_delay" are
handled by this screen itself (dataset section and run mode), not by the generic panel.

Section 3 holds small helpers without Tk that the PySide6 version (gui_qt/configure_screen.py)
imports, so both screens check the input in the same way.
"""
from __future__ import annotations

import math
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from controller import registry
from controller.contracts import ExperimentConfig

PROBLEM_LABELS = {"kmeans": "K-Means clustering", "montecarlo": "Monte Carlo portfolio risk (VaR)"}
MODE_LABELS = {"sequential": "Sequential (1 process)", "multicore": "Multi-core (multiprocessing)",
               "distributed": "Distributed (Dask LocalCluster)"}
SIZE_LABELS = {"kmeans": "Number of points (generate)", "montecarlo": "Number of simulations"}
FILE_TYPES = {"kmeans": [("Data files", "*.csv *.npy *.txt"), ("All files", "*.*")],
              "montecarlo": [("Portfolio JSON", "*.json"), ("All files", "*.*")]}
PROBLEMS = tuple(PROBLEM_LABELS)                    # problem keys
MODES = tuple(MODE_LABELS.items())                  # (key, label) pairs, also used by gui_qt
SCHEDULING = ("static", "dynamic")
BENCHMARK, DEMO = "benchmark", "demo"
DATASET_KEY = "dataset_path"
HIDDEN_PARAMS = {DATASET_KEY, "task_delay"}         # handled by the dataset section / run mode
DEMO_WARN_SECONDS = 60                              # ask before starting a longer demo
DEFAULT_DEMO_DELAY = 0.3                            # seconds per task
MAX_CHUNKS = 100_000                                # more tasks than this would drown the scheduler

# Range rules of known parameters: name -> (low, high, low_included, high_included).
# Without them a value such as max_iter = 0 passes the screen and crashes inside the algorithm.
# var_level may be written as 0.95 or as 95: Monte Carlo accepts both.
PARAM_RULES = {
    "k": (1, None, True, True),
    "max_iter": (1, None, True, True),
    "dims": (1, None, True, True),
    "true_clusters": (1, None, True, True),
    "n_assets": (3, None, True, True),
    "block_size": (1, None, True, True),
    "tol": (0, None, False, True),
    "var_level": (0, 100, False, False),
    "worst_pct": (0, 100, False, True),
}

# A short demo that finishes in seconds: (dataset size, chunk size, extra parameters).
DEMO_PRESETS = {
    "kmeans": {"size": 20_000, "chunk": 1_000, "delay": 0.3, "params": {"k": 3, "max_iter": 6}},
    "montecarlo": {"size": 200_000, "chunk": 10_000, "delay": 0.5, "params": {}},
}

_TYPES = {"int": int, "float": float, "str": str, "bool": bool,
          "integer": int, "string": str, "boolean": bool}


class ConfigError(ValueError):
    """A setting is wrong. The message is written for the user and shown as it is."""


ValidationError = ConfigError                       # the name used by gui_qt


# =====================================================================
# 1. helpers that do not need a window (easy to test)
# =====================================================================
def default_workers() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def spec_kind(spec: dict):
    """The Python type of a param_spec entry (str if it does not say)."""
    kind = spec.get("type", str)
    return _TYPES.get(kind.strip().lower(), str) if isinstance(kind, str) else kind


def parse_int(text, label, minimum=None) -> int:
    try:
        value = int(str(text).strip().replace(",", "").replace("_", ""))
    except ValueError:
        raise ConfigError(f"{label} must be a whole number.") from None
    if minimum is not None and value < minimum:
        raise ConfigError(f"{label} must be at least {minimum}.")
    return value


def parse_float(text, label, minimum=None) -> float:
    try:
        value = float(str(text).strip())
    except ValueError:
        raise ConfigError(f"{label} must be a number.") from None
    if not math.isfinite(value):
        raise ConfigError(f"{label} must be a finite number.")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{label} must be at least {minimum}.")
    return value


def check_param_range(name: str, label: str, value):
    """Apply PARAM_RULES to a parsed number. Raises ConfigError with a clear message."""
    low, high, low_inc, high_inc = PARAM_RULES.get(name, (None, None, True, True))
    if low is not None and (value < low or (value == low and not low_inc)):
        word = "at least" if low_inc else "greater than"
        raise ConfigError(f"'{label}' must be {word} {low:g}.")
    if high is not None and (value > high or (value == high and not high_inc)):
        word = "at most" if high_inc else "less than"
        raise ConfigError(f"'{label}' must be {word} {high:g}.")
    return value


def convert_param(name: str, spec: dict, raw):
    """Turn what the user typed into the type the spec declares.
    Returns None for 'leave it out' (an empty optional text such as a file path)."""
    label = spec.get("label") or name
    kind, default = spec_kind(spec), spec.get("default")
    if kind is bool:
        return bool(raw)
    text = str(raw).strip()
    choices = spec.get("choices")
    if choices:
        if text not in [str(c) for c in choices]:
            raise ConfigError(f"'{label}' must be one of: {', '.join(str(c) for c in choices)}.")
        return kind(text)
    if text == "":
        if kind is str:
            return None if default is None else default
        if default is None:
            raise ConfigError(f"'{label}' is required.")
        return kind(default)
    if kind is int:
        return check_param_range(name, label, parse_int(text, f"'{label}'"))
    if kind is float:
        return check_param_range(name, label, parse_float(text, f"'{label}'"))
    return text


def estimate_demo_seconds(problem, size, chunk, workers, delay, max_iter, repetitions, mode):
    """An upper bound of the demo duration: the tasks run in rounds of `workers` at a time and
    each task sleeps `delay` seconds. K-Means repeats the tasks once per iteration."""
    tasks = max(1, math.ceil(size / max(1, chunk)))
    parallel = 1 if mode == "sequential" else max(1, workers)
    rounds = math.ceil(tasks / parallel)
    iterations = max(1, max_iter) if problem == "kmeans" else 1
    return rounds * delay * iterations * max(1, repetitions)


def format_duration(seconds: float) -> str:
    if seconds < 1:
        return "under 1 second"
    if seconds < 90:
        return f"about {seconds:.0f} seconds"
    return f"about {seconds / 60:.1f} minutes"


# =====================================================================
# 2. the screen
# =====================================================================
class ConfigureScreen(ttk.Frame):
    def __init__(self, parent, on_start=None, on_stop=None, on_kill=None, on_kill_worker=None):
        super().__init__(parent, padding=10)
        self.on_start, self.on_stop = on_start, on_stop
        self.on_kill = on_kill if on_kill is not None else on_kill_worker
        self.running = False
        self._running_mode = None
        self._kill_busy = False
        self._kill_external = False                 # True once set_kill_enabled() is used
        self._in_demo = False
        self._saved_reps = "3"
        self.param_vars: dict[str, tuple[dict, tk.Variable]] = {}
        self._param_widgets: list = []
        self._inputs: list = []                     # widgets locked while an experiment runs

        v = self
        v.problem_var = tk.StringVar(value=PROBLEMS[0])
        v.mode_var = tk.StringVar(value="multicore")
        v.workers_var = tk.StringVar(value=str(default_workers()))
        v.size_var = tk.StringVar(value="100000")
        v.chunk_var = tk.StringVar(value="5000")
        v.sched_var = tk.StringVar(value="dynamic")
        v.balance_var = tk.BooleanVar(value=False)
        v.uneven_var = tk.BooleanVar(value=False)
        v.reps_var = tk.StringVar(value="3")
        v.seed_var = tk.StringVar(value="42")
        v.source_var = tk.StringVar(value="generate")
        v.path_var = tk.StringVar(value="")
        v.runmode_var = tk.StringVar(value=BENCHMARK)
        v.delay_var = tk.StringVar(value=str(DEFAULT_DEMO_DELAY))
        v.estimate_var = tk.StringVar(value="")
        v.status_var = tk.StringVar(value="Ready.")

        self._build()
        self._rebuild_params()
        for var in (v.size_var, v.chunk_var, v.workers_var, v.reps_var, v.delay_var, v.mode_var):
            var.trace_add("write", self._update_estimate)
        self._update_estimate()

    # ------------------------------------------------------------ layout
    def _build(self):
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

        left = ttk.LabelFrame(self, text="Experiment", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        left.columnconfigure(1, weight=1)
        self.params_frame = ttk.LabelFrame(self, text="Problem parameters", padding=8)
        self.params_frame.grid(row=0, column=1, sticky="nsew")
        self.params_frame.columnconfigure(1, weight=1)

        self._row_labels = {}

        def row(r, text, widget):
            label = ttk.Label(left, text=text)
            label.grid(row=r, column=0, sticky="w", pady=2)
            self._row_labels[r] = label
            widget.grid(row=r, column=1, sticky="ew", pady=2)
            self._inputs.append(widget)
            return widget

        self.problem_label_var = tk.StringVar(value=PROBLEM_LABELS[self.problem_var.get()])
        self.mode_label_var = tk.StringVar(value=MODE_LABELS[self.mode_var.get()])
        self.problem_box = row(0, "Problem", ttk.Combobox(
            left, textvariable=self.problem_label_var, values=list(PROBLEM_LABELS.values()),
            state="readonly", width=34))
        self.problem_box.bind("<<ComboboxSelected>>", lambda _e: self._on_problem_selected())
        self.mode_box = row(1, "Execution mode", ttk.Combobox(
            left, textvariable=self.mode_label_var, values=list(MODE_LABELS.values()),
            state="readonly", width=34))
        self.mode_box.bind("<<ComboboxSelected>>", lambda _e: self._on_mode_selected())
        cores = os.cpu_count() or 1
        self.workers_box = row(2, f"Workers (this machine: {cores})", ttk.Spinbox(
            left, from_=1, to=max(64, cores * 2), textvariable=self.workers_var, width=8))
        row(3, SIZE_LABELS[self.problem_var.get()], ttk.Entry(left, textvariable=self.size_var))
        row(4, "Chunk size", ttk.Entry(left, textvariable=self.chunk_var))
        row(5, "Scheduling", ttk.Combobox(left, textvariable=self.sched_var, values=list(SCHEDULING),
                                          state="readonly"))
        self.balance_box = ttk.Checkbutton(left, text="Load balancing (split big chunks)",
                                           variable=self.balance_var)
        self.balance_box.grid(row=6, column=0, columnspan=2, sticky="w")
        self.uneven_box = ttk.Checkbutton(left, text="Uneven chunks (a few chunks 5-10x larger, study 6.2)",
                                          variable=self.uneven_var)
        self.uneven_box.grid(row=7, column=0, columnspan=2, sticky="w")
        self._inputs += [self.balance_box, self.uneven_box]
        self.reps_box = row(8, "Repetitions", ttk.Spinbox(left, from_=1, to=50,
                                                         textvariable=self.reps_var, width=8))
        row(9, "Random seed", ttk.Entry(left, textvariable=self.seed_var))

        # dataset: generate or load a file
        data = ttk.LabelFrame(left, text="Dataset", padding=6)
        data.grid(row=10, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        data.columnconfigure(1, weight=1)
        gen = ttk.Radiobutton(data, text="Generate it", value="generate", variable=self.source_var,
                              command=self._on_source_change)
        gen.grid(row=0, column=0, sticky="w")
        load = ttk.Radiobutton(data, text="Load a file", value="file", variable=self.source_var,
                               command=self._on_source_change)
        load.grid(row=1, column=0, sticky="w")
        self.path_entry = ttk.Entry(data, textvariable=self.path_var)
        self.path_entry.grid(row=1, column=1, sticky="ew", padx=4)
        self.browse_btn = ttk.Button(data, text="Browse...", command=self._browse)
        self.browse_btn.grid(row=1, column=2)
        self._inputs += [gen, load]

        # run mode
        mode = ttk.LabelFrame(self, text="Run mode", padding=8)
        mode.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        mode.columnconfigure(3, weight=1)
        bench = ttk.Radiobutton(mode, text="Benchmark (real measurement, no delay)", value=BENCHMARK,
                                variable=self.runmode_var, command=self._on_runmode_change)
        bench.grid(row=0, column=0, columnspan=2, sticky="w")
        demo = ttk.Radiobutton(mode, text="Demo (slow motion, for the live discussion)", value=DEMO,
                               variable=self.runmode_var, command=self._on_runmode_change)
        demo.grid(row=1, column=0, columnspan=2, sticky="w")
        self.delay_label = ttk.Label(mode, text="Delay per task (seconds)")
        self.delay_label.grid(row=2, column=0, sticky="w", padx=(22, 4))
        self.delay_entry = ttk.Entry(mode, textvariable=self.delay_var, width=8)
        self.delay_entry.grid(row=2, column=1, sticky="w")
        self.preset_btn = ttk.Button(mode, text="Short demo preset", command=self.apply_demo_preset)
        self.preset_btn.grid(row=2, column=2, padx=8)
        self.note_label = ttk.Label(mode, textvariable=self.estimate_var, wraplength=700,
                                    justify="left", foreground="#5b6878")
        self.note_label.grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self._inputs += [bench, demo, self.delay_entry, self.preset_btn]

        # buttons and status
        buttons = ttk.Frame(self)
        buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.start_btn = ttk.Button(buttons, text="Start", command=self._start_clicked)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(buttons, text="Stop", command=self._stop_clicked, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        self.kill_btn = ttk.Button(buttons, text="Kill a worker", command=self._kill_clicked,
                                   state="disabled")
        self.kill_btn.pack(side="left")
        self.status_label = ttk.Label(self, textvariable=self.status_var, wraplength=800)
        self.status_label.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))

    # ------------------------------------------------------------ dropdown handlers
    @staticmethod
    def _key_for(labels: dict, label: str, fallback: str) -> str:
        return next((key for key, text in labels.items() if text == label), fallback)

    def _on_problem_selected(self):
        self.problem_var.set(self._key_for(PROBLEM_LABELS, self.problem_label_var.get(),
                                           self.problem_var.get()))
        self._rebuild_params()

    def _on_mode_selected(self):
        self.mode_var.set(self._key_for(MODE_LABELS, self.mode_label_var.get(), self.mode_var.get()))
        self._on_mode_change()

    # ------------------------------------------------------------ problem parameters panel
    def _param_spec(self) -> dict:
        try:
            return dict(getattr(registry.get_problem(self.problem_var.get()), "param_spec", {}) or {})
        except Exception as exc:                    # the plugin could not be loaded
            self.set_status(f"Cannot load the problem: {exc}", error=True)
            return {}

    def _rebuild_params(self):
        """Build one input per param_spec entry. Called again when the problem changes."""
        problem = self.problem_var.get()
        self.problem_label_var.set(PROBLEM_LABELS.get(problem, problem))
        self._row_labels[3].configure(text=SIZE_LABELS.get(problem, "Dataset size"))
        for widget in self.params_frame.winfo_children():
            widget.destroy()
        self.param_vars.clear()
        self._param_widgets.clear()
        r = 0
        for name, spec in self._param_spec().items():
            if name in HIDDEN_PARAMS:
                continue
            spec = spec if isinstance(spec, dict) else {}
            label, default, kind = spec.get("label") or name, spec.get("default"), spec_kind(spec)
            ttk.Label(self.params_frame, text=label, wraplength=250, justify="left").grid(
                row=r, column=0, sticky="w", pady=2, padx=(0, 6))
            choices = spec.get("choices")
            if choices:
                var = tk.StringVar(value=str(default if default in choices else choices[0]))
                widget = ttk.Combobox(self.params_frame, textvariable=var, state="readonly",
                                      values=[str(c) for c in choices], width=18)
            elif kind is bool:
                var = tk.BooleanVar(value=bool(default))
                widget = ttk.Checkbutton(self.params_frame, variable=var)
            else:
                var = tk.StringVar(value="" if default is None else str(default))
                widget = ttk.Entry(self.params_frame, textvariable=var, width=22)
            widget.grid(row=r, column=1, sticky="w", pady=2)
            var.trace_add("write", self._update_estimate)
            self.param_vars[name] = (spec, var)
            self._param_widgets.append(widget)
            r += 1
        if r == 0:
            ttk.Label(self.params_frame, text="This problem has no extra parameters.").grid(row=0, column=0)
        self._set_locked(self.running)
        self._refresh_states()                      # _set_locked unlocks everything: put the rules back

    # ------------------------------------------------------------ reacting to the user
    def _refresh_states(self):
        """Grey out what the current choices make useless (after any lock / unlock)."""
        self._on_source_change()
        self._on_runmode_change()
        self._on_mode_change()

    def _on_mode_change(self):
        self.mode_label_var.set(MODE_LABELS.get(self.mode_var.get(), self.mode_var.get()))
        sequential = self.mode_var.get() == "sequential"
        self.workers_box.state(["disabled"] if sequential or self.running else ["!disabled"])
        self._update_estimate()

    def _on_source_change(self):
        use_file = self.source_var.get() == "file"
        state = "normal" if use_file and not self.running else "disabled"
        self.path_entry.configure(state=state)
        self.browse_btn.configure(state=state)

    def _on_runmode_change(self):
        demo = self.runmode_var.get() == DEMO
        self.delay_entry.state(["!disabled"] if demo and not self.running else ["disabled"])
        self.delay_label.configure(foreground="" if demo else "#98a3b0")
        if demo and not self._in_demo:
            self._saved_reps = self.reps_var.get()
            self.reps_var.set("1")                  # a demo is not a measurement
        elif not demo and self._in_demo:
            self.reps_var.set(self._saved_reps)     # back to the repetitions the user had
        self._in_demo = demo
        self.reps_box.state(["disabled"] if demo or self.running else ["!disabled"])
        self._update_estimate()

    def _browse(self):
        path = filedialog.askopenfilename(
            parent=self, title="Choose the dataset file",
            filetypes=FILE_TYPES.get(self.problem_var.get(), [("All files", "*.*")]))
        if path:
            self.path_var.set(path)

    def apply_demo_preset(self):
        """Small sizes and a short delay, so the demo ends in a few seconds."""
        preset = DEMO_PRESETS.get(self.problem_var.get())
        if not preset:
            return
        self.runmode_var.set(DEMO)
        self.size_var.set(str(preset["size"]))
        self.chunk_var.set(str(preset["chunk"]))
        self.delay_var.set(str(preset["delay"]))
        self.source_var.set("generate")
        for name, value in preset["params"].items():
            if name in self.param_vars:
                self.param_vars[name][1].set(str(value))
        self._refresh_states()
        self.set_status("Short demo preset applied.")

    # ------------------------------------------------------------ the demo time estimate
    def _demo_estimate(self):
        """Seconds the demo will take at most, or None if the inputs are not valid yet."""
        try:
            mode = self.mode_var.get()
            mode_iter = self.param_vars.get("max_iter")
            max_iter = parse_int(mode_iter[1].get(), "max_iter", 1) if mode_iter else 1
            workers = 1 if mode == "sequential" else parse_int(self.workers_var.get(), "workers", 1)
            return estimate_demo_seconds(
                self.problem_var.get(), parse_int(self.size_var.get(), "size", 1),
                parse_int(self.chunk_var.get(), "chunk", 1), workers,
                parse_float(self.delay_var.get(), "delay", 0), max_iter,
                parse_int(self.reps_var.get(), "repetitions", 1), mode)
        except ConfigError:
            return None

    def _update_estimate(self, *_):
        if self.runmode_var.get() != DEMO:
            self.estimate_var.set("Benchmark mode: task_delay is 0, so the times are real measurements "
                                  "and can be used for speedup and efficiency.")
            self.note_label.configure(foreground="#5b6878")
            return
        seconds = self._demo_estimate()
        if seconds is None:
            self.estimate_var.set("Demo mode: fill in valid numbers to see the estimated time.")
            self.note_label.configure(foreground="#5b6878")
            return
        text = (f"Demo mode: every task waits for the delay, so this run is NOT a measurement "
                f"(do not use it for speedup). Estimated time: {format_duration(seconds)} at most.")
        long_demo = seconds > DEMO_WARN_SECONDS
        if long_demo:
            text += "  That is long for a live discussion: use fewer iterations, bigger chunks or a shorter delay."
        self.estimate_var.set(text)
        self.note_label.configure(foreground="#b4580f" if long_demo else "#5b6878")

    # ------------------------------------------------------------ reading the form
    def get_config(self) -> ExperimentConfig:
        """Check every input and build the ExperimentConfig. Raises ConfigError."""
        problem, mode = self.problem_var.get(), self.mode_var.get()
        workers = 1 if mode == "sequential" else parse_int(self.workers_var.get(), "Workers", 1)
        size = parse_int(self.size_var.get(), "Dataset size", 1)
        chunk = parse_int(self.chunk_var.get(), "Chunk size", 1)
        seed = parse_int(self.seed_var.get(), "Random seed", 0)
        demo = self.runmode_var.get() == DEMO
        repetitions = 1 if demo else parse_int(self.reps_var.get(), "Repetitions", 1)

        params = {}
        for name, (spec, var) in self.param_vars.items():
            value = convert_param(name, spec, var.get())
            if value is not None:
                params[name] = value

        if self.source_var.get() == "file":
            path = self.path_var.get().strip()
            if not path:
                raise ConfigError("Choose a dataset file, or select 'Generate it'.")
            if not os.path.isfile(path):
                raise ConfigError(f"The dataset file does not exist: {path}")
            if os.path.getsize(path) == 0:
                raise ConfigError("The dataset file is empty.")
            params[DATASET_KEY] = path
        else:
            params[DATASET_KEY] = None

        using_file = bool(params.get(DATASET_KEY))
        if not (problem == "kmeans" and using_file):          # with a file the size is unknown here
            chunks = math.ceil(size / chunk)
            if chunks > MAX_CHUNKS:
                raise ConfigError(f"{chunks:,} chunks is too many (the limit is {MAX_CHUNKS:,}). "
                                  "Increase the chunk size.")

        # The rule that protects the measurements: only a Demo run can have a delay.
        params["task_delay"] = parse_float(self.delay_var.get(), "Delay per task", 0) if demo else 0.0

        try:
            return ExperimentConfig(problem=problem, mode=mode, n_workers=workers, chunk_size=chunk,
                                    scheduling=self.sched_var.get(), load_balancing=self.balance_var.get(),
                                    uneven_chunks=self.uneven_var.get(), repetitions=repetitions,
                                    seed=seed, dataset_size=size, params=params)
        except (ValueError, TypeError) as exc:
            raise ConfigError(str(exc)) from None

    build_config = get_config                       # the name used by gui/main_window.py

    # ------------------------------------------------------------ buttons
    def _start_clicked(self):
        if self.running:
            return
        try:
            cfg = self.get_config()
        except ConfigError as exc:
            self.set_status(str(exc), error=True)
            messagebox.showerror("Check the settings", str(exc), parent=self)
            return
        if cfg.params.get("task_delay", 0) > 0:
            seconds = self._demo_estimate()
            if seconds is not None and seconds > DEMO_WARN_SECONDS and not messagebox.askyesno(
                    "Long demo", f"This demo may take {format_duration(seconds)}.\n"
                                 "Start it anyway?", parent=self):
                return
        try:
            if self.on_start is not None:
                self.on_start(cfg)
        except Exception as exc:                    # the callback could not start the run
            self.set_status(f"Could not start: {exc}", error=True)
            messagebox.showerror("Could not start", str(exc), parent=self)
            return
        self.set_running(True, mode=cfg.mode)
        text = (f"Running {cfg.problem} in {cfg.mode} mode"
                f"{' (demo)' if cfg.params.get('task_delay', 0) > 0 else ''}...")
        if cfg.chunk_size >= cfg.dataset_size and not cfg.params.get(DATASET_KEY):
            text += "  Note: the chunk is as large as the dataset, so there is only one task."
        self.set_status(text)

    def _stop_clicked(self):
        self.set_stopping()
        self.set_status("Stopping after the current task...")
        if self.on_stop is not None:
            self.on_stop()

    def _kill_clicked(self):
        if self.on_kill is None or self._kill_busy:
            return
        self._kill_busy = True
        self.kill_btn.configure(state="disabled")
        self.set_status("Killing a worker...")
        outcome: queue.Queue = queue.Queue()

        def work():                                 # never touches Tk: only puts the result in the queue
            try:
                outcome.put(("ok", self.on_kill()))
            except Exception as exc:
                outcome.put(("error", exc))

        threading.Thread(target=work, daemon=True, name="kill-worker").start()
        self.after(100, self._poll_kill, outcome)

    def _poll_kill(self, outcome: queue.Queue):
        try:
            try:
                kind, value = outcome.get_nowait()
            except queue.Empty:
                self.after(100, self._poll_kill, outcome)
                return
            self._kill_busy = False
            if kind == "ok":
                pid = f" (process {value})" if isinstance(value, int) else ""
                self.set_status(f"A worker was killed{pid}. Watch the Live Monitor for the rescheduling.")
            else:
                self.set_status(f"Could not kill a worker: {value}", error=True)
            if not self._kill_external:             # otherwise the main window re-enables it
                can_kill = self.running and self._running_mode == "distributed"
                self.kill_btn.configure(state="normal" if can_kill else "disabled")
        except tk.TclError:                         # the window was closed meanwhile
            self._kill_busy = False

    # ------------------------------------------------------------ state
    def _set_locked(self, locked: bool):
        for widget in self._inputs + self._param_widgets:
            try:
                if isinstance(widget, ttk.Combobox):
                    widget.configure(state="disabled" if locked else "readonly")
                else:
                    widget.state(["disabled"] if locked else ["!disabled"])
            except tk.TclError:
                pass

    def set_running(self, running: bool, mode: str | None = None):
        """Lock the inputs while an experiment runs; unlock them when it ends."""
        self.running = running
        if mode is not None or not running:
            self._running_mode = mode if running else None
        self._set_locked(running)
        self._refresh_states()
        self.start_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")
        can_kill = (running and self._running_mode == "distributed" and not self._kill_busy
                    and not self._kill_external)
        self.kill_btn.configure(state="normal" if can_kill else "disabled")

    def set_stopping(self):
        """Stop was pressed: nothing more can be pressed until the run really ends."""
        self.stop_btn.configure(state="disabled")
        self.kill_btn.configure(state="disabled")

    def set_kill_enabled(self, enabled: bool):
        """Called by the main window, which knows when the Dask cluster is ready."""
        self._kill_external = True
        ok = enabled and self.running and not self._kill_busy
        self.kill_btn.configure(state="normal" if ok else "disabled")

    def set_status(self, text: str, error: bool = False):
        self.status_var.set(text)
        self.status_label.configure(foreground="#b42318" if error else "")

    def set_message(self, text: str, error: bool = True):
        self.set_status(text, error=error)


# =====================================================================
# 3. helpers shared with the PySide6 version (gui_qt/configure_screen.py)
# =====================================================================
def available_problems() -> list[tuple[str, str]]:
    """Problems known to controller/registry.py, with readable names."""
    try:
        known = set(registry.PROBLEM_MODULES)
    except Exception:
        known = set(PROBLEM_LABELS)
    pairs = list(PROBLEM_LABELS.items())
    return [(key, label) for key, label in pairs if key in known] or pairs


def load_param_spec(problem: str) -> dict[str, dict]:
    """The problem's param_spec from the registry ({} if it cannot be loaded)."""
    spec = getattr(registry.get_problem(problem), "param_spec", None)
    if not isinstance(spec, dict):
        return {}
    return {str(name): (entry if isinstance(entry, dict) else {}) for name, entry in spec.items()}


def spec_type(entry: dict) -> type | None:
    """The declared type as a Python type, or None if missing/unknown."""
    declared = entry.get("type") if isinstance(entry, dict) else None
    if isinstance(declared, str):
        declared = _TYPES.get(declared.strip().lower())
    return declared if declared in (int, float, str, bool) else None


def spec_label(name: str, entry: dict) -> str:
    label = entry.get("label") if isinstance(entry, dict) else None
    return str(label) if label not in (None, "") else str(name)


def spec_choices(entry: dict) -> list | None:
    choices = entry.get("choices") if isinstance(entry, dict) else None
    if isinstance(choices, (list, tuple)) and len(choices) > 0:
        return list(choices)
    return None


def field_kind(entry: dict) -> str:
    """'choice', 'bool' or 'text' (int/float/str/unknown are all text boxes)."""
    if spec_choices(entry):
        return "choice"
    return "bool" if spec_type(entry) is bool else "text"


def default_text(entry: dict) -> str:
    """What a text box shows at first (None -> empty)."""
    default = entry.get("default") if isinstance(entry, dict) else None
    return "" if default is None else str(default)


def convert_text(name: str, entry: dict, raw: Any) -> Any:
    """Convert the text of a box to the declared type (with PARAM_RULES), or raise ConfigError."""
    label = spec_label(name, entry)
    text = "" if raw is None else str(raw).strip()
    kind = spec_type(entry)
    default = entry.get("default") if isinstance(entry, dict) else None
    if text == "":
        if default is None:
            return None                               # e.g. dataset_path: empty = generate
        if kind in (str, None):
            return ""
        raise ConfigError(f"'{label}' is empty: enter a number.")
    if kind is int:
        try:
            value = int(text)
        except ValueError:
            raise ConfigError(f"'{label}' must be a whole number (got '{text}').") from None
        return check_param_range(name, label, value)
    if kind is float:
        try:
            value = float(text)
        except ValueError:
            raise ConfigError(f"'{label}' must be a number (got '{text}').") from None
        if math.isnan(value) or math.isinf(value):
            raise ConfigError(f"'{label}' must be a finite number.")
        return check_param_range(name, label, value)
    if kind is bool:
        lowered = text.lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
        raise ConfigError(f"'{label}' must be true or false.")
    return text                                       # str or unknown type


def choice_default_index(entry: dict) -> int:
    """Index of the default in the choices (0 if the default is not one of them)."""
    choices = spec_choices(entry) or []
    default = entry.get("default") if isinstance(entry, dict) else None
    for i, choice in enumerate(choices):
        if choice == default or str(choice) == str(default):
            return i
    return 0


def parse_positive_int(label: str, raw: Any, minimum: int = 1) -> int:
    """Core fields (workers, chunk size, ...): whole number >= minimum."""
    text = "" if raw is None else str(raw).strip()
    if text == "":
        raise ConfigError(f"'{label}' is empty.")
    try:
        value = int(text)
    except ValueError:
        raise ConfigError(f"'{label}' must be a whole number (got '{text}').") from None
    if value < minimum:
        raise ConfigError(f"'{label}' must be at least {minimum} (got {value}).")
    return value


if __name__ == "__main__":                          # quick manual test of this screen alone
    root = tk.Tk()
    root.title("Configure & Run (test)")

    def show(cfg):
        print(cfg)

    screen = ConfigureScreen(root, on_start=show, on_stop=lambda: screen.set_running(False),
                             on_kill=lambda: print("kill a worker"))
    screen.pack(fill="both", expand=True)
    root.mainloop()
