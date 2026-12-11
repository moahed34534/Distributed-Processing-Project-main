from __future__ import annotations

import threading
import traceback
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from controller.contracts import RunResult
from results.charts import (chart_chunk_size, chart_execution_time,
                            chart_speedup_efficiency, chart_worker_timeline)
from results.export_csv import export_runs_csv, run_rows
from results.store import ResultsStore, status_of

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORY_PATH = PROJECT_ROOT / "results" / "exports" / "history.jsonl"

CHART_CHOICES = ("1. Execution time", "2. Speedup & efficiency",
                 "3. Chunk size", "4. Worker timeline")
PROBLEM_CHOICES = ("All", "kmeans", "montecarlo")
COLUMNS = ("run", "problem", "mode", "workers", "chunk", "time", "speedup", "status")
HEADINGS = {"run": "#", "problem": "Problem", "mode": "Mode", "workers": "Workers",
            "chunk": "Chunk", "time": "Time (s)", "speedup": "Speedup", "status": "Status"}
WIDTHS = {"run": 45, "problem": 110, "mode": 110, "workers": 80, "chunk": 80,
          "time": 90, "speedup": 85, "status": 75}


class ResultsScreen(ttk.Frame):

    def __init__(self, parent: tk.Misc):
        super().__init__(parent, padding=6)
        self.results: list[RunResult] = []
        self.rows: list[dict[str, Any]] = []
        self.selected: int | None = None
        self.canvas = None
        self.toolbar = None
        self._redraw_queued = False
        self._exporting = False

        try:
            self.store = ResultsStore(HISTORY_PATH)
            self.results = self.store.all()
        except Exception:
            self.store = ResultsStore(None)
            self.results = []
            self._note("The saved history could not be read; starting with an empty list.")

        self._build_widgets()
        self._refresh_table()
        if self.results:
            self._select_row(len(self.results) - 1)
        else:
            self._queue_redraw()

    def _build_widgets(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=3)
        self.rowconfigure(2, weight=1)

        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(bar, text="Problem:").pack(side="left")
        self.problem_var = tk.StringVar(value=PROBLEM_CHOICES[0])
        problem_box = ttk.Combobox(bar, textvariable=self.problem_var, values=PROBLEM_CHOICES,
                                   state="readonly", width=11)
        problem_box.pack(side="left", padx=(4, 12))
        problem_box.bind("<<ComboboxSelected>>", lambda _event: self._on_filter_change())

        ttk.Label(bar, text="Chart:").pack(side="left")
        self.chart_var = tk.StringVar(value=CHART_CHOICES[0])
        chart_box = ttk.Combobox(bar, textvariable=self.chart_var, values=CHART_CHOICES,
                                 state="readonly", width=22)
        chart_box.pack(side="left", padx=(4, 12))
        chart_box.bind("<<ComboboxSelected>>", lambda _event: self._queue_redraw())

        ttk.Button(bar, text="Refresh", command=self._queue_redraw).pack(side="left")
        ttk.Button(bar, text="Export CSV...", command=self._export_csv).pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="PDF report...", command=self._export_pdf).pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="Clear history", command=self._clear).pack(side="right")

        left = ttk.LabelFrame(self, text="History of past experiments", padding=4)
        left.grid(row=2, column=0, sticky="nsew", pady=(6, 0))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(left, columns=COLUMNS, show="headings", selectmode="browse",
                                 height=8)
        for column in COLUMNS:
            self.tree.heading(column, text=HEADINGS[column])
            self.tree.column(column, width=WIDTHS[column], anchor="center",
                             stretch=(column == "mode"))
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        right = ttk.LabelFrame(self, text="Charts", padding=4)
        right.grid(row=1, column=0, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        self.caption = ttk.Label(right, text="", foreground="#5b6878")
        self.caption.grid(row=0, column=0, sticky="w", pady=(0, 2))
        self.chart_frame = ttk.Frame(right)
        self.chart_frame.grid(row=1, column=0, sticky="nsew")
        self.chart_frame.rowconfigure(0, weight=1)
        self.chart_frame.columnconfigure(0, weight=1)

        self.status = ttk.Label(self, text="Ready.", foreground="#5b6878")
        self.status.grid(row=3, column=0, sticky="w", pady=(6, 0))

    def add_result(self, result: RunResult) -> None:
        self.results.append(result)
        try:
            self.store.add(result)
        except Exception as exc:
            self._note(f"The run could not be saved to the history file: {exc}")
        self._refresh_table()
        self._select_row(len(self.results) - 1)
        self._note(f"Run {len(self.results)} added: {result.config.problem}, "
                   f"{result.config.mode}, {result.total_time:.3f} s in total.")

    def _visible_indices(self) -> list[int]:
        chosen = self.problem_var.get()
        if chosen == "All":
            return list(range(len(self.results)))
        return [i for i, r in enumerate(self.results) if r.config.problem == chosen]

    def _refresh_table(self) -> None:
        try:
            self.rows = run_rows(self.results)
        except Exception:
            self.rows = [{} for _ in self.results]
        self.tree.delete(*self.tree.get_children())
        for index in self._visible_indices():
            row = self.rows[index] if index < len(self.rows) else {}
            self.tree.insert("", "end", iid=str(index), values=(
                index + 1,
                row.get("problem", ""),
                row.get("mode", ""),
                row.get("workers", ""),
                row.get("chunk_size", ""),
                _fmt(row.get("algorithm_time_s"), 3),
                _fmt(row.get("speedup"), 2),
                row.get("status", ""),
            ))

    def _select_row(self, index: int) -> None:
        if index < 0 or index >= len(self.results):
            return
        self.selected = index
        iid = str(index)
        if self.tree.exists(iid):
            self.tree.selection_set(iid)
            self.tree.see(iid)
        self._queue_redraw()

    def _on_tree_select(self, _event=None) -> None:
        selection = self.tree.selection()
        if selection:
            try:
                self.selected = int(selection[0])
            except ValueError:
                self.selected = None
            self._queue_redraw()

    def _on_filter_change(self) -> None:
        self._refresh_table()
        self._queue_redraw()

    def _problem_for_charts(self) -> str | None:
        chosen = self.problem_var.get()
        return None if chosen == "All" else chosen

    def _make_figure(self):
        choice = self.chart_var.get()
        problem = self._problem_for_charts()
        if choice.startswith("1"):
            figure = chart_execution_time(self.results, problem)
            return figure, "mean algorithm time per dataset size, one bar per mode"
        if choice.startswith("2"):
            figure = chart_speedup_efficiency(self.results, problem)
            return figure, "speedup S(n) = T(1)/T(n) and efficiency S(n)/n, ideal lines in green"
        if choice.startswith("3"):
            figure = chart_chunk_size(self.results, problem)
            return figure, "total time against the chunk size, logarithmic x axis"
        index = self.selected
        if index is None and self.results:
            index = len(self.results) - 1
        if index is None:
            return chart_worker_timeline(RunResult()), "no run selected yet"
        figure = chart_worker_timeline(self.results[index])
        return figure, f"run {index + 1}: one row per worker, one bar per task"

    def _queue_redraw(self) -> None:
        if self._redraw_queued:
            return
        self._redraw_queued = True
        try:
            self.after_idle(self._redraw)
        except tk.TclError:
            self._redraw_queued = False

    def _redraw(self) -> None:
        self._redraw_queued = False
        try:
            figure, caption = self._make_figure()
        except Exception as exc:
            self._note(f"The chart could not be drawn: {type(exc).__name__}: {exc}")
            return
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
            for child in self.chart_frame.winfo_children():
                child.destroy()
            self.canvas = FigureCanvasTkAgg(figure, master=self.chart_frame)
            self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
            self.toolbar = NavigationToolbar2Tk(self.canvas, self.chart_frame, pack_toolbar=False)
            self.toolbar.grid(row=1, column=0, sticky="ew")
            self.canvas.draw_idle()
            title = _figure_title(figure)
            self.caption.configure(text=f"{title}   -   {caption}" if title else caption)
        except Exception as exc:
            self._note(f"Matplotlib could not draw the chart: {type(exc).__name__}: {exc}")

    def _export_csv(self) -> None:
        if not self.results:
            self._note("There is nothing to export yet.")
            return
        path = filedialog.asksaveasfilename(
            parent=self, title="Save all runs as CSV", defaultextension=".csv",
            initialfile="runs.csv", filetypes=[("CSV file", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            count = export_runs_csv(self.results, path)
        except Exception as exc:
            self._note(f"The CSV could not be written: {type(exc).__name__}: {exc}")
            messagebox.showerror("Export failed", str(exc), parent=self)
            return
        self._note(f"{count} row(s) written to {path}")

    def _export_pdf(self) -> None:
        if not self.results:
            self._note("There is nothing to export yet.")
            return
        if self._exporting:
            self._note("A PDF report is already being written.")
            return
        path = filedialog.asksaveasfilename(
            parent=self, title="Save the PDF report", defaultextension=".pdf",
            initialfile="report.pdf", filetypes=[("PDF file", "*.pdf"), ("All files", "*.*")])
        if not path:
            return
        self._exporting = True
        self._note("Writing the PDF report...")
        results = list(self.results)
        index = self.selected if self.selected is not None else len(results) - 1

        def worker() -> None:
            try:
                from results.pdf_report import write_pdf_report
                written = write_pdf_report(results, path, problem=self._problem_for_charts(),
                                           timeline_result=results[index])
                message = f"PDF report written to {written}"
            except Exception as exc:
                message = f"The PDF report failed: {type(exc).__name__}: {exc}"
                traceback.print_exc()
            self.after(0, lambda: self._pdf_done(message))

        threading.Thread(target=worker, name="pdf-report", daemon=True).start()

    def _pdf_done(self, message: str) -> None:
        self._exporting = False
        self._note(message)

    def _clear(self) -> None:
        if not self.results:
            return
        if not messagebox.askyesno("Clear history",
                                   "Remove every saved run from the list and from the history file?",
                                   parent=self):
            return
        try:
            self.store.clear(delete_file=True)
        except Exception as exc:
            self._note(f"The history file could not be deleted: {exc}")
        self.results = []
        self.rows = []
        self.selected = None
        self._refresh_table()
        self._queue_redraw()
        self._note("History cleared.")

    def _note(self, message: str) -> None:
        try:
            self.status.configure(text=message)
        except tk.TclError:
            pass


def _figure_title(figure) -> str:
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is not None and suptitle.get_text():
        return suptitle.get_text()
    for axis in figure.axes:
        if axis.get_title():
            return axis.get_title()
    return ""


def _fmt(value: Any, digits: int) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return "-" if value is None else str(value)
