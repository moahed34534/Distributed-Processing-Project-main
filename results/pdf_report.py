from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from controller.contracts import RunResult
from results.charts import (PROBLEM_LABELS, chart_chunk_size, chart_execution_time,
                            chart_speedup_efficiency, chart_worker_timeline)
from results.store import status_of

PROJECT_TITLE = "Distributed Processing: K-Means and Monte Carlo in three execution modes"
PAGE_PORTRAIT = (8.27, 11.69)
PAGE_LANDSCAPE = (11.69, 8.27)
CHART_SIZE = (10.6, 7.0)
TABLE_COLUMNS = ("problem", "mode", "size", "k", "workers", "chunk_size", "time_mean",
                 "speedup", "efficiency", "peak_ram_mb_max", "errors")
TABLE_HEADERS = ("Problem", "Mode", "Size", "K", "Workers", "Chunk", "Time (s)",
                 "Speedup", "Efficiency", "Peak RAM (MB)", "Errors")
ROWS_PER_TABLE_PAGE = 20


def _text_page(title: str, body: str, subtitle: str = "") -> Figure:
    fig = Figure(figsize=PAGE_PORTRAIT)
    fig.text(0.09, 0.92, title, fontsize=17, weight="bold")
    if subtitle:
        fig.text(0.09, 0.885, subtitle, fontsize=10, color="#5b6878")
    fig.text(0.09, 0.845, body, fontsize=9, family="monospace", va="top", linespacing=1.7)
    return fig


def _title_page(results: list[RunResult], team: Sequence[str] | None) -> Figure:
    fig = Figure(figsize=PAGE_PORTRAIT)
    fig.text(0.09, 0.80, PROJECT_TITLE, fontsize=20, weight="bold", wrap=True)
    fig.text(0.09, 0.72, "Performance report generated from the application's results history",
             fontsize=11, color="#5b6878")
    lines = [
        f"Date              {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Runs in the file  {len(results)}",
        f"Successful runs   {sum(1 for r in results if status_of(r) == 'ok')}",
        "Problems          K-Means clustering, Monte Carlo portfolio risk",
        "Modes             sequential, multi-core (multiprocessing), distributed (Dask)",
    ]
    if team:
        lines.append("")
        lines.append("Team")
        lines += [f"  {name}" for name in team]
    fig.text(0.09, 0.64, "\n".join(lines), fontsize=10, family="monospace", va="top", linespacing=1.8)
    return fig


def _machine_page() -> Figure:
    try:
        from benchmark.machine_info import format_machine_info
        body = format_machine_info()
    except Exception as exc:
        body = f"(machine information could not be collected: {exc})"
    return _text_page("Machine and software", body,
                      "Report section 4: the machine used for the measurements")


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def _table_pages(rows: Sequence[dict], title: str) -> list[Figure]:
    pages = []
    chunks = [rows[i:i + ROWS_PER_TABLE_PAGE] for i in range(0, len(rows), ROWS_PER_TABLE_PAGE)]
    for number, chunk in enumerate(chunks or [[]], start=1):
        fig = Figure(figsize=PAGE_LANDSCAPE)
        suffix = f" ({number}/{len(chunks)})" if len(chunks) > 1 else ""
        fig.text(0.06, 0.93, title + suffix, fontsize=15, weight="bold")
        ax = fig.add_axes((0.04, 0.08, 0.92, 0.78))
        ax.axis("off")
        if not chunk:
            ax.text(0.5, 0.5, "No results yet.", ha="center", va="center", color="#5b6878")
            pages.append(fig)
            continue
        cells = [[_cell(row.get(column)) for column in TABLE_COLUMNS] for row in chunk]
        table = ax.table(cellText=cells, colLabels=list(TABLE_HEADERS), loc="upper center",
                         cellLoc="center", colLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1.0, 1.35)
        for (row_index, _), cell in table.get_celld().items():
            if row_index == 0:
                cell.set_facecolor("#cfdff2")
                cell.set_text_props(weight="bold")
        fig.text(0.06, 0.03, "time = algorithm time (seconds); speedup and efficiency are "
                             "against the sequential run with the same problem, size and K",
                 fontsize=8, color="#5b6878")
        pages.append(fig)
    return pages


def _chart_page(figure: Figure, caption: str) -> Figure:
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    page = Figure(figsize=PAGE_LANDSCAPE)
    figure.set_size_inches(*CHART_SIZE)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    array = np.asarray(canvas.buffer_rgba())
    ax = page.add_axes((0.03, 0.07, 0.94, 0.88))
    ax.imshow(array)
    ax.axis("off")
    page.text(0.5, 0.025, caption, ha="center", fontsize=9, color="#1e2a38")
    return page


def write_pdf_report(results: Iterable[RunResult], path: str | Path,
                     problem: str | None = None,
                     timeline_result: RunResult | None = None,
                     team: Sequence[str] | None = None,
                     machine_info: dict | None = None) -> Path:
    results = list(results)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    if results:
        try:
            from benchmark.benchmark import summarize
            rows = summarize(results)
        except Exception:
            rows = []

    with PdfPages(target) as pdf:
        pdf.savefig(_title_page(results, team))
        if machine_info is not None:
            try:
                from benchmark.machine_info import format_machine_info
                pdf.savefig(_text_page("Machine and software", format_machine_info(machine_info),
                                       "Report section 4: the machine used for the measurements"))
            except Exception:
                pdf.savefig(_machine_page())
        else:
            pdf.savefig(_machine_page())

        for page in _table_pages(rows, "Summary of every configuration"):
            pdf.savefig(page)

        captions = [
            ("Execution time of the three modes", "Chart 1 - mean algorithm time per dataset size"),
            ("Speedup and efficiency against the workers",
             "Chart 2 - speedup S(n) = T(1)/T(n) and efficiency E(n) = S(n)/n, with the ideal lines"),
            ("Effect of the chunk size on the total time",
             "Chart 3 - total time against the chunk size (logarithmic x axis)"),
            ("Worker timeline", "Chart 4 - which worker ran which task, and when"),
        ]
        figures = [chart_execution_time(results, problem),
                   chart_speedup_efficiency(results, problem),
                   chart_chunk_size(results, problem)]
        timeline = timeline_result or (results[-1] if results else None)
        if timeline is not None:
            figures.append(chart_worker_timeline(timeline))
        for figure, (_, caption) in zip(figures, captions):
            pdf.savefig(_chart_page(figure, caption))

    return target


if __name__ == "__main__":
    import argparse

    from results.store import DEFAULT_HISTORY_PATH, ResultsStore

    parser = argparse.ArgumentParser(description="Build the PDF report from saved results.")
    parser.add_argument("--history", default=str(DEFAULT_HISTORY_PATH),
                        help=f"results history file (default {DEFAULT_HISTORY_PATH})")
    parser.add_argument("--out", default="results/exports/report.pdf", help="PDF file to write")
    parser.add_argument("--problem", choices=("kmeans", "montecarlo"), default=None)
    args = parser.parse_args()

    store = ResultsStore(args.history, autosave=False)
    print(f"{len(store)} run(s) in {args.history}")
    print("written:", write_pdf_report(store.all(), args.out, problem=args.problem))
