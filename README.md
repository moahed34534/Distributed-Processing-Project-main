# Parallel K-Means & Monte Carlo Benchmark

A Python desktop application for studying and comparing **sequential**, **multi-core multiprocessing**, and **distributed Dask** execution.

The application runs two computational workloads:

1. **K-Means clustering** — groups numerical data points into clusters.
2. **Monte Carlo portfolio-risk simulation** — generates portfolio-return scenarios and calculates risk statistics.

It provides a graphical interface for configuring and monitoring experiments, plus command-line tools for running experiments, benchmarking execution modes, and generating reports.

---

## Project Highlights

- Compare three execution modes using the same workload configuration.
- Run K-Means clustering and Monte Carlo simulations.
- Generate datasets or load supported input files.
- Configure chunk size, worker count, scheduling strategy, random seed, and workload-specific parameters.
- Choose static or dynamic scheduling for supported execution paths.
- Experiment with uneven chunks and load balancing.
- Monitor task progress, worker activity, CPU usage, memory usage, failures, and retries.
- Stop a running experiment or trigger a worker-kill test from the interface.
- Review previous runs in the Results tab.
- Visualize execution time, speedup/efficiency, chunk-size comparisons, and worker timelines.
- Export experiment history to CSV and generate PDF reports.
- Run repeatable benchmark grids and the project's three scheduling/load-balancing studies from the command line.

---

## Execution Modes

| Mode | Configuration value | How it works |
|---|---|---|
| Sequential | `sequential` | Executes tasks one after another in a single process. |
| Multi-core | `multicore` | Uses Python's `multiprocessing` process pool to run tasks on multiple CPU processes. |
| Distributed | `distributed` | Uses Dask Distributed with a local process-based cluster. |

The multi-core and Dask modes use worker processes. The Dask implementation creates a local cluster on the same machine; it is not configured as a multi-machine cluster by default.

## Workloads

### 1. K-Means Clustering

K-Means is an unsupervised clustering algorithm. It groups data points around a configured number of centroids.

The implementation:
- Generates a numerical dataset or reads one from a dataset file.
- Initializes `k` centroids.
- Assigns points to their nearest centroid in chunks.
- Combines partial cluster sums, counts, and SSE values.
- Updates centroids until the movement is within the configured tolerance or the maximum iteration count is reached.

Main parameters:

| Parameter | Description |
|---|---|
| `k` | Number of clusters to find. |
| `max_iter` | Maximum number of K-Means iterations. |
| `tol` | Convergence tolerance. |
| `dims` | Number of dimensions in generated data. |
| `true_clusters` | Number of clusters used when generating synthetic data. |
| `dataset_path` | Optional dataset file path; empty uses generated data. |

### 2. Monte Carlo Portfolio-Risk Simulation

The Monte Carlo workload generates simulated portfolio-return scenarios using a portfolio model and correlated random asset returns.

It calculates statistics including:
- Mean portfolio return.
- Standard deviation.
- Probability of a negative return.
- Value at Risk (VaR) at the selected confidence level.
- Average result among the selected worst-case percentage of scenarios.

Main parameters:

| Parameter | Description |
|---|---|
| `n_assets` | Number of assets in the portfolio. |
| `weights` | Optional comma-separated portfolio weights. |
| `var_level` | VaR confidence level, for example `0.95`. |
| `worst_pct` | Percentage of worst scenarios used for the tail statistic. |
| `tail_mode` | `full` or `tail`, controlling the data returned by each chunk. |
| `seed_mode` | `chunk` or `block`, controlling random stream assignment. |
| `block_size` | Block size when `seed_mode` is `block`. |
| `dataset_path` | Optional portfolio JSON file; empty uses a generated portfolio. |

The Monte Carlo workload is a computational example for the course. Its output is not financial advice or a forecast of actual market returns.

---

## Application Interface

The desktop application has three main tabs:

### Configure & Run
- Select K-Means or Monte Carlo.
- Select sequential, multi-core, or distributed execution.
- Generate a dataset or browse for an input file.
- Set workload parameters, dataset/simulation size, chunk size, worker count, and scheduling options.
- Choose **Benchmark** mode for timing measurements or **Demo** mode for a slower live demonstration.
- Start or stop an experiment.
- Use the worker-kill control for failure/recovery experiments where supported.

### Live Monitor
Displays live experiment information such as:
- Progress and current status.
- Completed and failed tasks.
- Active workers.
- CPU and RAM usage.
- Peak memory usage.
- Retried tasks and worker events.
- An event log showing important execution events.

### Results
- Browse the history of previous experiments.
- Filter results by workload.
- Select a chart to inspect.
- Export runs to CSV.
- Generate a PDF report.
- Clear saved experiment history.

Available chart choices include:
1. Execution time.
2. Speedup and efficiency.
3. Chunk-size comparison.
4. Worker timeline.

---

## Project Structure

```text
Distributed-Processing-Project-main/
│
├── main.py
├── requirements.txt
├── README.md
│
├── algorithms/
│   ├── kmeans.py
│   └── monte_carlo.py
│
├── benchmark/
│   ├── benchmark.py
│   ├── machine_info.py
│   ├── monte_carlo_accuracy.py
│   └── studies.py
│
├── controller/
│   ├── contracts.py
│   ├── experiment_controller.py
│   ├── fake.py
│   └── registry.py
│
├── data/
│   ├── kmeans_generator.py
│   ├── monte_carlo_generator.py
│   └── datasets/
│
├── gui/
│   ├── main_window.py
│   ├── configure_screen.py
│   ├── monitor_screen.py
│   └── results_screen.py
│
├── monitoring/
│   └── monitor.py
│
├── processing/
│   ├── chunking.py
│   ├── timing.py
│   ├── sequential.py
│   ├── multiprocessing_engine.py
│   └── distributed_engine.py
│
├── scheduling/
│   ├── static_scheduler.py
│   ├── dynamic_scheduler.py
│   └── load_balancer.py
│
├── results/
│   ├── performance.py
│   ├── charts.py
│   ├── export_csv.py
│   ├── pdf_report.py
│   └── store.py
│
└── tests/
    ├── smoke.py
    ├── test_dask_fault.py
    ├── test_executor_delay.py
    ├── test_kmeans.py
    ├── test_kmeans_fault.py
    ├── test_monte_carlo.py
    ├── test_processing.py
    ├── test_scheduling.py
    └── test_studies.py
```

### Architecture at a glance

- `algorithms/` contains the two workload implementations.
- `data/` creates and loads workload data.
- `processing/` implements the sequential, multiprocessing, and Dask execution engines.
- `scheduling/` contains task assignment, ordering, and chunk rebalancing helpers.
- `controller/` coordinates experiment configuration, workload selection, execution, and result collection.
- `monitoring/` collects task and system-monitoring information.
- `gui/` contains the desktop application screens.
- `results/` stores experiment history and creates charts, CSV exports, and PDF reports.
- `benchmark/` runs benchmark grids and the project's experiment studies.
- `tests/` contains unit and integration tests.

---

## Requirements

- Python 3.10 or newer.
- Dependencies listed in `requirements.txt`:

```text
numpy
dask[distributed]
psutil
matplotlib
pandas
scikit-learn
pytest
```

Tkinter is also required for the desktop interface. It is included with many standard Python installations. On some Linux distributions, install the system Tk package separately.

---

## Installation

### Windows (PowerShell)

Open PowerShell in the project directory:

```powershell
py --version
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, run this in the current terminal session and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Run the Program

Run all commands from the project root directory.

### Open the graphical interface

```bash
python main.py
```

Or explicitly:

```bash
python main.py gui
```

### Open the interface in fake/demo executor mode

```bash
python main.py gui --fake
```

This mode is useful for checking the interface without starting the real execution engines. Fake-executor timings must not be used as benchmark measurements.

---

## Run an Experiment from the Command Line

The `run` command executes experiments without opening the GUI.

### Run K-Means sequentially

```bash
python main.py run --problem kmeans --mode sequential
```

### Compare all three execution modes

```bash
python main.py run --problem kmeans --mode sequential,multicore,distributed
```

### Run Monte Carlo using Dask

```bash
python main.py run --problem montecarlo --mode distributed --workers 4
```

### Customize an experiment

```bash
python main.py run --problem kmeans --mode multicore --workers 4 --size 100000 --chunk-size 5000 --k 5 --max-iter 50
```

### Save a run to a JSON Lines file

```bash
python main.py run --problem montecarlo --mode sequential --size 200000 --save results/exports/my_run.jsonl
```

### Common command-line options

| Option | Purpose |
|---|---|
| `--problem` | `kmeans` or `montecarlo`. |
| `--mode` | `sequential`, `multicore`, `distributed`, or a comma-separated combination. |
| `--workers` | Worker-process count for multi-core and distributed modes. |
| `--size` | Number of data points or Monte Carlo simulations. |
| `--chunk-size` | Number of items in each chunk. |
| `--repetitions` | Number of repetitions in the experiment. |
| `--seed` | Random seed. |
| `--scheduling` | `static` or `dynamic`. |
| `--uneven` | Creates uneven chunk sizes for scheduling experiments. |
| `--balanced` | Applies the chunk rebalancing option. |
| `--k` | Number of K-Means clusters. |
| `--max-iter` | K-Means iteration limit. |
| `--tol` | K-Means convergence tolerance. |
| `--dims` | K-Means generated-data dimensions. |
| `--clusters` | Number of clusters in generated K-Means data. |
| `--assets` | Number of Monte Carlo assets. |
| `--var-level` | Monte Carlo VaR confidence level. |
| `--worst-pct` | Monte Carlo worst-case percentage. |
| `--save` | Append the run result to a JSONL file. |
| `--fake` | Use the fake executor instead of real execution engines. |

For the full list and defaults:

```bash
python main.py run --help
```

---

## Benchmarking and Reports

The `report` command runs a benchmark grid across selected problems and execution modes. It can save raw run records, CSV summaries, charts, machine information, and a PDF report.

### Preview the small benchmark grid

```bash
python main.py report --preset tiny --dry-run
```

### Run the small benchmark

```bash
python main.py report --preset tiny
```

### Run the reduced benchmark for both workloads

```bash
python main.py report --preset reduced --problem both --repeats 3
```

### Run only one workload

```bash
python main.py report --preset reduced --problem kmeans --repeats 3
```

### Set the maximum worker count and output directory

```bash
python main.py report --preset tiny --max-workers 4 --out-dir results/exports/my_report
```

### Benchmark presets

| Preset | Purpose |
|---|---|
| `tiny` | Small grid for a quick end-to-end check. |
| `reduced` | Reduced benchmark grid intended for a manageable full experiment. |
| `full` | Larger grid covering worker counts up to the selected maximum. |

The default report output directory is:

```text
results/exports/
```

Typical generated files include:
- `report_<preset>.jsonl` — saved run records.
- `summary.csv` — benchmark summary.
- `runs.csv` — run-level export.
- `tasks.csv` — task-level export.
- `machine.json` — machine/software information.
- `figures/` — generated chart images.
- `report.pdf` — PDF report.

The report command supports resuming a previously started grid. Use `--no-resume` to start a fresh run instead. See all options with:

```bash
python main.py report --help
```

---

## Scheduling and Load-Balancing Studies

The project includes three experiment studies:

| Study | Topic | What it investigates |
|---|---|---|
| `6.1` | Static vs. dynamic scheduling | Compares scheduling approaches with equal and unequal task costs. |
| `6.2` | Load balancing | Compares even chunks, uneven chunks, and uneven chunks with rebalancing. |
| `6.3` | Chunk size | Examines how different chunk sizes affect task overhead and worker utilization. |

Examples:

```bash
# Preview all study configurations
python -m benchmark.studies --dry-run

# Run study 6.1 for K-Means
python -m benchmark.studies --study 6.1 --problem kmeans

# Run study 6.2 for Monte Carlo
python -m benchmark.studies --study 6.2 --problem montecarlo

# Run the studies with the fake executor for a code-path check
python -m benchmark.studies --fake --repeats 1

# See all study options
python -m benchmark.studies --help
```

Study output is written to `results/exports/` by default. It can include JSONL run records, summary CSV files, and worker/timeline CSV files for the load-balancing study.

---

## Tests

### Run the six-combination integration smoke test

```bash
python main.py smoke
```

This checks both workloads across all three real execution modes:

- K-Means + Sequential
- K-Means + Multi-core
- K-Means + Distributed
- Monte Carlo + Sequential
- Monte Carlo + Multi-core
- Monte Carlo + Distributed

### Run the complete pytest suite

```bash
python -m pytest -q
```

### Run one test module

```bash
python -m pytest tests/test_kmeans.py -q
```

The smoke test starts real worker processes for multiprocessing and Dask. Run it from a terminal with sufficient memory and CPU resources.

---

## Understanding Performance Results

The application records multiple timing values:

- **Algorithm time** — the main timing used for comparing execution modes.
- **Startup time** — time spent starting the multiprocessing pool or Dask cluster.
- **Total time** — overall experiment time, including data preparation, startup, and algorithm execution.

When comparing execution modes, use the same workload size, random seed, algorithm parameters, and chunk size. Avoid Demo mode because artificial delays are intended only for demonstrating live progress.

Useful performance measures:

- **Speedup** = sequential algorithm time / parallel algorithm time.
- **Efficiency** = speedup / number of workers.
- **Worker utilization and timeline** help show how evenly work is distributed.

For very small workloads, parallel startup and task communication overhead can outweigh the benefit of additional workers.

---

## Notes and Limitations

- The Dask executor starts a **local** process-based cluster. Running across multiple computers requires additional cluster configuration.
- Static and dynamic scheduling behavior is implemented within the available executor paths; Dask also applies its own scheduler behavior.
- Worker-kill and retry behavior is intended for fault-handling experiments. Results depend on the failure point and the execution mode; this is not a production fault-tolerant service.
- K-Means and Monte Carlo results depend on their parameters, input data, chunk plan, and random seed settings. Compare equivalent configurations when evaluating performance or numerical results.
- Demo mode introduces artificial task delays and must not be used for performance benchmarking.
- The Monte Carlo model is educational and does not predict real-world financial outcomes.

---

## Troubleshooting

### `ModuleNotFoundError`

Make sure the virtual environment is activated and install the requirements:

```bash
python -m pip install -r requirements.txt
```

### The GUI does not open

Run the command from the project root:

```bash
python main.py
```

If Tkinter is missing on Linux, install the Tk package for your Python distribution (commonly `python3-tk`).

### Dask cannot start workers

Try fewer workers and a smaller dataset first. Confirm the Dask dependency is installed:

```bash
python -m pip install "dask[distributed]"
```

### Multiprocessing issues on Windows

Use the supplied entry point:

```powershell
python main.py
```

Do not run internal worker functions or processing modules directly. Keep the `if __name__ == "__main__":` entry-point guard when modifying startup code.

### Need help with command options?

```bash
python main.py --help
python main.py run --help
python main.py report --help
python -m benchmark.studies --help
```

---

## License

This project is licensed under the **MIT License**. See the [`LICENSE`](LICENSE) file for the full license text.

### Copyright holders

- Mazen Mohamed
- Omar Fathy
- Mohamed Ahmed
- Nour El-Din Ashraf
- Mohamed Adel
- Haidy Abd El-Kareem
- Nada Mahrous Muhammad
- Nouran Muhammad
