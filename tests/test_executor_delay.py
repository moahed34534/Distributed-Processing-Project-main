"""Run this once the REAL executors exist:   python -m pytest tests/test_executor_delay.py -v

It checks that params["task_delay"] is applied INSIDE the executors (K-Means itself never sleeps):
  - a run with a delay really takes longer (at least the delay of every task on the critical path),
  - every task record lasts at least the delay (so a worker can be killed while it is working),
  - the result (centers, iterations) is the same with and without the delay,
  - a run without a delay is a benchmark run, a run with a delay is a demo run.
A mode whose executor cannot be loaded is skipped, not failed."""
import math

import numpy as np
import pytest

registry = pytest.importorskip("controller.registry")
contracts = pytest.importorskip("controller.contracts")

from algorithms.kmeans import KMeansProblem

DELAY, CHUNKS, ITERS, WORKERS = 0.2, 4, 3, 2


def _run(mode, delay):
    params = {"k": 3, "dims": 2, "true_clusters": 3, "max_iter": ITERS,
              "tol": -1.0}                                   # never "converges" -> exactly ITERS iterations
    if delay:
        params["task_delay"] = delay
    cfg = contracts.ExperimentConfig(
        problem="kmeans", mode=mode, n_workers=1 if mode == "sequential" else WORKERS,
        chunk_size=1000, dataset_size=1000 * CHUNKS, repetitions=1, seed=0, params=params)
    problem = KMeansProblem()
    data = problem.generate_data(cfg)
    try:
        executor = registry.create_executor(mode, cfg, None, None)
    except RuntimeError as exc:                              # module missing / not written yet
        pytest.skip(f"{mode} executor not available: {exc}")
    try:
        if hasattr(executor, "set_chunk_plan"):
            executor.set_chunk_plan(problem.make_chunks(data, cfg))
        if hasattr(executor, "start"):
            executor.start(data)
        out = problem.run(executor, data, cfg, None)
        records = list(getattr(executor, "task_records", []) or [])
    finally:
        if hasattr(executor, "close"):
            executor.close()
    return out, records


@pytest.mark.parametrize("mode", ["sequential", "multicore", "distributed"])
def test_task_delay_is_applied_inside_the_executor(mode):
    fast, _ = _run(mode, 0)
    slow, records = _run(mode, DELAY)
    workers = 1 if mode == "sequential" else WORKERS
    minimum = ITERS * math.ceil(CHUNKS / workers) * DELAY    # time of the longest chain of tasks

    assert slow["quality"]["elapsed"] >= 0.8 * minimum, "the executor did not apply task_delay"
    if records:
        assert min(r.end - r.start for r in records) >= 0.8 * DELAY, \
            "the delay is not inside the task (a worker could not be killed while working)"
    assert fast["quality"]["computation_elapsed"] is not None        # benchmark run
    assert slow["quality"]["computation_elapsed"] is None            # demo run
    assert fast["quality"]["iterations"] == slow["quality"]["iterations"] == ITERS
    assert np.allclose(fast["answer"]["centers"], slow["answer"]["centers"], atol=1e-9)
