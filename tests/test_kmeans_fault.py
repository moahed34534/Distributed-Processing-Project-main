"""K-Means on Dask: kill a worker WHILE it computes, check the final result is still correct.

The demo delay (params["task_delay"]) makes every task last long enough to be killed in the middle.
Run:  python -m pytest tests/test_kmeans_fault.py -v"""
import threading

import numpy as np

from algorithms.kmeans import KMeansProblem
from controller.contracts import ExperimentConfig
from monitoring.monitor import Monitor
from processing.distributed_engine import DaskExecutor
from processing.sequential import SequentialExecutor


def _cfg(mode, workers, delay):
    params = {"k": 3, "dims": 2, "true_clusters": 3, "max_iter": 4, "tol": -1.0}   # exactly 4 iterations
    if delay:
        params["task_delay"] = delay
    return ExperimentConfig(problem="kmeans", mode=mode, n_workers=workers, chunk_size=500,
                            dataset_size=4000, repetitions=1, seed=0, params=params)


def test_kmeans_result_is_correct_after_a_worker_is_killed():
    problem = KMeansProblem()

    ref_cfg = _cfg("sequential", 1, 0)                           # reference: no delay, no failure
    data = problem.generate_data(ref_cfg)
    ref = problem.run(SequentialExecutor(cfg=ref_cfg), data, ref_cfg, None)

    cfg = _cfg("distributed", 2, 0.4)                            # 8 chunks x 0.4 s per iteration
    monitor = Monitor(use_queue=False)
    ex = DaskExecutor(cfg=cfg, monitor=monitor)
    errors = []
    ex.start(data)
    try:
        def kill():
            try:
                ex.trigger_failure()
            except Exception as exc:                             # pragma: no cover
                errors.append(exc)

        timer = threading.Timer(0.6, kill)                       # while the first tasks are running
        timer.start()
        out = problem.run(ex, data, cfg, monitor)
        timer.join(timeout=10)
        kinds = [e["kind"] for e in monitor.events]
    finally:
        ex.close()

    assert not errors
    assert "worker_down" in kinds and "failure_triggered" in kinds     # the failure really happened
    assert np.allclose(out["answer"]["centers"], ref["answer"]["centers"], atol=1e-6)
    assert out["quality"]["iterations"] == ref["quality"]["iterations"] == 4
    assert out["answer"]["counts"].sum() == len(data)                  # no point lost or counted twice
    assert out["quality"]["computation_elapsed"] is None                # a demo run, not a measurement
