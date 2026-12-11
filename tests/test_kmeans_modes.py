"""K-Means on the REAL executors (sequential / multicore / distributed) through the ExperimentController.

Every parallel mode must give the same answer as the sequential run.
Run:  python -m pytest tests/test_kmeans_modes.py -v"""
import dataclasses

import numpy as np
import pytest

from algorithms.kmeans import KMeansProblem, init_centers
from controller.contracts import ExperimentConfig
from controller.experiment_controller import ExperimentController

PARALLEL_MODES = ("multicore", "distributed")


def cfg(**kw):
    params = kw.pop("params", None) or {"k": 4, "max_iter": 40, "tol": 1e-8}
    params = {"dims": 3, "true_clusters": 4, **params}          # "k" is lowercase in this project
    base = ExperimentConfig(problem="kmeans", mode="sequential", n_workers=1, dataset_size=20_000,
                            chunk_size=3_000, repetitions=1, seed=1, params=params)
    return dataclasses.replace(base, **kw)


def run(config):
    """RunResult -> (centers, quality) of the single repetition."""
    result = ExperimentController().run(config)
    assert not [e for e in result.events if e.get("kind") == "experiment_error"], "the run failed"
    rep = result.answer["repetitions"][0]
    return rep["answer"]["centers"], rep["quality"]


def assert_same(ref, other, label):
    (c_ref, q_ref), (c, q) = ref, other
    assert q["iterations"] == q_ref["iterations"], f"{label}: different iteration count"
    assert np.allclose(c, c_ref, atol=1e-6), f"{label}: different centers"
    assert np.isclose(q["sse"], q_ref["sse"], rtol=1e-8), f"{label}: different SSE"


@pytest.mark.parametrize("scheduling", ["static", "dynamic"])
def test_kmeans_three_modes_identical(scheduling):
    ref = run(cfg(mode="sequential", scheduling=scheduling))
    for mode in PARALLEL_MODES:
        assert_same(ref, run(cfg(mode=mode, n_workers=2, scheduling=scheduling)), mode)


def test_kmeans_uneven_chunks_across_three_modes():
    """3001 does not divide 20 000, so the last chunk is smaller."""
    ref = run(cfg(mode="sequential", chunk_size=3_001))
    for mode in PARALLEL_MODES:
        assert_same(ref, run(cfg(mode=mode, n_workers=2, chunk_size=3_001)), mode)


def test_kmeans_chunking_and_load_balancing():
    normal = run(cfg())
    balanced = run(cfg(chunk_size=777, load_balancing=True, uneven_chunks=True))
    assert_same(normal, balanced, "balanced + uneven")


@pytest.mark.parametrize("k", [3, 5, 8])
def test_kmeans_matches_sklearn(k):
    sk_cluster = pytest.importorskip("sklearn.cluster")
    config = cfg(params={"k": k, "max_iter": 100, "tol": 1e-10})
    centers, _ = run(config)
    data = KMeansProblem().generate_data(config)                # the same data the run used
    model = sk_cluster.KMeans(n_clusters=k, init=init_centers(data, k, config.seed), n_init=1,
                              algorithm="lloyd", max_iter=100, tol=0.0).fit(data)
    assert np.allclose(centers, model.cluster_centers_, atol=1e-5)


def test_kmeans_tiny_dataset():
    centers, quality = run(cfg(dataset_size=10, chunk_size=3, params={"k": 3, "max_iter": 5}))
    assert len(centers) == 3 and quality["iterations"] >= 1
