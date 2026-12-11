from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.cluster import KMeans

import algorithms.kmeans as km
from algorithms.kmeans import (KMeansProblem, assign_labels, combine_partials, init_centers,
                               partial_sums, split_into_chunks, update_centers)
from data.kmeans_generator import generate_dataset, save_dataset
from results.performance import scalability, serial_fraction, speedup_table


class LoopExecutor:                      # stand-in for the real executors
    chunk_plan = None

    def map(self, func, chunks, shared=None):
        return [func(c, shared) for c in chunks]


class Monitor:
    def __init__(self):
        self.sse = []

    def event(self, kind, info):
        self.sse.append(info["sse"])


def make_cfg(n=5000, chunk_size=777, **params):
    p = {"k": 4, "max_iter": 300, "tol": 1e-9, "dims": 3, "true_clusters": 4}
    p.update(params)
    return SimpleNamespace(dataset_size=n, chunk_size=chunk_size, seed=0, params=p)


def solve(X, k, chunk_size=None, tol=1e-12, plan=None, monitor=None):
    """Run K-Means on X through the Problem class (chunk_size=None -> one chunk)."""
    ex = LoopExecutor()
    ex.chunk_plan = plan
    return KMeansProblem().run(ex, X, make_cfg(len(X), chunk_size or len(X), k=k, tol=tol), monitor)


@pytest.fixture(scope="module")
def X():
    return generate_dataset(10_000, d=3, k=4, seed=1, spread=2.0)


def test_chunks_cover_everything_once():
    for n, size in [(10, 3), (10, 10), (10, 100), (1, 1), (10_001, 1000)]:
        r = split_into_chunks(n, size)
        assert r[0][0] == 0 and r[-1][1] == n
        assert sum(e - s for s, e in r) == n
        assert all(r[i][1] == r[i + 1][0] for i in range(len(r) - 1))


def test_chunked_partials_equal_full(X):
    c = init_centers(X, 5)
    full = partial_sums(X, c)
    comb = combine_partials([partial_sums(X[s:e], c) for s, e in split_into_chunks(len(X), 777)])
    assert np.array_equal(full[1], comb[1]) and comb[1].sum() == len(X)
    assert np.allclose(full[0], comb[0]) and np.isclose(full[2], comb[2])


def test_assign_matches_bruteforce(X):
    c = init_centers(X, 4, seed=3)
    labels, d2 = assign_labels(X[:200], c)
    brute = np.array([[np.sum((p - q) ** 2) for q in c] for p in X[:200]])
    assert np.array_equal(labels, brute.argmin(1)) and np.allclose(d2, brute.min(1))


def test_same_seed_same_init(X):
    assert np.array_equal(init_centers(X, 5, 7), init_centers(X, 5, 7))
    assert not np.array_equal(init_centers(X, 5, 7), init_centers(X, 5, 8))


def test_invalid_k(X):
    with pytest.raises(ValueError):
        init_centers(X, 0)
    with pytest.raises(ValueError):
        init_centers(X, len(X) + 1)


@pytest.mark.parametrize("n,k", [(10_000, 3), (10_000, 5), (10_000, 10), (100_000, 5)])
def test_matches_sklearn(n, k):
    X = generate_dataset(n, d=3, k=4, seed=1, spread=2.0)
    mine = solve(X, k)
    sk = KMeans(n_clusters=k, init=init_centers(X, k), n_init=1, algorithm="lloyd",
                max_iter=300, tol=0.0).fit(X)
    assert np.allclose(mine["answer"]["centers"], sk.cluster_centers_, atol=1e-6)
    assert np.isclose(mine["quality"]["sse"], sk.inertia_, rtol=1e-8)


@pytest.mark.slow
def test_matches_sklearn_1M():
    X = generate_dataset(1_000_000, d=2, k=5, seed=1, spread=2.0)
    mine = solve(X, 5, chunk_size=100_000, tol=1e-9)
    sk = KMeans(n_clusters=5, init=init_centers(X, 5), n_init=1, algorithm="lloyd",
                max_iter=300, tol=0.0).fit(X)
    assert np.allclose(mine["answer"]["centers"], sk.cluster_centers_, atol=1e-6)


@pytest.mark.parametrize("chunk_size", [100, 777, 10_000, 50_000])
def test_chunk_size_does_not_change_result(X, chunk_size):
    a = solve(X, 5, tol=1e-9)
    b = solve(X, 5, chunk_size=chunk_size, tol=1e-9)
    assert a["quality"]["iterations"] == b["quality"]["iterations"]
    assert np.allclose(a["answer"]["centers"], b["answer"]["centers"], atol=1e-6)


def test_empty_cluster_keeps_old_center():
    old = np.array([[0.5, 0.5], [100.0, 100.0]])
    sums = np.array([[2.0, 2.0], [0.0, 0.0]])
    new = update_centers(sums, np.array([4, 0]), old)
    assert np.allclose(new[0], [0.5, 0.5]) and np.allclose(new[1], [100, 100])


def test_k_equals_n_and_k_equals_1():
    X = generate_dataset(20, d=2, k=2, seed=0)
    assert solve(X, 20)["quality"]["sse"] == pytest.approx(0, abs=1e-9)
    assert np.allclose(solve(X, 1)["answer"]["centers"][0], X.mean(0))


def test_tiny_dataset():
    out = solve(np.array([[1.0, 2.0]]), 1)
    assert out["quality"]["converged"] and out["quality"]["sse"] == 0


def test_sse_never_increases_and_monitor_gets_progress(X):
    mon = Monitor()
    solve(X, 5, tol=0, monitor=mon)
    assert len(mon.sse) > 1
    assert all(b <= a + 1e-6 for a, b in zip(mon.sse, mon.sse[1:]))


# ---- how the controller and executors use the Problem ----
def test_make_chunks_are_id_start_end_triples():
    plan = KMeansProblem().make_chunks(np.zeros((25, 2)), make_cfg(chunk_size=10))
    assert plan == [(0, 0, 10), (1, 10, 20), (2, 20, 25)]


def test_uses_controller_plan_after_uneven(X):
    ref = solve(X, 4)
    uneven = solve(X, 4, plan=[(0, 0, 100), (1, 100, 9000), (2, 9000, 10_000)])
    assert np.allclose(uneven["answer"]["centers"], ref["answer"]["centers"], atol=1e-6)


def test_worker_rebuilds_data_by_itself():
    """A fresh worker (nothing preloaded) gives the same result."""
    p, cfg = KMeansProblem(), make_cfg()
    data = p.generate_data(cfg)
    centers = init_centers(data, 4)
    km._DATA, km._KEY = None, None                     # like a brand-new worker
    got = km.assign_partial((0, 100, 900), (centers, p._spec(cfg)))
    want = partial_sums(data[100:900], centers)
    assert np.allclose(got[0], want[0]) and np.array_equal(got[1], want[1])


def test_real_processes_without_any_setup():
    """Spawned processes (like Windows) get the right answer with no initializer."""
    import multiprocessing as mp
    p, cfg = KMeansProblem(), make_cfg(chunk_size=1000)
    data = p.generate_data(cfg)
    shared = (init_centers(data, 4), p._spec(cfg))
    chunks = p.make_chunks(data, cfg)
    with mp.get_context("spawn").Pool(2) as pool:
        parts = pool.starmap(km.assign_partial, [(c, shared) for c in chunks])
    want = [partial_sums(data[s:e], shared[0]) for _, s, e in chunks]
    assert np.allclose(combine_partials(parts)[0], combine_partials(want)[0])


def test_loads_csv(tmp_path):
    X = generate_dataset(300, d=3, k=4, seed=5)
    save_dataset(X, str(tmp_path / "d.csv"))
    cfg = make_cfg(dataset_path=str(tmp_path / "d.csv"))
    assert np.allclose(KMeansProblem().generate_data(cfg), X)


# ---- performance.py ----
def fake_run(mode, workers, total_time, elapsed=None):
    cfg = SimpleNamespace(mode=mode, n_workers=workers, dataset_size=100,
                          repetitions=1, params={"k": 3})
    answer = {} if elapsed is None else {"repetitions": [{"quality": {"elapsed": elapsed}}]}
    return SimpleNamespace(config=cfg, total_time=total_time, answer=answer)


def test_speedup_table():
    rows = speedup_table([fake_run("sequential", 1, 8.0), fake_run("multicore", 4, 2.5)])
    row = [r for r in rows if r["mode"] == "multicore"][0]
    assert row["speedup"] == pytest.approx(3.2) and row["efficiency"] == pytest.approx(0.8)
    assert 0 < serial_fraction(3.2, 4) < 1


def test_speedup_uses_algorithm_time_and_sequential_is_one_worker():
    rows = speedup_table([fake_run("sequential", 4, 99, 8.0), fake_run("multicore", 4, 99, 2.0)])
    row = [r for r in rows if r["mode"] == "multicore"][0]
    assert row["speedup"] == pytest.approx(4.0) and row["efficiency"] == pytest.approx(1.0)


def test_scalability_table():
    def run(mode, workers, size, t):
        cfg = SimpleNamespace(mode=mode, n_workers=workers, dataset_size=size,
                              repetitions=1, params={"k": 3})
        return SimpleNamespace(config=cfg, total_time=t, answer={})

    runs = [run("sequential", 1, 100, 8.0), run("multicore", 2, 100, 4.0), run("multicore", 4, 100, 2.0),
            run("sequential", 1, 1000, 80.0), run("multicore", 2, 1000, 40.0), run("multicore", 4, 1000, 16.0)]
    table = scalability(speedup_table(runs), "multicore")
    assert table[100] == {2: pytest.approx(2.0), 4: pytest.approx(4.0)}
    assert table[1000] == {2: pytest.approx(2.0), 4: pytest.approx(5.0)}
    assert scalability(speedup_table(runs), "distributed") == {}


def test_task_delay_slows_each_task_but_keeps_result():
    import time
    X = generate_dataset(2000, d=3, k=4, seed=1, spread=2.0)
    fast = make_cfg(len(X), 500)
    slow = make_cfg(len(X), 500, task_delay=0.05)
    p = KMeansProblem()
    a = p.run(LoopExecutor(), X, fast)
    t = time.perf_counter()
    b = p.run(LoopExecutor(), X, slow)
    elapsed = time.perf_counter() - t
    n_tasks = 4 * b["quality"]["iterations"]                       # 2000 / 500 = 4 chunks
    assert elapsed >= 0.05 * n_tasks * 0.9
    assert np.allclose(a["answer"]["centers"], b["answer"]["centers"])
    assert a["quality"]["iterations"] == b["quality"]["iterations"]


def test_task_delay_is_in_param_spec_with_default_zero():
    spec = KMeansProblem.param_spec["task_delay"]
    assert spec["type"] is float and spec["default"] == 0.0


def test_quality_separates_computation_time_from_demo_time():
    X = generate_dataset(2000, d=3, k=4, seed=1, spread=2.0)
    bench = KMeansProblem().run(LoopExecutor(), X, make_cfg(len(X), 500))["quality"]
    assert bench["task_delay"] == 0
    assert bench["computation_elapsed"] == bench["demo_elapsed"] == bench["elapsed"]

    demo = KMeansProblem().run(LoopExecutor(), X, make_cfg(len(X), 500, task_delay=0.02))["quality"]
    assert demo["task_delay"] == 0.02                   # the run is known to be a demo
    assert demo["computation_elapsed"] is None          # a demo run is not a measurement
    assert demo["demo_elapsed"] == demo["elapsed"] >= 0.02 * 4 * demo["iterations"] * 0.9


def test_demo_runs_never_enter_the_speedup():
    def run(mode, workers, t, delay=0):
        cfg = SimpleNamespace(mode=mode, n_workers=workers, dataset_size=100, repetitions=1,
                              params={"k": 3, "task_delay": delay})
        return SimpleNamespace(config=cfg, total_time=t, answer={})

    real = [run("sequential", 1, 8.0), run("multicore", 4, 2.5)]
    demo = [run("sequential", 1, 99.0, delay=0.5), run("multicore", 4, 3.0, delay=0.5)]
    assert speedup_table(real + demo) == speedup_table(real)
    row = [r for r in speedup_table(real + demo) if r["mode"] == "multicore"][0]
    assert row["speedup"] == pytest.approx(3.2)


def test_demo_run_recognised_from_the_result_quality_too():
    cfg = SimpleNamespace(mode="multicore", n_workers=4, dataset_size=100, repetitions=1,
                          params={"k": 3})                  # delay not in the config...
    demo = SimpleNamespace(config=cfg, total_time=9.0,
                           answer={"repetitions": [{"quality": {"task_delay": 0.5}}]})
    assert speedup_table([demo]) == []                      # ...but found in the quality
