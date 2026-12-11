"""Tests for Problem 3 (Monte Carlo VaR) - member 3.

Run:  python -m pytest tests/test_monte_carlo.py -v

Rule 9 of the team plan: equality tests FIX the chunking (same chunk_size,
load_balancing off, uneven_chunks off). Runs that change the chunking are
compared within statistical error, never for identity.

The engines of members 4 and 5 are tested through small stand-ins defined here
(a loop, a real multiprocessing Pool with 'spawn' like Windows, a real Dask
LocalCluster). The last section runs the project's real executors through the
controller; it skips itself until those engines are merged.
"""
import json
import math
import multiprocessing
import os
import random
import time
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pytest

import algorithms.monte_carlo as mc
from algorithms.monte_carlo import (MonteCarloProblem, analytic_reference, build_settings,
                                    combine_partials, read_params, simulate_chunk,
                                    simulate_local, split_into_chunks, tail_size)
from benchmark.monte_carlo_accuracy import run_accuracy_study, seed_bug_demo, summarize
from controller import registry
from controller.contracts import ExperimentConfig, StopRequested, result_to_dict
from controller.experiment_controller import ExperimentController
from data.monte_carlo_generator import (build_portfolio, generate_portfolio, load_portfolio,
                                        parse_weights, save_portfolio)
from scheduling.load_balancer import make_uneven, rebalance

STATS = ("mean_return", "std_return", "prob_loss", "var", "worst_case_return")


# ----------------------------------------------------------------------
# Stand-in executors (the real ones belong to members 4 and 5)
# ----------------------------------------------------------------------
class LoopExecutor:
    """Sequential reference: same contract as Executor.map."""
    chunk_plan = None

    def set_chunk_plan(self, plan):
        self.chunk_plan = list(plan)

    def map(self, func, chunks, shared=None):
        return [func(c, shared) for c in chunks]


class PoolExecutor(LoopExecutor):
    """Real processes, 'spawn' start method (what Windows uses)."""

    def __init__(self, n_workers):
        self.n_workers = n_workers

    def map(self, func, chunks, shared=None):
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(self.n_workers) as pool:
            return pool.starmap(func, [(c, shared) for c in chunks])


class DaskExecutor(LoopExecutor):
    def __init__(self, client):
        self.client = client

    def map(self, func, chunks, shared=None):
        # scatter([x])[0], NOT scatter(x): a dict would be scattered key by key
        # ("seed", "n_total", ...) and those fixed names collide between runs.
        shared_f = self.client.scatter([shared], broadcast=True)[0]
        futures = [self.client.submit(func, c, shared_f, pure=False) for c in chunks]
        return self.client.gather(futures)


class RetryingExecutor(LoopExecutor):
    """Simulates worker deaths: the first attempt of some chunks is lost and re-run."""

    def __init__(self, keep_chunk_id=True):
        self.keep_chunk_id = keep_chunk_id
        self.lost = 0

    def map(self, func, chunks, shared=None):
        results = []
        for chunk in chunks:
            if chunk[0] % 3 == 0:
                func(chunk, shared)                       # result lost with the dead worker
                self.lost += 1
                if not self.keep_chunk_id:                # WRONG way to retry: a new id
                    chunk = (chunk[0] + 10_000, chunk[1], chunk[2])
            results.append(func(chunk, shared))
        return results


@pytest.fixture(scope="module")
def dask_client():
    distributed = pytest.importorskip("distributed")
    try:
        cluster = distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=True,
                                           dashboard_address=":0")
        client = distributed.Client(cluster)
    except Exception as exc:                              # pragma: no cover
        pytest.skip(f"cannot start a Dask LocalCluster here: {exc}")
    yield client
    client.close()
    cluster.close()


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def make_cfg(n, chunk_size, seed=11, **params):
    return SimpleNamespace(dataset_size=n, chunk_size=chunk_size, seed=seed, params=params)


def solve(n, chunk_size, executor=None, plan=None, seed=11, **params):
    """Run the Problem through an executor; returns the Problem.run result dict."""
    ex = executor or LoopExecutor()
    ex.chunk_plan = plan
    cfg = make_cfg(n, chunk_size, seed, **params)
    problem = MonteCarloProblem()
    return problem.run(ex, problem.generate_data(cfg), cfg, None)


def same_stats(a, b, exact=True):
    """a, b = answer dicts. Counts must match exactly; floats exactly or to 1e-12."""
    assert a["prob_loss"] == b["prob_loss"]
    assert a["n_scenarios"] == b["n_scenarios"]
    for k in STATS:
        if exact:
            assert a[k] == b[k], k
        else:
            assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-15), k


def error_bounds(model, n, var_level=0.95, k=5.0):
    """k-standard-error bounds of the sampling error of each statistic (normal returns)."""
    sd, nd, q = model["port_std"], NormalDist(), 1.0 - var_level
    p = nd.cdf(-model["port_mean"] / sd)
    f = nd.pdf(nd.inv_cdf(q)) / sd
    return {"mean_return": k * sd / math.sqrt(n),
            "std_return": k * sd / math.sqrt(2 * (n - 1)),
            "prob_loss": k * math.sqrt(p * (1 - p) / n),
            "var": k * math.sqrt(q * (1 - q) / n) / f}


def assert_within_error(result, n, k=5.0):
    """The simulation agrees with the exact normal answer within k standard errors."""
    q = result["quality"]
    model = generate_portfolio(3, 0)
    for key, bound in error_bounds(model, n, k=k).items():
        assert q["abs_error"][key] <= bound, (key, q["abs_error"][key], bound)
    assert q["rel_error"]["worst_case_return"] < 0.05


# ======================================================================
# A. Portfolio model
# ======================================================================
def test_default_portfolio_is_valid():
    m = generate_portfolio(3, seed=1)
    assert len(m["weights"]) == 3 and m["weights"].sum() == pytest.approx(1.0)
    assert np.allclose(m["chol"] @ m["chol"].T, m["cov"])
    assert np.allclose(m["corr"], m["corr"].T) and np.allclose(np.diag(m["corr"]), 1.0)
    assert m["port_std"] == pytest.approx(math.sqrt(m["weights"] @ m["cov"] @ m["weights"]))
    v = m["chol"].T @ m["weights"]                         # |chol^T w|^2 = w^T cov w
    assert float(np.linalg.norm(v)) == pytest.approx(m["port_std"])


def test_generated_portfolio_is_reproducible_and_depends_on_seed():
    a, b, c = (generate_portfolio(5, s) for s in (3, 3, 4))
    assert all(np.array_equal(a[k], b[k]) for k in ("weights", "mu", "vol", "corr", "chol"))
    assert not np.array_equal(a["mu"], c["mu"])
    assert np.allclose(a["chol"] @ a["chol"].T, a["cov"])
    assert np.allclose(np.diag(a["corr"]), 1.0) and a["weights"].sum() == pytest.approx(1.0)


def test_custom_weights_and_parse_weights():
    m = generate_portfolio(3, 0, weights="0.2, 0.3, 0.5")
    assert np.allclose(m["weights"], [0.2, 0.3, 0.5])
    assert parse_weights(None) is None and parse_weights("  ") is None
    assert parse_weights([0.5, 0.5]) == [0.5, 0.5]
    assert parse_weights("0.1;0.9") == [0.1, 0.9]
    with pytest.raises(ValueError):
        parse_weights("a,b")
    with pytest.raises(ValueError):
        generate_portfolio(3, 0, weights="0.5,0.5")             # wrong count
    with pytest.raises(ValueError):
        generate_portfolio(3, 0, weights="0.5,0.5,0.5")         # does not sum to 1


@pytest.mark.parametrize("bad", [2, 0, -1, 3.5, True])
def test_at_least_three_assets(bad):
    with pytest.raises(ValueError):
        generate_portfolio(bad, 0)


def test_portfolio_validation_errors():
    ok = dict(weights=[0.5, 0.5], mu=[0.1, 0.1], vol=[0.1, 0.2], corr=[[1, 0.1], [0.1, 1]])
    build_portfolio(**ok)
    for field, value in [("vol", [0.1, 0.0]), ("vol", [0.1, -0.2]),
                         ("corr", [[1, 0.1], [0.2, 1]]),            # not symmetric
                         ("corr", [[2, 0], [0, 2]]),                # diagonal not 1
                         ("corr", [[1, 1.5], [1.5, 1]]),            # |corr| > 1
                         ("mu", [0.1]),                              # wrong length
                         ("weights", [0.6, 0.6]),
                         ("weights", [float("nan"), 1.0])]:
        with pytest.raises(ValueError):
            build_portfolio(**{**ok, field: value})
    with pytest.raises(ValueError):                                  # not positive definite
        build_portfolio([1 / 3] * 3, [0.1] * 3, [0.1] * 3,
                        [[1, .9, -.9], [.9, 1, .9], [-.9, .9, 1]])


def test_save_and_load_portfolio(tmp_path):
    m = generate_portfolio(4, 9)
    path = str(tmp_path / "p.json")
    save_portfolio(m, path)
    loaded = load_portfolio(path)
    assert all(np.allclose(m[k], loaded[k]) for k in ("weights", "mu", "vol", "corr", "chol"))
    (tmp_path / "bad.json").write_text("{not json")
    (tmp_path / "missing.json").write_text(json.dumps({"weights": [1.0]}))
    for name in ("bad.json", "missing.json", "nothere.json"):
        with pytest.raises(ValueError):
            load_portfolio(str(tmp_path / name))


def test_dataset_path_loads_the_file(tmp_path):
    path = str(tmp_path / "p.json")
    save_portfolio(generate_portfolio(4, 2), path)
    cfg = make_cfg(1000, 100, dataset_path=path, n_assets=99)    # file wins over n_assets
    assert len(MonteCarloProblem().generate_data(cfg)["weights"]) == 4


# ======================================================================
# B. Random numbers and seeds
# ======================================================================
def test_chunk_stream_is_the_spawned_child_of_the_seed():
    for k, child in enumerate(np.random.SeedSequence(42).spawn(6)):
        expected = np.random.Generator(np.random.PCG64(child)).standard_normal(5)
        assert np.array_equal(mc._rng(42, k).standard_normal(5), expected)


def test_chunk_is_deterministic_and_independent_of_other_chunks():
    s = build_settings(generate_portfolio(3, 0), 5000, seed=5)
    first = simulate_chunk((7, 700, 800), s)["values"]
    for other in range(7):                                        # run other chunks in between
        simulate_chunk((other, 0, 50), s)
    assert np.array_equal(first, simulate_chunk((7, 700, 800), s)["values"])
    assert not np.array_equal(first, simulate_chunk((8, 700, 800), s)["values"])
    s2 = build_settings(generate_portfolio(3, 0), 5000, seed=6)
    assert not np.array_equal(first, simulate_chunk((7, 700, 800), s2)["values"])


def test_in_chunk_mode_the_stream_belongs_to_the_chunk_id_not_to_the_range():
    s = build_settings(generate_portfolio(3, 0), 5000, seed=5)
    a = simulate_chunk((3, 0, 100), s)["values"]
    b = simulate_chunk((3, 900, 1000), s)["values"]
    assert np.array_equal(a, b)


def test_chunk_streams_are_uncorrelated():
    s = build_settings(generate_portfolio(3, 0), 5000, seed=5)
    a = simulate_chunk((0, 0, 100_000), s)["values"]
    b = simulate_chunk((1, 0, 100_000), s)["values"]
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.02


def test_drawing_in_sub_blocks_does_not_change_the_numbers(monkeypatch):
    s = build_settings(generate_portfolio(4, 0), 5000, seed=5)
    whole = simulate_chunk((2, 0, 2345), s)["values"]
    monkeypatch.setattr(mc, "_MAX_ROWS", 7)
    assert np.array_equal(whole, simulate_chunk((2, 0, 2345), s)["values"])


def test_portfolio_return_equals_weights_dot_correlated_asset_returns():
    m = generate_portfolio(4, 1)
    s = build_settings(m, 1000, seed=3)
    z = next(mc.draw_standard_normals(mc._rng(3, 5), 1000, 4))
    explicit = mc.asset_returns(z, m) @ m["weights"]              # weights . asset_returns
    assert np.allclose(explicit, simulate_chunk((5, 0, 1000), s)["values"], rtol=0, atol=1e-13)


def test_cholesky_gives_the_requested_correlation():
    m = generate_portfolio(3, 0)
    z = next(mc.draw_standard_normals(mc._rng(1, 0), 400_000, 3))
    returns = mc.asset_returns(z, m)
    assert np.allclose(np.cov(returns.T), m["cov"], atol=1e-3)
    assert np.allclose(returns.mean(axis=0), m["mu"], atol=2e-3)
    assert np.allclose(np.corrcoef(returns.T), m["corr"], atol=5e-3)


# ======================================================================
# C. Chunks, coverage and checks in the combiner
# ======================================================================
@pytest.mark.parametrize("n,size", [(10, 3), (10, 10), (10, 100), (1, 1), (10_001, 1000), (7, 1)])
def test_chunks_cover_everything_exactly_once(n, size):
    p = MonteCarloProblem()
    tasks = p.make_chunks(None, make_cfg(n, size))
    assert [t[0] for t in tasks] == list(range(len(tasks)))
    assert tasks[0][1] == 0 and tasks[-1][2] == n
    assert all(tasks[i][2] == tasks[i + 1][1] for i in range(len(tasks) - 1))
    assert sum(e - s for _, s, e in tasks) == n
    assert all(0 < e - s <= size for _, s, e in tasks)


def test_split_rejects_bad_chunk_size():
    with pytest.raises(ValueError):
        split_into_chunks(10, 0)


def test_combiner_detects_lost_duplicated_or_overlapping_chunks():
    s = build_settings(generate_portfolio(3, 0), 1000, seed=1)
    parts = simulate_local(s, [(0, 0, 400), (1, 400, 800), (2, 800, 1000)])
    combine_partials(parts, s)                                    # fine
    for broken in (parts[:2],                                     # a chunk was lost
                   parts + [parts[0]],                            # a chunk counted twice
                   [parts[0], parts[1], {**parts[2], "chunk_id": 9, "start": 700, "end": 1000,
                                         "n": 300}]):             # overlap
        with pytest.raises(ValueError):
            combine_partials(broken, s)


def test_chunk_must_be_a_triple_with_a_valid_range():
    s = build_settings(generate_portfolio(3, 0), 100, seed=1)
    for bad in [(0, 10), (0, 10, 10), (0, 10, 5), "abc", None]:
        with pytest.raises(ValueError):
            simulate_chunk(bad, s)


def test_count_helper_is_robust_to_floating_point():
    assert mc._count(100, 1.0) == 1 and mc._count(300, 1.0) == 3 and mc._count(1000, 1.0) == 10
    assert mc._count(1, 1.0) == 1 and mc._count(150, 1.0) == 2


# ======================================================================
# D. Combining the statistics
# ======================================================================
@pytest.mark.parametrize("var_level,worst_pct", [(0.95, 1.0), (0.99, 5.0), (0.90, 10.0), (0.975, 2.5)])
def test_combined_statistics_equal_numpy_on_the_whole_array(var_level, worst_pct):
    m = generate_portfolio(3, 0)
    n = 10_001
    s = build_settings(m, n, 4, var_level, worst_pct)
    chunks = [(i, a, b) for i, (a, b) in enumerate(split_into_chunks(n, 777))]
    parts = simulate_local(s, chunks)
    got = combine_partials(parts, s)
    allr = np.concatenate([p["values"] for p in parts])
    assert got["mean_return"] == pytest.approx(allr.mean(), rel=1e-12)
    assert got["std_return"] == pytest.approx(allr.std(ddof=1), rel=1e-9)
    assert got["prob_loss"] == (allr < 0).mean()
    assert got["var"] == pytest.approx(-np.percentile(allr, 100 * (1 - var_level)), rel=1e-12)
    w = math.ceil(round(n * worst_pct / 100, 9))
    assert got["worst_case_return"] == pytest.approx(np.sort(allr)[:w].mean(), rel=1e-12)
    assert got["worst_case_loss"] == -got["worst_case_return"]


@pytest.mark.parametrize("n,size", [(1, 1), (2, 1), (3, 2), (10, 3), (99, 10), (100, 100),
                                    (101, 7), (1000, 999), (5000, 333), (50_000, 4096)])
def test_tail_mode_gives_exactly_the_same_answer_as_full_mode(n, size):
    a = solve(n, size, tail_mode="full")["answer"]
    b = solve(n, size, tail_mode="tail")["answer"]
    same_stats(a, b, exact=True)


def test_tail_mode_sends_less_data_with_few_big_chunks_and_stays_exact():
    full = solve(200_000, 50_000, tail_mode="full")
    tail = solve(200_000, 50_000, tail_mode="tail")
    same_stats(full["answer"], tail["answer"])
    assert full["quality"]["values_sent"] == 200_000
    # every chunk sends its lowest K values, K = the 5% (+1) the final answer needs
    assert tail["quality"]["values_sent"] == 4 * tail_size(200_000, 0.95, 1.0) == 40_004
    assert tail["quality"]["values_sent"] < 0.25 * 200_000
    assert tail["quality"]["bytes_sent"] == 8 * tail["quality"]["values_sent"]
    assert tail_size(200_000, 0.95, 1.0) == 10_001
    # many small chunks (smaller than K): nothing to save, "tail" sends everything
    small = solve(200_000, 5_000, tail_mode="tail")
    assert small["quality"]["values_sent"] == 200_000
    same_stats(solve(200_000, 5_000, tail_mode="full")["answer"], small["answer"])


def test_result_does_not_depend_on_the_order_of_the_chunk_results():
    n = 20_000
    s = build_settings(generate_portfolio(3, 0), n, 2)
    parts = simulate_local(s, [(i, a, b) for i, (a, b) in enumerate(split_into_chunks(n, 999))])
    reference = combine_partials(parts, s)
    for seed in range(5):
        shuffled = parts[:]
        random.Random(seed).shuffle(shuffled)
        same_stats(reference, combine_partials(shuffled, s))


def test_smallest_datasets():
    for n in (1, 2, 3):
        r = solve(n, 1)["answer"]
        assert r["n_scenarios"] == n and math.isfinite(r["var"])
    one = solve(1, 5)["answer"]
    assert one["std_return"] == 0.0 and one["prob_loss"] in (0.0, 1.0)


# ======================================================================
# E. Accuracy against the exact formula
# ======================================================================
def test_analytic_reference_matches_a_huge_simulation():
    m = generate_portfolio(3, 0)
    ref = analytic_reference(m)
    r = solve(2_000_000, 500_000, tail_mode="tail")
    for k in STATS:
        assert r["answer"][k] == pytest.approx(ref[k], rel=0.02, abs=2e-3)
    assert_within_error(r, 2_000_000)


def test_error_shrinks_like_one_over_sqrt_n():
    rows, _ = run_accuracy_study(sizes=(1_000, 10_000, 100_000), seeds=tuple(range(1, 9)),
                                 chunk_size=50_000)
    sizes, rms, slopes = summarize(rows)
    for key in ("mean_return", "prob_loss", "var"):
        assert rms[key][0] > 3 * rms[key][2]                  # 100x more data: ~10x less error
        assert -0.8 < slopes[key] < -0.3, (key, slopes[key])


# ======================================================================
# F. Same results in every mode (chunking fixed)
# ======================================================================
@pytest.mark.parametrize("n,size", [(100_000, 12_500), (1_000_000, 125_000)])
@pytest.mark.parametrize("tail_mode", ["full", "tail"])
def test_three_modes_give_identical_statistics(n, size, tail_mode, dask_client):
    ref = solve(n, size, tail_mode=tail_mode)["answer"]
    pool = solve(n, size, PoolExecutor(2), tail_mode=tail_mode)["answer"]
    dask = solve(n, size, DaskExecutor(dask_client), tail_mode=tail_mode)["answer"]
    same_stats(ref, pool, exact=False)
    same_stats(ref, dask, exact=False)


def test_ten_million_simulations_in_all_modes(dask_client):
    n, size = 10_000_000, 1_000_000
    ref = solve(n, size)
    pool = solve(n, size, PoolExecutor(2))
    dask = solve(n, size, DaskExecutor(dask_client))
    same_stats(ref["answer"], pool["answer"], exact=False)
    same_stats(ref["answer"], dask["answer"], exact=False)
    assert_within_error(ref, n)


def test_one_worker_and_more_workers_than_chunks():
    ref = solve(10_000, 5_000)["answer"]                          # 2 chunks
    same_stats(ref, solve(10_000, 5_000, PoolExecutor(1))["answer"], exact=False)
    same_stats(ref, solve(10_000, 5_000, PoolExecutor(8))["answer"], exact=False)
    one_chunk = solve(10_000, 50_000)["answer"]                   # chunk bigger than the data
    same_stats(one_chunk, solve(10_000, 50_000, PoolExecutor(4))["answer"], exact=False)


@pytest.mark.parametrize("n,size", [(1009, 100), (1000, 7), (50, 1), (3, 2), (1, 1)])
def test_chunk_size_that_does_not_divide_the_data(n, size, dask_client):
    ref = solve(n, size)["answer"]
    same_stats(ref, solve(n, size, DaskExecutor(dask_client))["answer"], exact=False)
    assert ref["n_scenarios"] == n


def test_problem_function_can_be_pickled_for_processes_and_dask():
    import pickle
    s = build_settings(generate_portfolio(3, 0), 100, 1)
    assert pickle.loads(pickle.dumps(simulate_chunk)) is simulate_chunk
    pickle.loads(pickle.dumps(s))
    pickle.dumps(simulate_chunk((0, 0, 10), s))


# ======================================================================
# G. Changed chunking: agree within statistical error, not identical
# ======================================================================
@pytest.mark.parametrize("size", [100, 1_000, 10_000, 50_000])
def test_chunk_size_study_agrees_within_statistical_error(size):
    n = 200_000
    assert_within_error(solve(n, size, tail_mode="tail"), n)


def test_different_chunking_is_not_identical_by_design():
    a = solve(100_000, 1_000)["answer"]
    b = solve(100_000, 10_000)["answer"]
    assert a["mean_return"] != b["mean_return"]
    assert a["mean_return"] == pytest.approx(b["mean_return"], abs=1e-2)


def test_uneven_chunks_and_load_balancing_agree_within_statistical_error():
    n, size = 200_000, 5_000
    base = MonteCarloProblem().make_chunks(None, make_cfg(n, size))
    uneven = make_uneven(base, seed=11)
    assert max(e - s for _, s, e in uneven) >= 5 * size                  # really uneven
    balanced = rebalance(uneven, 4)
    for plan in (uneven, balanced):
        assert sum(e - s for _, s, e in plan) == n
        assert_within_error(solve(n, size, plan=plan, tail_mode="tail"), n)


@pytest.mark.parametrize("plan_kind", ["even", "uneven", "balanced", "uneven_balanced"])
def test_block_seeds_give_identical_statistics_for_any_chunking(plan_kind):
    """Optional upgrade: seed_mode='block' makes the numbers independent of the chunking."""
    n = 60_000
    reference = solve(n, 60_000, seed_mode="block", block_size=2_000)["answer"]   # one chunk
    base = MonteCarloProblem().make_chunks(None, make_cfg(n, 700))
    plan = {"even": base, "uneven": make_uneven(base, 3), "balanced": rebalance(base, 4),
            "uneven_balanced": rebalance(make_uneven(base, 3), 4)}[plan_kind]
    got = solve(n, 700, plan=plan, seed_mode="block", block_size=2_000)["answer"]
    same_stats(reference, got, exact=True)


def test_block_mode_numbers_do_not_depend_on_dataset_size():
    s_small = build_settings(generate_portfolio(3, 0), 5_000, 1, seed_mode="block", block_size=1_000)
    s_big = build_settings(generate_portfolio(3, 0), 50_000, 1, seed_mode="block", block_size=1_000)
    a = mc.chunk_returns(0, 0, 5_000, s_small)
    b = mc.chunk_returns(0, 0, 5_000, s_big)
    assert np.array_equal(a, b)


# ======================================================================
# H. Worker failure: rescheduled chunks keep their ids
# ======================================================================
def test_rescheduled_chunks_give_the_sequential_result():
    ex = RetryingExecutor(keep_chunk_id=True)
    got = solve(50_000, 3_000, ex)["answer"]
    assert ex.lost > 0
    same_stats(solve(50_000, 3_000)["answer"], got, exact=True)


def test_retrying_with_a_new_chunk_id_would_change_the_answer():
    n = 50_000
    s = build_settings(generate_portfolio(3, 0), n, 11)
    chunks = [(i, a, b) for i, (a, b) in enumerate(split_into_chunks(n, 3_000))]
    parts = simulate_local(s, chunks)
    wrong = [{**simulate_chunk((c[0] + 1000, c[1], c[2]), s), "chunk_id": c[0]} if c[0] % 3 == 0 else p
             for c, p in zip(chunks, parts)]
    assert combine_partials(wrong, s)["mean_return"] != combine_partials(parts, s)["mean_return"]


def test_real_dask_worker_killed_during_the_run_gives_the_sequential_result():
    distributed = pytest.importorskip("distributed")
    psutil = pytest.importorskip("psutil")
    n, size = 40_000, 5_000                                      # 8 chunks, each takes ~0.5 s
    cluster = distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=True,
                                       dashboard_address=":0")
    client = distributed.Client(cluster)
    try:
        s = build_settings(generate_portfolio(3, 0), n, 11, task_delay=0.5)
        chunks = [(i, a, b) for i, (a, b) in enumerate(split_into_chunks(n, size))]
        shared = client.scatter([s], broadcast=True)[0]
        futures = [client.submit(simulate_chunk, c, shared, pure=False) for c in chunks]
        time.sleep(0.8)                                          # tasks are running
        victim = sorted(client.run(os.getpid).values())[0]
        psutil.Process(victim).kill()                            # a worker dies mid-run
        parts = client.gather(futures)
    finally:
        client.close()
        cluster.close()
    s0 = {**s, "task_delay": 0.0}
    same_stats(combine_partials(simulate_local(s0, chunks), s0), combine_partials(parts, s0), exact=False)


# ======================================================================
# I. The seed-bug demo
# ======================================================================
def test_shared_seed_makes_every_chunk_identical_but_chunk_seeds_do_not():
    n, size = 40_000, 10_000
    chunks = [(i, a, b) for i, (a, b) in enumerate(split_into_chunks(n, size))]
    m = generate_portfolio(3, 0)
    bug = simulate_local(build_settings(m, n, 1, seed_mode="same"), chunks)
    good = simulate_local(build_settings(m, n, 1, seed_mode="chunk"), chunks)
    assert all(np.array_equal(bug[0]["values"], p["values"]) for p in bug)
    assert not any(np.array_equal(good[0]["values"], p["values"]) for p in good[1:])


def test_seed_bug_demo_shows_much_larger_errors():
    r = seed_bug_demo(n_total=200_000, chunk_size=10_000, seeds=range(1, 9))
    assert r["n_chunks"] == 20 and r["effective_scenarios_with_bug"] == 10_000
    for key in ("mean_return", "std_return", "prob_loss", "var"):
        assert r["error_ratio_bug_over_correct"][key] > 2.0, key


# ======================================================================
# J. Parameters and the Problem interface (Contract B)
# ======================================================================
def test_param_spec_and_defaults():
    spec = MonteCarloProblem.param_spec
    assert {"n_assets", "weights", "var_level", "worst_pct", "dataset_path"} <= set(spec)
    assert all({"type", "default", "label"} <= set(v) for v in spec.values())
    p = read_params(make_cfg(10, 5))
    assert p["n_assets"] == 3 and p["var_level"] == 0.95 and p["worst_pct"] == 1.0
    assert p["seed_mode"] == "chunk" and p["tail_mode"] == "full"
    assert MonteCarloProblem.name == "montecarlo"


def test_params_are_validated_and_unknown_params_ignored():
    assert read_params(make_cfg(10, 5, var_level=95))["var_level"] == pytest.approx(0.95)
    assert read_params(make_cfg(10, 5, n_assets="4"))["n_assets"] == 4
    read_params(make_cfg(10, 5, K=2, n_simulations=200, n_paths=1, dimensions=2))   # smoke params
    for bad in (dict(var_level=1.0), dict(var_level=0), dict(var_level=-0.5), dict(worst_pct=0),
                dict(worst_pct=101), dict(seed_mode="x"), dict(tail_mode="x"),
                dict(block_size=0), dict(task_delay=-1)):
        with pytest.raises(ValueError):
            read_params(make_cfg(10, 5, **bad))
    with pytest.raises(ValueError):
        read_params(make_cfg(10, 5, seed=-1))


def test_problem_run_reports_answer_quality_and_events():
    events = []
    mon = SimpleNamespace(event=lambda kind, info=None: events.append((kind, info)))
    problem, cfg = MonteCarloProblem(), make_cfg(10_000, 1_500, var_level=0.99, worst_pct=2.5)
    out = problem.run(LoopExecutor(), problem.generate_data(cfg), cfg, mon)
    a, q = out["answer"], out["quality"]
    assert a["var_level"] == 0.99 and a["worst_pct"] == 2.5 and a["n_scenarios"] == 10_000
    assert {"mean_return", "std_return", "prob_loss", "var", "worst_case_return",
            "worst_case_loss"} <= set(a)
    assert set(q["abs_error"]) == set(STATS) and q["n_chunks"] == 7
    assert [k for k, _ in events] == ["progress", "progress"]


def test_executor_chunk_plan_is_used_when_present():
    plan = [(0, 0, 3000), (1, 3000, 10_000)]
    out = solve(10_000, 100, plan=plan)
    assert out["quality"]["n_chunks"] == 2


def test_stop_request_is_not_swallowed():
    class Stopper(LoopExecutor):
        def map(self, func, chunks, shared=None):
            raise StopRequested("stop")
    with pytest.raises(StopRequested):
        solve(1000, 100, Stopper())


def test_task_delay_param_slows_each_task():
    t = time.perf_counter()
    solve(300, 100, task_delay=0.05)
    assert time.perf_counter() - t >= 0.15


# ======================================================================
# K. Through the controller (Contract A/B/C glue)
# ======================================================================
def _factory(executor_cls=LoopExecutor):
    def make(cfg=None, monitor=None, stop_event=None):
        return executor_cls()
    return make


def _config(**kw):
    base = dict(problem="montecarlo", mode="sequential", n_workers=1, chunk_size=2_000,
                scheduling="static", load_balancing=False, uneven_chunks=False, repetitions=1,
                seed=2026, dataset_size=20_000, params={})
    base.update(kw)
    return ExperimentConfig(**base)


def _answers(result):
    errors = [e for e in result.events if e.get("kind") == "experiment_error"]
    assert not errors, errors
    return [r["answer"] for r in result.answer["repetitions"]]


def test_registry_finds_the_problem():
    problem = registry.get_problem("montecarlo")
    assert problem.name == "montecarlo" and isinstance(problem, MonteCarloProblem)


def test_controller_runs_monte_carlo_and_result_is_json_serialisable():
    res = ExperimentController(executor_factory=_factory()).run(_config(repetitions=3))
    answers = _answers(res)
    assert len(answers) == 3 and all(a == answers[0] for a in answers)      # same seed, same answer
    assert res.chunk_plan[0] == (0, 0, 2_000) and res.chunk_plan[-1][2] == 20_000
    json.dumps(result_to_dict(res))


def test_controller_with_the_smoke_test_parameters():
    params = {"K": 2, "k": 2, "max_iter": 5, "dimensions": 2, "n_simulations": 200,
              "n_paths": 200, "n_steps": 10, "dataset_size": 120}
    res = ExperimentController(executor_factory=_factory()).run(
        _config(dataset_size=120, chunk_size=25, seed=2026, params=params))
    assert _answers(res)[0]["n_scenarios"] == 120


def test_controller_uneven_chunks_and_load_balancing_use_the_plan():
    n = 100_000
    plain = ExperimentController(executor_factory=_factory()).run(
        _config(dataset_size=n, chunk_size=2_500))
    for kw in (dict(uneven_chunks=True), dict(load_balancing=True),
               dict(uneven_chunks=True, load_balancing=True)):
        res = ExperimentController(executor_factory=_factory()).run(
            _config(dataset_size=n, chunk_size=2_500, n_workers=4, mode="multicore", **kw))
        plan = res.chunk_plan
        assert sum(e - s for _, s, e in plan) == n
        assert sorted(plan, key=lambda t: t[1])[0][1] == 0
        a = _answers(res)[0]
        assert a["n_scenarios"] == n
        assert abs(a["mean_return"] - _answers(plain)[0]["mean_return"]) < 0.005


def test_controller_reports_a_bad_portfolio_file_as_an_error_not_a_crash(tmp_path):
    res = ExperimentController(executor_factory=_factory()).run(
        _config(params={"dataset_path": str(tmp_path / "nothere.json")}))
    assert any(e.get("kind") == "experiment_error" for e in res.events)


@pytest.mark.parametrize("mode", ["sequential", "multicore", "distributed"])
def test_real_project_engines_give_the_same_statistics(mode):
    """Uses the engines of members 4 and 5 through the registry. Skips until they are merged."""
    try:
        registry.get_executor_factory(mode)
    except RuntimeError as exc:
        pytest.skip(f"{mode} engine not merged yet: {exc}")
    kw = dict(dataset_size=100_000, chunk_size=12_500, seed=5)
    ref = _answers(ExperimentController(executor_factory=_factory()).run(_config(**kw)))[0]
    real = ExperimentController().run(
        _config(mode=mode, n_workers=1 if mode == "sequential" else 2, **kw))
    same_stats(ref, _answers(real)[0], exact=False)
    assert real.chunk_plan and real.task_records is not None

