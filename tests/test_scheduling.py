"""Tests for the scheduling functions (Contract D, Member 6). No engines needed.

    python -m pytest -q tests/test_scheduling.py

A task is (chunk_id, start, end) and its cost is end - start. The controller
builds the plan in this order: make_ranges -> make_uneven (if uneven_chunks)
-> rebalance (if load_balancing).
"""
import pytest

from processing.chunking import check_ranges, make_ranges
from scheduling.dynamic_scheduler import dynamic_order
from scheduling.load_balancer import make_uneven, rebalance
from scheduling.static_scheduler import static_assign


# ---------------------------------------------------------------- helpers
def tasks_for(total, chunk_size):
    """The controller's first step: ranges -> (chunk_id, start, end) tasks."""
    return [(i, s, e) for i, (s, e) in enumerate(make_ranges(total, chunk_size))]


def assert_covers(tasks, total):
    """Ranges cover 0..total exactly (no gap, no overlap) and the chunk ids are unique."""
    ids = [t[0] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    ranges = sorted((s, e) for _, s, e in tasks)
    assert check_ranges(ranges, total)


def cost(task):
    return task[2] - task[1]


SIZES = [(1, 1), (10, 3), (100, 10), (1000, 7), (10_001, 100), (5000, 50)]


# ---------------------------------------------------------- static_assign
@pytest.mark.parametrize("total,size", SIZES)
@pytest.mark.parametrize("workers", [1, 2, 3, 4, 8])
def test_static_assigns_every_chunk_exactly_once(total, size, workers):
    tasks = tasks_for(total, size)
    plan = static_assign(tasks, workers)
    assert len(plan) == workers                      # one list per worker
    flat = [cid for ids in plan for cid in ids]
    assert sorted(flat) == sorted(t[0] for t in tasks)


def test_static_one_worker_gets_everything():
    tasks = tasks_for(100, 7)
    assert static_assign(tasks, 1) == [[t[0] for t in tasks]]


def test_static_more_workers_than_chunks():
    tasks = tasks_for(10, 5)                         # 2 chunks, 6 workers
    plan = static_assign(tasks, 6)
    assert len(plan) == 6
    assert sorted(cid for ids in plan for cid in ids) == [0, 1]
    assert sum(1 for ids in plan if not ids) == 4    # idle workers get an empty list


def test_static_empty_task_list():
    assert static_assign([], 3) == [[], [], []]


def test_static_spreads_chunks_evenly_by_count():
    plan = static_assign(tasks_for(1000, 10), 4)     # 100 chunks
    assert sorted(len(ids) for ids in plan) == [25, 25, 25, 25]


def test_static_duplicate_ids_raise():
    with pytest.raises(ValueError):
        static_assign([(0, 0, 5), (0, 5, 10)], 2)


@pytest.mark.parametrize("workers", [0, -1])
def test_static_needs_at_least_one_worker(workers):
    with pytest.raises(ValueError):
        static_assign(tasks_for(10, 5), workers)


def test_static_rejects_non_triples():
    with pytest.raises(ValueError):
        static_assign([(0, 10)], 2)


# ---------------------------------------------------------- dynamic_order
@pytest.mark.parametrize("total,size", SIZES)
def test_dynamic_queues_every_chunk_exactly_once(total, size):
    tasks = tasks_for(total, size)
    order = dynamic_order(tasks)
    assert sorted(order) == sorted(t[0] for t in tasks)
    assert len(order) == len(set(order))


def test_dynamic_keeps_the_ids_given_after_rebalance():
    """After rebalance the ids are renumbered; dynamic_order must use the new ids."""
    plan = rebalance(make_uneven(tasks_for(2000, 20), seed=1), 4)
    assert sorted(dynamic_order(plan)) == sorted(t[0] for t in plan)


def test_dynamic_empty_task_list():
    assert dynamic_order([]) == []


def test_dynamic_duplicate_ids_raise():
    with pytest.raises(ValueError):
        dynamic_order([(3, 0, 5), (3, 5, 10)])


def test_dynamic_rejects_non_triples():
    with pytest.raises(ValueError):
        dynamic_order([(0, 10)])


# ------------------------------------------------------------ make_uneven
@pytest.mark.parametrize("total,size", SIZES + [(0, 5)])
@pytest.mark.parametrize("seed", [0, 1, 42])
def test_uneven_still_covers_everything(total, size, seed):
    tasks = tasks_for(total, size)
    uneven = make_uneven(tasks, seed)
    if total == 0:
        assert uneven == []
        return
    assert_covers(uneven, total)
    assert len(uneven) <= len(tasks)


@pytest.mark.parametrize("seed", [0, 7, 2026])
def test_uneven_is_deterministic(seed):
    tasks = tasks_for(10_000, 100)
    assert make_uneven(tasks, seed) == make_uneven(tasks, seed)
    assert make_uneven(list(reversed(tasks)), seed) == make_uneven(tasks, seed)  # input order does not matter


def test_uneven_seed_changes_the_plan():
    tasks = tasks_for(10_000, 100)
    plans = {tuple(make_uneven(tasks, seed)) for seed in range(5)}
    assert len(plans) > 1


@pytest.mark.parametrize("n_chunks", [20, 50, 100, 400])
@pytest.mark.parametrize("seed", [0, 1, 42])
def test_uneven_makes_a_few_chunks_5_to_10_times_larger(n_chunks, seed):
    base = 100
    uneven = make_uneven(tasks_for(n_chunks * base, base), seed)
    factors = [cost(t) // base for t in uneven]
    assert all(cost(t) % base == 0 for t in uneven)      # made of whole original chunks
    big = [f for f in factors if f > 1]
    assert big, "no large chunk was created"
    assert all(5 <= f <= 10 for f in big)                # large ones are 5-10x
    assert len(big) <= max(1, n_chunks // 10)            # only a few of them
    assert factors.count(1) > len(big)                   # most chunks stay normal


@pytest.mark.parametrize("n_chunks", [1, 2, 3, 4, 5])
def test_uneven_with_too_few_chunks_keeps_coverage(n_chunks):
    uneven = make_uneven(tasks_for(n_chunks * 10, 10), seed=3)
    assert_covers(uneven, n_chunks * 10)


# -------------------------------------------------------------- rebalance
@pytest.mark.parametrize("total,size", SIZES)
@pytest.mark.parametrize("workers", [1, 2, 4, 16])
def test_rebalance_still_covers_everything(total, size, workers):
    tasks = tasks_for(total, size)
    assert_covers(rebalance(tasks, workers), total)
    assert_covers(rebalance(make_uneven(tasks, 5), workers), total)


@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize("workers", [2, 4, 8])
def test_rebalance_splits_the_large_chunks(seed, workers):
    tasks = tasks_for(20_000, 100)                       # 200 equal chunks
    uneven = make_uneven(tasks, seed)
    balanced = rebalance(uneven, workers)
    assert max(map(cost, uneven)) >= 5 * 100             # make_uneven made big chunks
    assert max(map(cost, balanced)) <= 100               # rebalance cut them back down
    assert len(balanced) >= len(uneven)


def test_rebalance_one_worker():
    tasks = make_uneven(tasks_for(5000, 50), seed=2)
    assert_covers(rebalance(tasks, 1), 5000)


def test_rebalance_more_workers_than_chunks():
    tasks = tasks_for(30, 10)                            # 3 chunks, 16 workers
    balanced = rebalance(tasks, 16)
    assert_covers(balanced, 30)


def test_rebalance_empty_task_list():
    assert rebalance([], 4) == []


@pytest.mark.parametrize("workers", [0, -2])
def test_rebalance_needs_at_least_one_worker(workers):
    with pytest.raises(ValueError):
        rebalance(tasks_for(10, 5), workers)


def test_rebalance_is_deterministic():
    tasks = make_uneven(tasks_for(10_000, 100), seed=9)
    assert rebalance(tasks, 4) == rebalance(tasks, 4)


# ------------------------------------------- the controller's whole pipeline
@pytest.mark.parametrize("total,size", [(1000, 7), (10_001, 100), (50_000, 1000)])
@pytest.mark.parametrize("uneven,balance", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("workers", [1, 3, 8])
def test_pipeline_then_both_schedulers(total, size, uneven, balance, workers):
    plan = tasks_for(total, size)
    if uneven:
        plan = make_uneven(plan, 42)
    if balance:
        plan = rebalance(plan, workers)
    assert_covers(plan, total)
    ids = sorted(t[0] for t in plan)
    assert sorted(cid for w in static_assign(plan, workers) for cid in w) == ids
    assert sorted(dynamic_order(plan)) == ids


def test_dynamic_keeps_the_order_it_is_given():
    tasks = [(3, 30, 40), (1, 10, 20), (2, 20, 30), (0, 0, 10)]
    assert dynamic_order(tasks) == [3, 1, 2, 0]


def test_rebalance_puts_the_biggest_pieces_first():
    tasks = [(0, 0, 100), (1, 100, 200), (2, 200, 1200)]      # the big chunk is LAST by range
    costs = [cost(t) for t in rebalance(tasks, 4)]
    assert costs == sorted(costs, reverse=True)
