"""Run from the project root:  python -m pytest tests/test_processing.py -q
//// تل(Member 4's tests; member 5 adds the Dask ones in the same file.)"""
import threading
import time

import pytest

from processing.chunking import make_ranges, check_ranges
from processing.multiprocessing_engine import MultiprocessingExecutor
from controller.contracts import StopRequested, TaskRecord
from processing.sequential import SequentialExecutor
from scheduling.load_balancer import make_uneven, rebalance


# ---- chunk functions must be top-level so multiprocessing can pickle them ----
def sum_range(chunk, shared):
    s, e = chunk
    return sum(range(s, e)) * (shared or 1)


def slow_range(chunk, shared):
    time.sleep(0.2)
    return chunk[1] - chunk[0]


# ---------------- chunking ----------------
@pytest.mark.parametrize("total,size", [(10, 3), (10, 5), (10, 100), (1, 1), (0, 5), (1000, 7)])
def test_make_ranges_cover_exactly(total, size):
    r = make_ranges(total, size)
    assert check_ranges(r, total)
    assert sum(e - s for s, e in r) == total


def test_make_ranges_bad_input():
    with pytest.raises(ValueError):
        make_ranges(10, 0)
    with pytest.raises(ValueError):
        check_ranges([(0, 5), (6, 10)], 10)  # gap
    with pytest.raises(ValueError):
        check_ranges([(0, 6), (5, 10)], 10)  # overlap


# ---------------- sequential ----------------
def test_sequential_order_and_records():
    ex = SequentialExecutor()
    out = ex.map(sum_range, make_ranges(10, 3), shared=2)
    assert out == [sum(range(s, e)) * 2 for s, e in make_ranges(10, 3)]
    assert len(ex.task_records) == 4 and all(r.status == "ok" for r in ex.task_records)


# ---------------- multi-core == sequential ----------------
@pytest.mark.parametrize("scheduling", ["static", "dynamic"])
@pytest.mark.parametrize("workers,total,size", [
    (1, 1000, 100),    # one worker
    (4, 300, 100),     # more workers than chunks (3 chunks, 4 workers)
    (3, 1003, 100),    # chunk size does not divide the data
    (2, 5, 100),       # very small dataset (1 chunk)
    (2, 20000, 50),    # many small chunks
])
def test_multicore_matches_sequential(scheduling, workers, total, size):
    chunks = make_ranges(total, size)
    expected = SequentialExecutor().map(sum_range, chunks, shared=3)
    with MultiprocessingExecutor(n_workers=workers, scheduling=scheduling) as ex:
        got = ex.map(sum_range, chunks, shared=3)
        got2 = ex.map(sum_range, chunks, shared=3)  # pool is reused across calls (K-Means iterations)
        assert len(ex.task_records) == 2 * len(chunks)
    assert got == expected and got2 == expected


def test_no_chunk_lost_or_counted_twice():
    chunks = make_ranges(1003, 100)
    with MultiprocessingExecutor(n_workers=3, scheduling="static") as ex:
        got = ex.map(lambda_free_len, chunks)
    assert sum(got) == 1003


def lambda_free_len(chunk, shared):
    return chunk[1] - chunk[0]


# ---------------- Stop ----------------
def test_stop_terminates_cleanly():
    stop = threading.Event()
    ex = MultiprocessingExecutor(n_workers=2, scheduling="dynamic", stop_event=stop)
    threading.Timer(0.3, stop.set).start()
    t0 = time.time()
    with pytest.raises(StopRequested):
        ex.map(slow_range, make_ranges(400, 10))  # 40 chunks * 0.2 s would take ~4 s
    assert time.time() - t0 < 2.5
    assert ex._pool is None


# ---------------- full pipeline with member 6's real schedulers ----------------
def sum_task(chunk, shared):
    chunk_id, s, e = chunk
    return chunk_id, sum(range(s, e))


@pytest.mark.parametrize("scheduling", ["static", "dynamic"])
@pytest.mark.parametrize("uneven,balance", [(False, False), (True, False), (True, True), (False, True)])
def test_pipeline_make_ranges_uneven_rebalance(scheduling, uneven, balance):
    total, workers = 5000, 3
    tasks = [(i, s, e) for i, (s, e) in enumerate(make_ranges(total, 100))]
    if uneven:
        tasks = make_uneven(tasks, seed=42)
    if balance:
        tasks = rebalance(tasks, workers)
    expected = SequentialExecutor().map(sum_task, tasks)
    with MultiprocessingExecutor(n_workers=workers, scheduling=scheduling) as ex:
        got = ex.map(sum_task, tasks)
    assert got == expected                                  # same as sequential
    assert [r[0] for r in got] == [t[0] for t in tasks]     # chunk_ids preserved (Monte Carlo seeds)
    assert sum(r[1] for r in got) == sum(range(total))      # no point lost or counted twice


# ---------------- worker data via initializer (like member 2's _DATA) ----------------
_DATA = None


def init_worker(data):
    global _DATA
    _DATA = data


def sum_from_data(chunk, shared):
    start, end = chunk[-2], chunk[-1]   # accepts (start, end) or (chunk_id, start, end)
    return sum(_DATA[start:end])


@pytest.mark.parametrize("method", [None, "spawn"])  # "spawn" = what Windows does
def test_initializer_loads_data_once_per_worker(method):
    data = list(range(1000))
    chunks = [(i, s, e) for i, (s, e) in enumerate(make_ranges(1000, 130))]
    with MultiprocessingExecutor(n_workers=2, scheduling="dynamic", initializer=init_worker,
                                 initargs=(data,), start_method=method) as ex:
        got = ex.map(sum_from_data, chunks)
    assert got == [sum(data[s:e]) for _, s, e in chunks]


# ---------------- monitor hookup (member 7's record_task / worker_up) ----------------
class FakeMonitor:
    def __init__(self):
        self.records, self.ups = [], []

    def record_task(self, rec):
        self.records.append(rec)

    def worker_up(self, wid):
        self.ups.append(wid)


def test_monitor_gets_every_task_and_workers():
    mon = FakeMonitor()
    chunks = make_ranges(600, 100)
    with MultiprocessingExecutor(n_workers=2, scheduling="static", monitor=mon) as ex:
        ex.map(sum_range, chunks)
        ex.map(sum_range, chunks)
    assert len(mon.records) == 12
    assert {r.iteration for r in mon.records} == {1, 2}
    assert all(r.status == "ok" and r.end >= r.start >= r.submitted for r in mon.records)
    assert len(set(mon.ups)) == 2   # each worker announced once at pool start
    assert all(isinstance(r, TaskRecord) for r in mon.records)  # the real contract class


def test_startup_time_measured_before_first_map():
    ex = MultiprocessingExecutor(n_workers=2)
    assert ex.startup_time == 0.0
    ex.start()
    try:
        assert ex.startup_time > 0.0
        t = ex.startup_time
        ex.map(sum_range, make_ranges(100, 10))
        assert ex.startup_time == t          # map() does not restart the pool
    finally:
        ex.close()
    assert SequentialExecutor().startup_time == 0.0


# ---------------- controller-facing calls: start(data), set_chunk_plan(plan) ----------------
def test_controller_calls_start_with_data_and_set_chunk_plan():
    plan = [(0, 0, 50), (1, 50, 100)]
    seq = SequentialExecutor()
    assert seq.start("some data") is seq
    seq.set_chunk_plan(plan)
    assert seq.chunk_plan == plan
    with MultiprocessingExecutor(n_workers=2) as ex:
        assert ex.start("some data") is ex      # already started: harmless
        ex.set_chunk_plan(plan)
        assert ex.chunk_plan == plan
        assert ex.map(sum_range, [(0, 50), (50, 100)]) == [sum(range(0, 50)), sum(range(50, 100))]

# ---------------- Dask distributed (Member 5) ----------------
from processing.distributed_engine import DaskExecutor


@pytest.mark.parametrize("scheduling", ["static", "dynamic"])
def test_dask_matches_sequential(scheduling):
    chunks = make_ranges(1000, 100)
    expected = SequentialExecutor().map(sum_range, chunks, shared=3)

    from controller.contracts import ExperimentConfig

    cfg = ExperimentConfig(
        mode="distributed",
        n_workers=2,
        scheduling=scheduling,
    )

    with DaskExecutor(cfg=cfg) as ex:
        got = ex.map(sum_range, chunks, shared=3)
        got2 = ex.map(sum_range, chunks, shared=3)

        assert got == expected
        assert got2 == expected
        assert len(ex.task_records) == 2 * len(chunks)
        assert all(r.status == "ok" for r in ex.task_records)


def test_dask_preserves_chunk_ids():
    tasks = [
        (10, 0, 10),
        (20, 10, 20),
        (30, 20, 30),
    ]

    expected = SequentialExecutor().map(sum_task, tasks)

    with DaskExecutor(n_workers=2) as ex:
        got = ex.map(sum_task, tasks)

    assert got == expected
    assert [r[0] for r in got] == [10, 20, 30]


def test_dask_monitor_gets_every_task():
    mon = FakeMonitor()
    chunks = make_ranges(600, 100)

    with DaskExecutor(n_workers=2, monitor=mon) as ex:
        ex.map(sum_range, chunks)
        ex.map(sum_range, chunks)

    assert len(mon.records) == 12
    assert {r.iteration for r in mon.records} == {1, 2}
    assert all(r.status == "ok" for r in mon.records)
    assert len(set(mon.ups)) == 2
    assert all(isinstance(r, TaskRecord) for r in mon.records)


def test_dask_startup_and_cluster_reuse():
    ex = DaskExecutor(n_workers=2)

    assert ex.startup_time == 0.0

    ex.start()

    try:
        assert ex.startup_time > 0.0

        startup = ex.startup_time

        ex.map(sum_range, make_ranges(100, 10))
        ex.map(sum_range, make_ranges(100, 10))

        assert ex.startup_time == startup
        assert len(ex.task_records) == 20
    finally:
        ex.close()

    assert ex.client is None
    assert ex.cluster is None


def test_dask_controller_interface():
    plan = [(0, 0, 50), (1, 50, 100)]

    ex = DaskExecutor(n_workers=2)

    try:
        assert ex.start("some data") is ex

        ex.set_chunk_plan(plan)

        assert ex.chunk_plan == plan

        result = ex.map(sum_range, [(0, 50), (50, 100)])

        assert result == [
            sum(range(0, 50)),
            sum(range(50, 100)),
        ]
    finally:
        ex.close()
