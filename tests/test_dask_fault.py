
import threading
import time

from processing.distributed_engine import DaskExecutor
from monitoring.monitor import Monitor


def slow_sum_range(chunk, shared):
    time.sleep(2)
    start, end = chunk
    return sum(range(start, end))


def test_dask_recovers_after_worker_failure():
    monitor = Monitor(use_queue=False)

    ex = DaskExecutor(
        n_workers=2,
        scheduling="dynamic",
        monitor=monitor,
    )

    kill_errors = []

    ex.start()

    try:
        def kill_worker():
            try:
                ex.trigger_failure()
            except Exception as error:
                kill_errors.append(error)

        timer = threading.Timer(0.5, kill_worker)
        timer.start()

        chunks = [
            (i * 100, (i + 1) * 100)
            for i in range(8)
        ]

        results = ex.map(slow_sum_range, chunks)

        timer.join(timeout=10)

        expected = [
            sum(range(start, end))
            for start, end in chunks
        ]

        events = monitor.events
        event_kinds = [
            event["kind"]
            for event in events
        ]

        print("Results are correct:", results == expected)
        print("Worker kill errors:", kill_errors)
        print("Worker down detected:", "worker_down" in event_kinds)
        print("Worker up detected:", "worker_up" in event_kinds)
        print("Failure triggered:", "failure_triggered" in event_kinds)
        print("Monitor events:", event_kinds)

        assert results == expected
        assert len(results) == 8
        assert not kill_errors
        assert "worker_down" in event_kinds
        assert "worker_up" in event_kinds
        assert "failure_triggered" in event_kinds

    finally:
        ex.close()
