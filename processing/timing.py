"""timing.py - timed_call: run one chunk and produce a TaskRecord (Member 4).
Members 4 and 5 both use it, so the timeline chart is the same for every mode."""
import os
import time

from controller.contracts import TaskRecord


def timed_call(func, chunk, shared=None, chunk_id=0, task_id=0, iteration=0, submitted=None):
    """Run func(chunk, shared). Return (result, TaskRecord). Wall-clock time, so workers are comparable."""
    start = time.time()
    result = func(chunk, shared)
    end = time.time()
    rec = TaskRecord(
        task_id=task_id,
        chunk_id=chunk_id,
        iteration=iteration,
        worker_id=str(os.getpid()),
        submitted=start if submitted is None else submitted,
        start=start,
        end=end,
        received=end,  # the executor overwrites this when the result arrives
        status="ok",
    )
    return result, rec


def report_record(monitor, rec):
    """Send one TaskRecord to the monitor (if there is one).
    Member 7's record_task already emits worker_up from the record's worker_id."""
    if monitor is not None and hasattr(monitor, "record_task"):
        monitor.record_task(rec)

