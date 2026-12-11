"""sequential.py - the reference executor: one process, simple and correct (Member 4)."""
import time

from controller.contracts import StopRequested
from processing.chunking import chunk_to_task
from processing.timing import timed_call, report_record


ExecutionStopped = StopRequested  # old name, kept so nothing breaks


class SequentialExecutor:
    def __init__(self, cfg=None, monitor=None, stop_event=None, **_ignored):
        self.cfg = cfg
        self.monitor = monitor
        self.stop_event = stop_event
        self.task_records = []
        self.iteration = 0
        self.chunk_plan = []
        self.startup_time = 0.0  # no pool to start; same attribute as the multi-core executor

    def map(self, func, chunks, shared=None):
        """Run func(chunk, shared) on every chunk, return results in chunk order."""
        chunks = list(chunks)
        self.iteration += 1
        submitted = time.time()
        results = []
        for i, chunk in enumerate(chunks):
            if self.stop_event is not None and self.stop_event.is_set():
                raise StopRequested()
            chunk_id = chunk_to_task(i, chunk)[0]
            result, rec = timed_call(func, chunk, shared, chunk_id=chunk_id, task_id=i,
                                     iteration=self.iteration, submitted=submitted)
            rec.received = time.time()
            self.task_records.append(rec)
            report_record(self.monitor, rec)
            results.append(result)
        return results

    # same interface as the multi-core executor, so the controller treats them alike
    def start(self, data=None):
        """The controller calls executor.start(data); nothing to start here."""
        return self

    def set_chunk_plan(self, plan):
        """The controller tells the executor which (chunk_id, start, end) plan it is running."""
        self.chunk_plan = list(plan)

    def close(self):
        pass

    def terminate(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
