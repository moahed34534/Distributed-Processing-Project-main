"""multiprocessing_engine.py - multi-core executor .

- ONE Pool is created and reused across map() calls (K-Means calls map once per iteration).
- Big data is loaded once per worker with `initializer` / `initargs` (agree the details with member 2).
- Scheduling: static  -> static_assign: one job per worker, with that worker's chunk list
              dynamic -> dynamic_order + imap_unordered(chunksize=1): a free worker takes the next chunk
- rebalance() is NOT called here: the controller already applies make_ranges -> make_uneven -> rebalance
  (confirm with member 1 so it is not applied twice).
- startup_time: call start() BEFORE the timer starts, then copy executor.startup_time into RunResult.startup_time.
- Windows: create the executor under `if __name__ == "__main__":` and keep chunk functions top-level.
"""
import multiprocessing as mp
import os
import time

from controller.contracts import StopRequested
from processing.chunking import chunk_to_task
from processing.timing import timed_call, report_record

from scheduling.static_scheduler import static_assign
from scheduling.dynamic_scheduler import dynamic_order


def _noop(_):
    return None


def _run_one(job):
    func, idx, chunk, chunk_id, shared, iteration, submitted = job
    result, rec = timed_call(func, chunk, shared, chunk_id=chunk_id, task_id=idx,
                             iteration=iteration, submitted=submitted)
    return idx, result, rec


def _run_batch(batch):
    return [_run_one(job) for job in batch]


class MultiprocessingExecutor:
    def __init__(self, cfg=None, monitor=None, stop_event=None,
                 n_workers=None, scheduling=None, initializer=None, initargs=(), start_method=None):
        self.cfg = cfg
        self.monitor = monitor
        self.stop_event = stop_event
        self.n_workers = int(n_workers or getattr(cfg, "n_workers", 0) or os.cpu_count() or 1)
        self.scheduling = scheduling or getattr(cfg, "scheduling", "dynamic")
        if self.scheduling not in ("static", "dynamic"):
            raise ValueError("scheduling must be 'static' or 'dynamic'")
        self.initializer = initializer
        self.initargs = initargs
        self.start_method = start_method  # None = OS default; 'spawn' = Windows behaviour
        self.task_records = []
        self.iteration = 0
        self.chunk_plan = []
        self.startup_time = 0.0  # seconds to start the pool + run initializers (-> RunResult.startup_time)
        self._pool = None

    # ---------- pool lifetime ----------
    def start(self, data=None):
        """Start the pool. `data` is accepted because the controller calls start(data); it is not used here
        (worker data goes through initializer/initargs)."""
        if self._pool is None:
            t0 = time.perf_counter()
            ctx = mp.get_context(self.start_method)
            self._pool = ctx.Pool(self.n_workers, initializer=self.initializer, initargs=self.initargs)
            # warm-up: wait until the workers are really up (and their initializer has run),
            # so startup cost is measured here and not hidden inside the first map()
            self._pool.map(_noop, range(self.n_workers), chunksize=1)
            self.startup_time = time.perf_counter() - t0
            self._announce_workers()
        return self

    def set_chunk_plan(self, plan):
        """The controller tells the executor which (chunk_id, start, end) plan it is running."""
        self.chunk_plan = list(plan)

    def _announce_workers(self):
        """Tell the monitor about the workers right away (not only after their first finished task)."""
        if self.monitor is None or not hasattr(self.monitor, "worker_up"):
            return
        try:
            pids = [p.pid for p in self._pool._pool]
        except Exception:
            return
        for pid in pids:
            self.monitor.worker_up(str(pid))

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def terminate(self):
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:
            self.terminate()

    # ---------- the main method (Contract C) ----------
    def map(self, func, chunks, shared=None):
        """Run func(chunk, shared) on every chunk. Results come back in chunk order."""
        chunks = list(chunks)
        if not chunks:
            return []
        self.iteration += 1
        self.start()

        tasks = [chunk_to_task(i, c) for i, c in enumerate(chunks)]
        id_to_idx = {t[0]: i for i, t in enumerate(tasks)}
        if len(id_to_idx) != len(tasks):
            raise ValueError("chunk_ids must be unique")
        submitted = time.time()

        def job(idx):
            return (func, idx, chunks[idx], tasks[idx][0], shared, self.iteration, submitted)

        if self.scheduling == "static":
            plan = static_assign(tasks, self.n_workers)
            batches = [[job(id_to_idx[cid]) for cid in ids] for ids in plan if ids]
            iterator = self._pool.imap_unordered(_run_batch, batches, chunksize=1)
            n_items = len(batches)
        else:
            order = dynamic_order(tasks)
            jobs = [job(id_to_idx[cid]) for cid in order]
            iterator = self._pool.imap_unordered(_run_one, jobs, chunksize=1)
            n_items = len(jobs)

        results = [None] * len(chunks)
        done = set()
        try:
            for _ in range(n_items):
                item = self._next(iterator)
                for idx, result, rec in (item if self.scheduling == "static" else [item]):
                    rec.received = time.time()
                    self.task_records.append(rec)
                    report_record(self.monitor, rec)
                    results[idx] = result
                    done.add(idx)
        except BaseException:
            self.terminate()  # Stop pressed or a worker crashed: never leave a half-busy pool
            raise

        if len(done) != len(chunks):  # scheduler bug: chunk lost or duplicated
            self.terminate()
            raise RuntimeError(f"{len(chunks) - len(done)} chunk(s) were not executed exactly once")
        return results

    def _next(self, iterator):
        """Wait for the next result, but stay responsive to stop_event."""
        while True:
            if self.stop_event is not None and self.stop_event.is_set():
                raise StopRequested()
            try:
                return iterator.next(timeout=0.1)
            except mp.TimeoutError:
                continue

