
import os
import time

from distributed import Client, LocalCluster, wait, get_worker

from controller.contracts import StopRequested, TaskRecord
from processing.chunking import chunk_to_task
from processing.timing import timed_call, report_record
from scheduling.static_scheduler import static_assign
from scheduling.dynamic_scheduler import dynamic_order


def _run_dask_task(func, idx, chunk, chunk_id, shared, iteration, submitted):
    result, record = timed_call(
        func,
        chunk,
        shared,
        chunk_id=chunk_id,
        task_id=idx,
        iteration=iteration,
        submitted=submitted,
    )

    record.worker_id = get_worker().address

    return result, record


class DaskExecutor:

    def __init__(
        self,
        cfg=None,
        monitor=None,
        stop_event=None,
        n_workers=None,
        scheduling=None,
    ):
        self.cfg = cfg
        self.monitor = monitor
        self.stop_event = stop_event

        self.n_workers = int(
            n_workers if n_workers is not None
            else getattr(cfg, "n_workers", 2)
        )

        self.scheduling = (
            scheduling if scheduling is not None
            else getattr(cfg, "scheduling", "dynamic")
        )

        if self.n_workers < 1:
            raise ValueError("n_workers must be at least 1")

        if self.scheduling not in ("static", "dynamic"):
            raise ValueError("scheduling must be 'static' or 'dynamic'")

        self.cluster = None
        self.client = None
        self.task_records = []
        self.chunk_plan = []
        self.iteration = 0
        self.startup_time = 0.0
        self._worker_pids = {}
        self._active_futures = []

    def start(self, data=None):
        if self.client is not None:
            return self

        started = time.perf_counter()

        self.cluster = LocalCluster(
            n_workers=self.n_workers,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
        )

        self.client = Client(self.cluster)
        self.startup_time = time.perf_counter() - started
        self._refresh_workers()

        return self

    def set_chunk_plan(self, plan):
        self.chunk_plan = list(plan)

    def trigger_failure(self, worker_id=None):
        if self.cluster is None or self.client is None:
            raise RuntimeError("Dask cluster is not running")

        workers = self.client.scheduler_info()["workers"]

        if not workers:
            raise RuntimeError("No active workers available")

        worker_pids = self.client.run(os.getpid)

        if worker_id is None:
            target_address = next(iter(workers))
        elif worker_id in workers:
            target_address = worker_id
        else:
            target_address = next(
                (
                    address
                    for address, pid in worker_pids.items()
                    if str(pid) == str(worker_id)
                ),
                None,
            )

        if target_address is None:
            raise ValueError(f"Worker not found: {worker_id}")

        target_pid = worker_pids[target_address]

        nanny = next(
            (
                item
                for item in self.cluster.workers.values()
                if item.process is not None
                and item.process.pid == target_pid
            ),
            None,
        )

        if nanny is None:
            raise RuntimeError("Worker process not found")

        if self.monitor is not None and hasattr(self.monitor, "event"):
            self.monitor.event(
                "failure_triggered",
                {
                    "worker_id": target_address,
                    "pid": target_pid,
                },
            )

        self.cluster.sync(nanny.process.kill)

        return target_pid

    def _refresh_workers(self):
        if self.client is None:
            return []

        try:
            active_workers = self.client.scheduler_info()["workers"]
            current_pids = self.client.run(os.getpid)
        except Exception:
            return []

        current = {
            address: str(current_pids[address])
            for address in active_workers
            if address in current_pids
        }

        lost = []

        for address, pid in list(self._worker_pids.items()):
            if address not in current or current[address] != pid:
                lost.append(address)

                if self.monitor is not None:
                    if hasattr(self.monitor, "worker_down"):
                        self.monitor.worker_down(address)

                    if hasattr(self.monitor, "event"):
                        self.monitor.event(
                            "worker_lost",
                            {
                                "worker_id": address,
                                "pid": pid,
                            },
                        )

                del self._worker_pids[address]

        for address, pid in current.items():
            if address not in self._worker_pids:
                self._worker_pids[address] = pid

                if self.monitor is not None:
                    if hasattr(self.monitor, "worker_up"):
                        self.monitor.worker_up(address)

        return lost

    def _report_retry(
        self,
        task_id,
        chunk_id,
        iteration,
        worker_id,
        submitted,
    ):
        now = time.time()

        record = TaskRecord(
            task_id=task_id,
            chunk_id=chunk_id,
            iteration=iteration,
            worker_id=str(worker_id),
            submitted=submitted,
            start=0.0,
            end=0.0,
            received=now,
            status="retried",
        )

        self.task_records.append(record)
        report_record(self.monitor, record)

    def _report_failed(self, task_id, chunk_id, submitted):
        now = time.time()

        record = TaskRecord(
            task_id=task_id,
            chunk_id=chunk_id,
            iteration=self.iteration,
            worker_id="",
            submitted=submitted,
            start=now,
            end=now,
            received=now,
            status="failed",
        )

        self.task_records.append(record)
        report_record(self.monitor, record)

    def map(self, func, chunks, shared=None):
        chunks = list(chunks)

        if not chunks:
            return []

        self.start()
        self.iteration += 1

        tasks = [
            chunk_to_task(index, chunk)
            for index, chunk in enumerate(chunks)
        ]

        chunk_ids = [task[0] for task in tasks]

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("chunk_ids must be unique")

        submitted = time.time()

        shared_data = shared

        if shared is not None:
            shared_data = self.client.scatter(
                shared,
                broadcast=True,
                hash=False,
            )

        worker_addresses = list(
            self.client.scheduler_info()["workers"]
        )

        if not worker_addresses:
            raise RuntimeError("No Dask workers are available")

        if self.scheduling == "static":
            assignments = static_assign(tasks, len(worker_addresses))
            assigned_workers = {}

            for worker_index, assigned_ids in enumerate(assignments):
                address = worker_addresses[worker_index]

                for chunk_id in assigned_ids:
                    assigned_workers[chunk_id] = address

            ordered_ids = chunk_ids
        else:
            assigned_workers = {}
            ordered_ids = dynamic_order(tasks)

        id_to_index = {
            chunk_id: index
            for index, chunk_id in enumerate(chunk_ids)
        }

        futures = {}
        results = [None] * len(chunks)
        pending = set()
        retried_chunks = set()

        self._active_futures = []

        try:
            for chunk_id in ordered_ids:
                index = id_to_index[chunk_id]

                options = {
                    "pure": False,
                    "retries": 3,
                }

                if chunk_id in assigned_workers:
                    options["workers"] = [
                        assigned_workers[chunk_id]
                    ]
                    options["allow_other_workers"] = False

                future = self.client.submit(
                    _run_dask_task,
                    func,
                    index,
                    chunks[index],
                    chunk_id,
                    shared_data,
                    self.iteration,
                    submitted,
                    **options,
                )

                futures[future] = (index, chunk_id)
                pending.add(future)

            self._active_futures = list(futures)

            while pending:
                if self.stop_event is not None and self.stop_event.is_set():
                    raise StopRequested()

                lost_workers = self._refresh_workers()

                if lost_workers:
                    for future in list(pending):
                        index, chunk_id = futures[future]

                        if chunk_id not in retried_chunks:
                            self._report_retry(
                                index,
                                chunk_id,
                                self.iteration,
                                lost_workers[0],
                                submitted,
                            )
                            retried_chunks.add(chunk_id)

                try:
                    done, _ = wait(
                        list(pending),
                        timeout=0.2,
                        return_when="FIRST_COMPLETED",
                    )
                except TimeoutError:
                    continue

                for future in done:
                    index, chunk_id = futures[future]

                    try:
                        result, record = future.result()
                    except Exception:
                        self._report_failed(
                            index,
                            chunk_id,
                            submitted,
                        )
                        raise

                    record.received = time.time()

                    self.task_records.append(record)
                    report_record(self.monitor, record)

                    results[index] = result
                    pending.remove(future)

            return results

        except BaseException:
            if futures:
                self.client.cancel(list(pending))
            raise

        finally:
            self._active_futures = []

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None

        if self.cluster is not None:
            self.cluster.close()
            self.cluster = None

        self._worker_pids.clear()

    def terminate(self):
        if self.client is not None:
            try:
                if self._active_futures:
                    self.client.cancel(self._active_futures)
            finally:
                self.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            self.terminate()


DistributedExecutor = DaskExecutor
