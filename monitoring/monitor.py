import os
import queue
import threading
import time
from datetime import datetime, timezone

import psutil

SNAPSHOT_KEYS = (
    "running",
    "elapsed",
    "progress",
    "total_tasks",
    "completed",
    "failed",
    "retried",
    "active_workers",
    "worker_ids",
    "cpu_percent",
    "cpu_avg",
    "ram_mb",
    "peak_ram_mb",
)


def _now():
    return datetime.now(timezone.utc).isoformat()


class NullMonitor:
    def __init__(self):
        self.event_queue = queue.Queue()
        self.events = []
        self.peak_ram_mb = 0.0
        self.cpu_avg = 0.0

    def start(self, total_tasks=None):
        pass

    def stop(self):
        pass

    def set_total(self, total_tasks):
        pass

    def begin_map(self, n_tasks):
        pass

    def end_map(self):
        pass

    def record_task(self, task_record):
        pass

    def on_task_finished(self, task_record):
        pass

    def worker_up(self, worker_id):
        pass

    def worker_down(self, worker_id):
        pass

    def event(self, kind, info=None):
        pass

    def snapshot(self):
        values = {key: 0 for key in SNAPSHOT_KEYS}
        values.update(
            running=False,
            progress=None,
            total_tasks=None,
            worker_ids=[],
            elapsed=0.0,
            cpu_percent=0.0,
            cpu_avg=0.0,
            ram_mb=0.0,
            peak_ram_mb=0.0,
        )
        return values

    def summary(self):
        return {
            "peak_ram_mb": 0.0,
            "cpu_avg": 0.0,
            "events": [],
            "task_records": [],
            "completed": 0,
            "failed": 0,
            "retried": 0,
            "elapsed": 0.0,
        }


class Monitor:
    def __init__(self, interval=0.5, use_queue=True, memory="auto", event_queue=None):
        if memory not in ("auto", "rss"):
            raise ValueError("memory must be 'auto' or 'rss'")
        self.interval = interval
        self.use_queue = use_queue
        self.memory = memory
        self._owns_queue = event_queue is None
        self.event_queue = event_queue if event_queue is not None else queue.Queue()
        self._lock = threading.Lock()
        self._thread = None
        self._stop_flag = threading.Event()
        self._cores = psutil.cpu_count(logical=True) or 1
        self._root = psutil.Process(os.getpid())
        self._procs = {}
        self._started_before = False
        self._reset()

    def _reset(self):
        self._start_perf = None
        self._end_perf = None
        self._total = None
        self._map_total = None
        self._map_base = 0
        self._done_keys = set()
        self._failed = 0
        self._retried = 0
        self._workers = set()
        self._down = set()
        self._records = []
        self._events = []
        self._cpu_samples = []
        self._cpu = 0.0
        self._ram_mb = 0.0
        self._peak_ram_mb = 0.0
        self._running = False

    def _drain_own_queue(self):
        if not self._owns_queue:
            return
        while True:
            try:
                self.event_queue.get_nowait()
            except queue.Empty:
                return

    @property
    def events(self):
        with self._lock:
            return list(self._events)

    @property
    def peak_ram_mb(self):
        with self._lock:
            return self._peak_ram_mb

    @property
    def cpu_avg(self):
        with self._lock:
            return self._cpu_avg_locked()

    def start(self, total_tasks=None):
        if self._running:
            self.stop()
        if self._started_before:
            self._drain_own_queue()
            with self._lock:
                self._reset()
        with self._lock:
            self._started_before = True
            self._procs = {}
            if total_tasks is not None:
                self._total = total_tasks
            self._start_perf = time.perf_counter()
            self._end_perf = None
            self._running = True
        self._sample(record_cpu=False)
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        with self._lock:
            if not self._running:
                return
        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._sample(record_cpu=True)
        with self._lock:
            self._end_perf = time.perf_counter()
            self._running = False
            final = self._snapshot_locked()
        self._put("progress", final)

    def set_total(self, total_tasks):
        with self._lock:
            self._total = total_tasks

    def begin_map(self, n_tasks):
        with self._lock:
            self._map_total = int(n_tasks)
            self._map_base = len(self._done_keys)

    def end_map(self):
        return None

    def record_task(self, task_record):
        status = getattr(task_record, "status", "ok")
        task_id = getattr(task_record, "task_id", None)
        chunk_id = getattr(task_record, "chunk_id", None)
        iteration = getattr(task_record, "iteration", None)
        worker_id = getattr(task_record, "worker_id", None)
        info = {
            "task_id": task_id,
            "chunk_id": chunk_id,
            "iteration": iteration,
            "worker_id": worker_id,
            "status": status,
        }
        key = (iteration, chunk_id) if chunk_id is not None else ("task", task_id)
        new_worker = None
        kind = None
        with self._lock:
            self._records.append(task_record)
            if status == "ok":
                self._done_keys.add(key)
                kind = "task_done"
            elif status == "failed":
                self._failed += 1
                kind = "task_failed"
            elif status == "retried":
                self._retried += 1
            if status in ("ok", "failed") and worker_id not in (None, ""):
                wid = str(worker_id)
                if wid not in self._workers and wid not in self._down:
                    self._workers.add(wid)
                    new_worker = wid
        if new_worker is not None:
            self.event("worker_up", {"worker_id": new_worker})
        if kind == "task_failed":
            self.event("task_failed", info)
        elif kind == "task_done":
            self._put("task_done", info)

    def on_task_finished(self, task_record):
        self.record_task(task_record)

    def worker_up(self, worker_id):
        worker_id = str(worker_id)
        with self._lock:
            self._workers.add(worker_id)
            self._down.discard(worker_id)
        self.event("worker_up", {"worker_id": worker_id})

    def worker_down(self, worker_id):
        worker_id = str(worker_id)
        with self._lock:
            self._workers.discard(worker_id)
            self._down.add(worker_id)
        self.event("worker_down", {"worker_id": worker_id})

    def event(self, kind, info=None):
        item = dict(info or {})
        item["kind"] = kind
        item["time"] = _now()
        with self._lock:
            self._events.append(item)
        if self.use_queue:
            self.event_queue.put(dict(item))

    def snapshot(self):
        with self._lock:
            return self._snapshot_locked()

    def summary(self):
        with self._lock:
            return {
                "peak_ram_mb": self._peak_ram_mb,
                "cpu_avg": self._cpu_avg_locked(),
                "events": list(self._events),
                "task_records": list(self._records),
                "completed": len(self._done_keys),
                "failed": self._failed,
                "retried": self._retried,
                "elapsed": self._elapsed_locked(),
            }

    def _put(self, kind, info):
        if self.use_queue:
            item = dict(info)
            item["kind"] = kind
            item["time"] = _now()
            self.event_queue.put(item)

    def _cpu_avg_locked(self):
        if not self._cpu_samples:
            return 0.0
        return sum(self._cpu_samples) / len(self._cpu_samples)

    def _elapsed_locked(self):
        if self._start_perf is None:
            return 0.0
        end = self._end_perf if self._end_perf is not None else time.perf_counter()
        return end - self._start_perf

    def _progress_locked(self, completed):
        if self._total:
            return min(1.0, completed / self._total)
        if self._map_total:
            return min(1.0, (completed - self._map_base) / self._map_total)
        return None

    def _snapshot_locked(self):
        completed = len(self._done_keys)
        return {
            "running": self._running,
            "elapsed": self._elapsed_locked(),
            "progress": self._progress_locked(completed),
            "total_tasks": self._total,
            "completed": completed,
            "failed": self._failed,
            "retried": self._retried,
            "active_workers": len(self._workers),
            "worker_ids": sorted(self._workers),
            "cpu_percent": self._cpu,
            "cpu_avg": self._cpu_avg_locked(),
            "ram_mb": self._ram_mb,
            "peak_ram_mb": self._peak_ram_mb,
        }

    def _loop(self):
        while not self._stop_flag.wait(self.interval):
            self._sample(record_cpu=True)
            with self._lock:
                snap = self._snapshot_locked()
            self._put("progress", snap)

    def _memory_bytes(self, proc):
        if self.memory == "auto":
            try:
                info = proc.memory_full_info()
                value = getattr(info, "pss", None)
                if value is None:
                    value = getattr(info, "uss", None)
                if value is not None:
                    return value
            except (psutil.AccessDenied, NotImplementedError, AttributeError):
                pass
        return proc.memory_info().rss

    def _sample(self, record_cpu):
        try:
            found = [self._root] + self._root.children(recursive=True)
        except psutil.Error:
            found = [self._root]
        ram_bytes = 0
        cpu_total = 0.0
        alive = set()
        for candidate in found:
            try:
                pid = candidate.pid
                known = self._procs.get(pid)
                if known is None or known != candidate:
                    self._procs[pid] = candidate
                    candidate.cpu_percent(None)
                    known = candidate
                alive.add(pid)
                ram_bytes += self._memory_bytes(known)
                cpu_total += known.cpu_percent(None)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        for pid in list(self._procs):
            if pid not in alive:
                del self._procs[pid]
        ram_mb = ram_bytes / (1024 * 1024)
        cpu = min(100.0, cpu_total / self._cores)
        with self._lock:
            self._ram_mb = ram_mb
            self._cpu = cpu
            if ram_mb > self._peak_ram_mb:
                self._peak_ram_mb = ram_mb
            if record_cpu:
                self._cpu_samples.append(cpu)


def make_monitor(cfg=None, event_queue=None, stop_event=None, **options):
    return Monitor(event_queue=event_queue, **options)
