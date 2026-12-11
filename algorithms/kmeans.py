"""K-Means from scratch (NumPy for arithmetic only).

All three modes run this same code. Only executor.map changes: it runs
assign_partial on every chunk (in a loop / on processes / on Dask workers).
Empty-cluster rule: a cluster with no points keeps its old center.
"""
import time

import numpy as np

from data.kmeans_generator import generate_dataset, load_dataset


# 1. Initial centers: same seed -> same centers in every mode
def init_centers(X, k, seed=0):
    if not 1 <= k <= len(X):
        raise ValueError("k must be between 1 and the number of points")
    rng = np.random.default_rng(seed)
    return X[rng.choice(len(X), size=k, replace=False)].astype(np.float64)


# 2. Chunks: (start, end) ranges that cover 0..n exactly once
def split_into_chunks(n, chunk_size):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    return [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]


# 3. Distance and nearest center, using |x-c|^2 = |x|^2 - 2*x.c + |c|^2
def assign_labels(X, centers):
    d2 = (X ** 2).sum(axis=1)[:, None] - 2 * X @ centers.T + (centers ** 2).sum(axis=1)[None, :]
    return d2.argmin(axis=1), np.maximum(d2.min(axis=1), 0)   # label, squared distance


# 4. What one worker computes for its chunk
def partial_sums(chunk, centers):
    """(sum of points per cluster, count per cluster, SSE)"""
    k, d = centers.shape
    labels, d2 = assign_labels(chunk, centers)
    sums = np.zeros((k, d))
    counts = np.zeros(k, dtype=np.int64)
    for j in range(k):
        points = chunk[labels == j]
        sums[j] = points.sum(axis=0)
        counts[j] = len(points)
    return sums, counts, float(d2.sum())


# Every worker builds the dataset by itself (same seed -> same data), once,
# so a task only carries (start, end) and no executor needs any setup.
_DATA = None
_KEY = None


def build_dataset(spec):
    """spec = (dataset_path, n, dims, true_clusters, seed)"""
    path, n, dims, clusters, seed = spec
    return load_dataset(path) if path else generate_dataset(n, d=dims, k=clusters, seed=seed)


def assign_partial(chunk, shared):
    """The function sent to the executors (must stay top-level).
    chunk = (chunk_id, start, end) or (start, end).
    shared = (centers, spec) or (centers, spec, task_delay_seconds)."""
    global _DATA, _KEY
    centers, spec = shared[0], shared[1]
    delay = shared[2] if len(shared) > 2 else 0.0
    if delay:
        time.sleep(delay)                              # optional slow-motion demo (params["task_delay"])
    if _KEY != spec:                                   # first task on this worker
        _DATA, _KEY = build_dataset(spec), spec
    start, end = chunk[-2], chunk[-1]
    return partial_sums(_DATA[start:end], centers)


# 5. Combine the chunk results (always in chunk order) and move the centers
def combine_partials(partials):
    return (sum(p[0] for p in partials), sum(p[1] for p in partials),
            sum(p[2] for p in partials))


def update_centers(sums, counts, old):
    new = old.copy()
    full = counts > 0                                  # empty clusters stay unchanged
    new[full] = sums[full] / counts[full][:, None]
    return new


# 6. The problem used by the controller (Contract B)
class KMeansProblem:
    name = "kmeans"
    param_spec = {                      # the GUI builds its input boxes from this
        "k":             {"type": int,   "default": 5,    "label": "K (clusters)"},
        "max_iter":      {"type": int,   "default": 100,  "label": "Max iterations"},
        "tol":           {"type": float, "default": 1e-6, "label": "Tolerance"},
        "dims":          {"type": int,   "default": 2,    "label": "Dimensions"},
        "true_clusters": {"type": int,   "default": 5,    "label": "Clusters in generated data"},
        "dataset_path":  {"type": str,   "default": None, "label": "Dataset file (empty = generate)"},
        "task_delay":    {"type": float, "default": 0.0,  "label": "Demo delay per task, seconds (keep 0 for benchmarks)"},
    }

    def _spec(self, cfg):
        p = cfg.params
        return (p.get("dataset_path"), cfg.dataset_size, p.get("dims", 2),
                p.get("true_clusters", 5), cfg.seed)

    def generate_data(self, cfg):
        return build_dataset(self._spec(cfg))

    def make_chunks(self, data, cfg):
        """Tasks as (chunk_id, start, end), the format of the scheduler functions."""
        return [(i, s, e) for i, (s, e) in enumerate(split_into_chunks(len(data), cfg.chunk_size))]

    def run(self, executor, data, cfg, monitor=None):
        global _DATA, _KEY
        p = cfg.params
        data = np.asarray(data, dtype=np.float64)
        spec = self._spec(cfg)
        _DATA, _KEY = data, spec                       # this process already has the data

        # use the controller's plan (after uneven / rebalance) if the executor has it
        chunks = getattr(executor, "chunk_plan", None) or self.make_chunks(data, cfg)
        centers = init_centers(data, p.get("k", 5), cfg.seed)
        tol, converged = p.get("tol", 1e-6), False
        delay = float(p.get("task_delay", 0.0) or 0.0)    # 0 = off (use 0 when measuring)
        t0 = time.perf_counter()

        for it in range(1, p.get("max_iter", 100) + 1):
            partials = executor.map(assign_partial, chunks, shared=(centers, spec, delay))
            sums, counts, sse = combine_partials(partials)
            new_centers = update_centers(sums, counts, centers)
            shift = float(np.linalg.norm(new_centers - centers, axis=1).max())
            centers = new_centers
            if hasattr(monitor, "event"):
                monitor.event("progress", {"iteration": it, "sse": sse, "shift": shift})
            if shift <= tol:                           # centers stopped moving
                converged = True
                break

        elapsed = time.perf_counter() - t0
        final_sse = float(assign_labels(data, centers)[1].sum())   # quality of the final centers
        # Benchmark run (delay 0): all the time is real computation -> used for the Speedup.
        # Demo run (delay > 0): every task slept, so the time is not a measurement -> never used
        # for the Speedup (results/performance.py skips it).
        return {"answer": {"centers": centers, "counts": counts},
                "quality": {"sse": final_sse, "iterations": it,
                            "converged": converged, "elapsed": elapsed,
                            "task_delay": delay,
                            "demo_elapsed": elapsed,
                            "computation_elapsed": None if delay > 0 else elapsed}}
