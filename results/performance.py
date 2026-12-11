"""Speedup and efficiency from a list of RunResults."""


def is_demo(r):
    """True if the run used an artificial task_delay (a demo run). Demo runs are NOT real
    measurements, so they are never used for the Speedup."""
    params = getattr(r.config, "params", None) or {}
    if (params.get("task_delay") or 0) > 0:
        return True
    reps = (getattr(r, "answer", None) or {}).get("repetitions", [])
    return any(a and (a.get("quality", {}).get("task_delay") or 0) > 0 for a in reps)


def run_time(r):
    """Time of one repetition of the algorithm (without data generation / startup)."""
    reps = (getattr(r, "answer", None) or {}).get("repetitions", [])
    times = []
    for a in reps:
        q = (a or {}).get("quality", {})
        t = q.get("computation_elapsed", q.get("elapsed"))      # old results only have "elapsed"
        if t is not None:
            times.append(t)
    if times:
        return sum(times) / len(times)
    return r.total_time / max(1, getattr(r.config, "repetitions", 1))   # fallback


def mean_times(results):
    """{(mode, size, k, workers): average time}. Sequential always counts as 1 worker.
    Demo runs (task_delay > 0) are skipped."""
    groups = {}
    for r in results:
        if is_demo(r):
            continue
        c = r.config
        workers = 1 if c.mode == "sequential" else c.n_workers
        key = (c.mode, c.dataset_size, c.params.get("k", 0), workers)
        groups.setdefault(key, []).append(run_time(r))
    return {key: sum(t) / len(t) for key, t in groups.items()}


def speedup_table(results):
    """speedup = T1 / Tn  (T1 = sequential time, same size and k)
    efficiency = speedup / workers  (1.0 = perfect)"""
    times = mean_times(results)
    rows = []
    for (mode, size, k, workers), tn in sorted(times.items(), key=str):
        t1 = times.get(("sequential", size, k, 1))
        if t1 is None:
            continue
        s = t1 / tn
        rows.append({"mode": mode, "size": size, "k": k, "workers": workers,
                     "time": tn, "speedup": s, "efficiency": s / workers})
    return rows


def serial_fraction(speedup, n):
    """Karp-Flatt: the part of the work that did NOT speed up (Amdahl's law).
    Constant -> Amdahl limit; growing with n -> overhead / load imbalance."""
    return 0.0 if n <= 1 else (1 / speedup - 1 / n) / (1 - 1 / n)


def scalability(rows, mode, k=None):
    """How the speedup grows with the workers, for each dataset size.
    Returns {size: {workers: speedup}} for one mode (k=None averages over the K values)."""
    groups = {}
    for r in rows:
        if r["mode"] == mode and (k is None or r["k"] == k):
            groups.setdefault((r["size"], r["workers"]), []).append(r["speedup"])
    table = {}
    for (size, workers), s in sorted(groups.items()):
        table.setdefault(size, {})[workers] = sum(s) / len(s)
    return table
