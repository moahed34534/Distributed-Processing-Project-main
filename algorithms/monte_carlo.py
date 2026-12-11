"""Monte Carlo portfolio risk (VaR) - Problem 3.

All three modes run this same code. Only executor.map changes: it runs
simulate_chunk on every chunk (in a loop / on processes / on Dask workers).

Model: correlated asset returns (Cholesky), portfolio return = weights . returns.
Statistics: average return, probability of loss, VaR at `var_level`, and the
average of the worst `worst_pct` percent of the scenarios.

RANDOM NUMBERS (rule 9 of the team plan)
  seed_mode = "chunk" (default)  stream of chunk k = SeedSequence(seed, spawn_key=(k,))
                                 = SeedSequence(seed).spawn(n)[k]. The stream
                                 belongs to the CHUNK, never to the worker, so a
                                 chunk gives the same scenarios on any worker
                                 and after a retry. Results are identical across
                                 modes when the chunking is identical.
  seed_mode = "block" (optional) streams belong to fixed blocks of `block_size`
                                 scenarios (global scenario index), so the
                                 statistics are identical for ANY chunking.
  seed_mode = "same"  (BUG DEMO) every chunk uses the same stream. Never use it
                                 for real results; it exists to show why seeds
                                 must follow chunks.

COMBINING
  mean / std / probability of loss  -> exact, from per-chunk sums and counts.
  VaR / worst-case average          -> need order statistics of ALL scenarios:
    tail_mode = "full"  every chunk returns its whole array (exact, most data)
    tail_mode = "tail"  every chunk returns only its lowest min(n_chunk, K) values,
                        where K (about 5% of ALL scenarios for VaR 95%) is how
                        many lowest scenarios the final answer needs. Still
                        exact (a global lowest-K value is always among the
                        lowest K of its own chunk). It sends n_chunks x K values
                        instead of N, so it saves data when there are few big
                        chunks (fewer than about 20) and falls back to "full"
                        when chunks are smaller than K.
"""
from __future__ import annotations

import math
import time
from statistics import NormalDist

import numpy as np

from data.monte_carlo_generator import (generate_portfolio, load_portfolio,
                                        parse_weights)

SEED_MODES = ("chunk", "block", "same")
TAIL_MODES = ("full", "tail")
_MAX_ROWS = 200_000            # scenarios drawn at once (bounds memory; stream is unchanged)
_DEFAULTS = {
    "n_assets": 3, "weights": None, "var_level": 0.95, "worst_pct": 1.0,
    "seed_mode": "chunk", "block_size": 10_000, "tail_mode": "full",
    "task_delay": 0.0, "dataset_path": None,
}


# ----------------------------------------------------------------------
# 1. Parameters
# ----------------------------------------------------------------------
def read_params(cfg):
    """Validated Monte Carlo parameters from cfg.params (+ cfg.seed)."""
    p = dict(_DEFAULTS)
    p.update({k: v for k, v in (cfg.params or {}).items() if k in _DEFAULTS})
    if p["n_assets"] in (None, ""):
        p["n_assets"] = _DEFAULTS["n_assets"]
    p["n_assets"] = int(p["n_assets"])
    p["var_level"] = float(p["var_level"])
    if 1.0 < p["var_level"] < 100.0:                    # "95" means 95 %
        p["var_level"] /= 100.0
    if not 0.0 < p["var_level"] < 1.0:
        raise ValueError("var_level must be between 0 and 1 (for example 0.95)")
    p["worst_pct"] = float(p["worst_pct"])
    if not 0.0 < p["worst_pct"] <= 100.0:
        raise ValueError("worst_pct must be in (0, 100], for example 1 for the worst 1%")
    if p["seed_mode"] not in SEED_MODES:
        raise ValueError(f"seed_mode must be one of {SEED_MODES}")
    if p["tail_mode"] not in TAIL_MODES:
        raise ValueError(f"tail_mode must be one of {TAIL_MODES}")
    p["block_size"] = int(p["block_size"])
    if p["block_size"] < 1:
        raise ValueError("block_size must be at least 1")
    p["task_delay"] = float(p["task_delay"] or 0.0)
    if p["task_delay"] < 0:
        raise ValueError("task_delay must be >= 0")
    if p["dataset_path"] in ("", None):
        p["dataset_path"] = None
    if int(cfg.seed) < 0:
        raise ValueError("seed must be >= 0")
    return p


# ----------------------------------------------------------------------
# 2. Counting helpers shared by the chunk function and the combiner
# ----------------------------------------------------------------------
def _count(n, pct):
    """ceil(n * pct / 100), at least 1, without floating-point surprises."""
    return max(1, math.ceil(round(n * pct / 100.0, 9)))


def _quantile_position(n, q):
    """Index of the q-quantile in the sorted array (numpy 'linear' rule)."""
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    return lo, pos - lo


def tail_size(n_total, var_level, worst_pct):
    """How many of the lowest scenarios are needed for VaR and the worst-case average."""
    lo, _ = _quantile_position(n_total, 1.0 - var_level)
    return min(n_total, max(lo + 2, _count(n_total, worst_pct)))


# ----------------------------------------------------------------------
# 3. Settings sent to the workers (small, picklable)
# ----------------------------------------------------------------------
def build_settings(model, n_total, seed, var_level=0.95, worst_pct=1.0,
                   seed_mode="chunk", block_size=10_000, tail_mode="full",
                   task_delay=0.0):
    """The `shared` argument of executor.map for Monte Carlo."""
    v = model["chol"].T @ model["weights"]           # portfolio return = mu_p + v . z
    return {
        "model": model,
        "v": np.ascontiguousarray(v, dtype=np.float64),
        "mu_p": float(model["weights"] @ model["mu"]),
        "n_total": int(n_total), "seed": int(seed),
        "var_level": float(var_level), "worst_pct": float(worst_pct),
        "seed_mode": seed_mode, "block_size": int(block_size),
        "tail_mode": tail_mode,
        "tail_k": tail_size(int(n_total), float(var_level), float(worst_pct)),
        "task_delay": float(task_delay),
    }


# ----------------------------------------------------------------------
# 4. Scenario generation (what one chunk computes)
# ----------------------------------------------------------------------
def _rng(seed, key=None):
    """Independent stream: key=None -> SeedSequence(seed); key=k -> k-th spawned child."""
    ss = np.random.SeedSequence(seed) if key is None \
        else np.random.SeedSequence(seed, spawn_key=(int(key),))
    return np.random.Generator(np.random.PCG64(ss))


def draw_standard_normals(rng, n_rows, n_assets):
    """Generator for blocks of independent N(0,1) rows (bounded memory)."""
    for lo in range(0, n_rows, _MAX_ROWS):
        yield rng.standard_normal((min(_MAX_ROWS, n_rows - lo), n_assets))


def asset_returns(z, model):
    """Correlated asset returns for scenarios z (rows): mu + chol @ z, row-wise."""
    return model["mu"] + z @ model["chol"].T


def _portfolio_returns(rng, n_rows, settings):
    """Portfolio return of n_rows scenarios.

    weights . (mu + chol z) == mu_p + (chol^T weights) . z, so the asset-return
    matrix is never built. The sum is taken row by row, so each scenario's value
    does not depend on how many rows are generated together.
    """
    v, mu_p = settings["v"], settings["mu_p"]
    out = np.empty(n_rows)
    pos = 0
    for z in draw_standard_normals(rng, n_rows, v.shape[0]):
        out[pos:pos + len(z)] = mu_p + (z * v).sum(axis=1)
        pos += len(z)
    return out


def chunk_returns(chunk_id, start, end, settings):
    """Portfolio returns of scenarios start..end-1 (see seed_mode in the module doc)."""
    n = end - start
    mode, seed = settings["seed_mode"], settings["seed"]
    if mode == "chunk":
        return _portfolio_returns(_rng(seed, chunk_id), n, settings)
    if mode == "same":
        return _portfolio_returns(_rng(seed), n, settings)
    block = settings["block_size"]                    # "block"
    parts = []
    for b in range(start // block, (end - 1) // block + 1):
        lo = max(start, b * block) - b * block
        hi = min(end, (b + 1) * block) - b * block
        parts.append(_portfolio_returns(_rng(seed, b), hi, settings)[lo:hi])
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _unpack(chunk):
    if not isinstance(chunk, (tuple, list)) or len(chunk) != 3:
        raise ValueError(f"Monte Carlo chunk must be (chunk_id, start, end), got {chunk!r}")
    chunk_id, start, end = (int(x) for x in chunk)
    if end <= start or start < 0:
        raise ValueError(f"invalid chunk range: {chunk!r}")
    return chunk_id, start, end


def simulate_chunk(chunk, shared):
    """The function sent to the executors (must stay top-level).

    chunk  = (chunk_id, start, end)      shared = build_settings(...)
    Returns a small dict: counts, sums and either the whole returns array
    (tail_mode "full") or only its lowest K values, sorted (tail_mode "tail").
    """
    chunk_id, start, end = _unpack(chunk)
    if shared["task_delay"] > 0:
        time.sleep(shared["task_delay"])
    r = chunk_returns(chunk_id, start, end, shared)
    d = r - shared["mu_p"]                            # shifted sums: stable variance
    n = end - start
    if shared["tail_mode"] == "full":
        values = r
    else:
        k = min(n, shared["tail_k"])
        values = np.sort(np.partition(r, k - 1)[:k]) if k < n else np.sort(r)
    return {"chunk_id": chunk_id, "start": start, "end": end, "n": n,
            "sum_d": float(d.sum()), "sumsq_d": float((d * d).sum()),
            "losses": int((r < 0).sum()), "values": values}


# ----------------------------------------------------------------------
# 5. Combining the chunk results
# ----------------------------------------------------------------------
def _lowest_sorted(values, k):
    values = np.asarray(values)
    if k < len(values):
        values = np.partition(values, k - 1)[:k]
    return np.sort(values)


def tail_statistics(low, n_total, var_level, worst_pct):
    """VaR and worst-case average from the sorted lowest values of all scenarios."""
    lo, frac = _quantile_position(n_total, 1.0 - var_level)
    hi = min(lo + 1, n_total - 1)
    pct = low[lo] + frac * (low[hi] - low[lo])        # same rule as np.percentile
    worst = float(np.mean(low[:_count(n_total, worst_pct)]))
    return float(-pct), worst


def combine_partials(partials, settings):
    """Chunk results -> statistics. Checks that no scenario was lost or counted twice."""
    n_total = settings["n_total"]
    parts = sorted(partials, key=lambda p: p["chunk_id"])     # independent of executor order
    ids = [p["chunk_id"] for p in parts]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chunk results: a chunk was counted twice")
    pos = 0
    for p in sorted(parts, key=lambda p: p["start"]):
        if p["start"] != pos or p["n"] != p["end"] - p["start"]:
            raise ValueError("chunk results leave a gap or overlap: "
                             f"expected start {pos}, got {p['start']}")
        pos = p["end"]
    if pos != n_total:
        raise ValueError(f"chunks cover {pos} scenarios, expected {n_total}")

    k = tail_size(n_total, settings["var_level"], settings["worst_pct"])
    for p in parts:
        if len(p["values"]) < min(p["n"], k):
            raise ValueError("a chunk returned fewer tail values than needed")

    s1 = math.fsum(p["sum_d"] for p in parts)                 # exact sums: order cannot matter
    s2 = math.fsum(p["sumsq_d"] for p in parts)
    mean = settings["mu_p"] + s1 / n_total
    var = max(0.0, (s2 - s1 * s1 / n_total) / (n_total - 1)) if n_total > 1 else 0.0
    low = _lowest_sorted(np.concatenate([p["values"] for p in parts]), k)
    var_loss, worst = tail_statistics(low, n_total, settings["var_level"], settings["worst_pct"])
    sent = int(sum(len(p["values"]) for p in parts))
    return {
        "mean_return": float(mean), "std_return": float(math.sqrt(var)),
        "prob_loss": sum(p["losses"] for p in parts) / n_total,
        "var": var_loss, "var_level": settings["var_level"],
        "worst_case_return": worst, "worst_case_loss": -worst,
        "worst_pct": settings["worst_pct"], "n_scenarios": n_total,
        "_values_sent": sent,
    }


def simulate_local(settings, chunks):
    """Run every chunk in this process (reference loop, used by tests and studies)."""
    return [simulate_chunk(c, settings) for c in chunks]


# ----------------------------------------------------------------------
# 6. Exact reference for normal returns (accuracy checks)
# ----------------------------------------------------------------------
def analytic_reference(model, var_level=0.95, worst_pct=1.0):
    """Exact statistics of N(port_mean, port_std): what the simulation should approach."""
    mu, sd = model["port_mean"], model["port_std"]
    nd = NormalDist()
    q = 1.0 - var_level
    alpha = worst_pct / 100.0
    z_alpha = nd.inv_cdf(alpha)
    worst = mu - sd * nd.pdf(z_alpha) / alpha         # mean of the lowest alpha fraction
    return {"mean_return": mu, "std_return": sd,
            "prob_loss": nd.cdf(-mu / sd),
            "var": -(mu + sd * nd.inv_cdf(q)),
            "worst_case_return": worst, "worst_case_loss": -worst}


_COMPARED = ("mean_return", "std_return", "prob_loss", "var", "worst_case_return")


# ----------------------------------------------------------------------
# 7. Chunks and the problem used by the controller (Contract B)
# ----------------------------------------------------------------------
def split_into_chunks(n, chunk_size):
    """(start, end) ranges that cover 0..n exactly once; the last may be smaller."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    return [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]


class MonteCarloProblem:
    name = "montecarlo"
    param_spec = {                      # the GUI builds its input boxes from this
        "n_assets":     {"type": int,   "default": 3,    "label": "Number of assets (>= 3)"},
        "weights":      {"type": str,   "default": "",   "label": "Weights, comma separated (empty = default)"},
        "var_level":    {"type": float, "default": 0.95, "label": "VaR confidence level"},
        "worst_pct":    {"type": float, "default": 1.0,  "label": "Worst-case percent"},
        "tail_mode":    {"type": str,   "default": "full", "choices": ["full", "tail"],
                         "label": "Data sent per chunk (full = all, tail = lowest only)"},
        "seed_mode":    {"type": str,   "default": "chunk", "choices": ["chunk", "block"],
                         "label": "Seeds follow (chunk / block)"},
        "block_size":   {"type": int,   "default": 10_000, "label": "Block size (seed_mode = block)"},
        "dataset_path": {"type": str,   "default": None, "label": "Portfolio JSON file (empty = generate)"},
    }

    def generate_data(self, cfg):
        """The portfolio model (small). dataset_size is the number of simulations."""
        p = read_params(cfg)
        if p["dataset_path"]:
            return load_portfolio(p["dataset_path"])
        return generate_portfolio(p["n_assets"], cfg.seed, parse_weights(p["weights"]))

    def make_chunks(self, data, cfg):
        """Tasks as (chunk_id, start, end), the format of the scheduler functions."""
        return [(i, s, e) for i, (s, e) in
                enumerate(split_into_chunks(cfg.dataset_size, cfg.chunk_size))]

    def settings(self, data, cfg):
        p = read_params(cfg)
        return build_settings(data, cfg.dataset_size, cfg.seed, p["var_level"],
                              p["worst_pct"], p["seed_mode"], p["block_size"],
                              p["tail_mode"], p["task_delay"])

    def run(self, executor, data, cfg, monitor=None):
        settings = self.settings(data, cfg)
        # use the controller's plan (after uneven / rebalance) if the executor has it
        chunks = getattr(executor, "chunk_plan", None) or self.make_chunks(data, cfg)
        if hasattr(monitor, "event"):
            monitor.event("progress", {"stage": "simulate", "chunks": len(chunks),
                                       "scenarios": settings["n_total"]})
        t0 = time.perf_counter()
        partials = executor.map(simulate_chunk, chunks, shared=settings)   # one map, no iterations
        t_map = time.perf_counter() - t0
        stats = combine_partials(partials, settings)
        elapsed = time.perf_counter() - t0
        if hasattr(monitor, "event"):
            monitor.event("progress", {"stage": "combine", "chunks": len(chunks),
                                       "scenarios": settings["n_total"]})

        sent = stats.pop("_values_sent")
        ref = analytic_reference(data, settings["var_level"], settings["worst_pct"])
        err = {k: stats[k] - ref[k] for k in _COMPARED}
        rel = {k: (abs(err[k]) / abs(ref[k]) if ref[k] != 0 else float("inf")) for k in _COMPARED}
        return {"answer": stats,
                "quality": {"reference": ref,
                            "abs_error": {k: abs(v) for k, v in err.items()},
                            "rel_error": rel,
                            "std_error_mean": stats["std_return"] / math.sqrt(stats["n_scenarios"]),
                            "n_chunks": len(chunks), "seed_mode": settings["seed_mode"],
                            "tail_mode": settings["tail_mode"],
                            "values_sent": sent, "bytes_sent": sent * 8,
                            "map_time": t_map, "elapsed": elapsed}}

