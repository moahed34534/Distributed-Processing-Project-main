"""Portfolio model for the Monte Carlo (Value-at-Risk) problem.

A model is a plain dict of small NumPy arrays (cheap to send to workers):

    weights  (n,)    portfolio weights, sum to 1
    mu       (n,)    expected return of each asset over the horizon
    vol      (n,)    volatility (standard deviation) of each asset
    corr     (n, n)  correlation matrix
    cov      (n, n)  covariance matrix = diag(vol) @ corr @ diag(vol)
    chol     (n, n)  lower Cholesky factor, cov = chol @ chol.T
    port_mean, port_std   exact mean / std of the portfolio return

The Cholesky factor turns independent standard normals z into correlated
asset returns:   asset_returns = mu + chol @ z      (one scenario)
and the portfolio return of that scenario is   weights . asset_returns.

Nothing here uses global randomness: asset parameters for n_assets != 3 come
from numpy.random.default_rng(seed), so the same seed gives the same model in
every mode and every process.
"""
from __future__ import annotations

import json

import numpy as np

# The default 3-asset portfolio (stocks, bonds, a risky asset), 1-year horizon.
_DEFAULT_MU = [0.07, 0.04, 0.11]
_DEFAULT_VOL = [0.15, 0.08, 0.25]
_DEFAULT_CORR = [[1.0, 0.3, 0.6],
                 [0.3, 1.0, 0.2],
                 [0.6, 0.2, 1.0]]
_DEFAULT_WEIGHTS = [0.5, 0.3, 0.2]

MIN_ASSETS = 3          # the project asks for at least 3 assets


def parse_weights(weights, n_assets=None):
    """Accept None / '' / '0.5,0.3,0.2' / a list. Returns a list of floats or None."""
    if weights is None:
        return None
    if isinstance(weights, str):
        text = weights.strip()
        if not text:
            return None
        try:
            values = [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
        except ValueError as exc:
            raise ValueError(f"weights must be numbers separated by commas, got {weights!r}") from exc
    else:
        values = [float(x) for x in weights]
    if n_assets is not None and len(values) != n_assets:
        raise ValueError(f"expected {n_assets} weights, got {len(values)}")
    return values


def build_portfolio(weights, mu, vol, corr) -> dict:
    """Validate the inputs and build the full model (covariance + Cholesky)."""
    weights = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    vol = np.asarray(vol, dtype=np.float64)
    corr = np.asarray(corr, dtype=np.float64)
    if weights.ndim != 1 or weights.shape[0] < 1:
        raise ValueError("weights must be a non-empty 1-D list")
    n = weights.shape[0]
    if mu.shape != (n,) or vol.shape != (n,) or corr.shape != (n, n):
        raise ValueError("weights, mu, vol and corr must all have the same number of assets")
    if not (np.isfinite(weights).all() and np.isfinite(mu).all()
            and np.isfinite(vol).all() and np.isfinite(corr).all()):
        raise ValueError("model values must be finite numbers")
    if abs(weights.sum() - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1 (they sum to {weights.sum():.6f})")
    if (vol <= 0).any():
        raise ValueError("volatilities must be positive")
    if not np.allclose(corr, corr.T, atol=1e-9):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(corr), 1.0, atol=1e-9):
        raise ValueError("correlation matrix must have 1 on the diagonal")
    if (np.abs(corr) > 1.0 + 1e-9).any():
        raise ValueError("correlations must be between -1 and 1")
    cov = np.outer(vol, vol) * corr
    cov = (cov + cov.T) / 2.0
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("correlation matrix is not positive definite") from exc
    port_mean = float(weights @ mu)
    port_std = float(np.sqrt(weights @ cov @ weights))
    return {"weights": weights, "mu": mu, "vol": vol, "corr": corr, "cov": cov,
            "chol": chol, "port_mean": port_mean, "port_std": port_std}


def generate_portfolio(n_assets: int = 3, seed: int = 0, weights=None) -> dict:
    """Reproducible portfolio. n_assets == 3 -> the fixed default table."""
    if isinstance(n_assets, bool) or not isinstance(n_assets, (int, np.integer)) \
            or n_assets < MIN_ASSETS:
        raise ValueError(f"n_assets must be an integer >= {MIN_ASSETS}")
    n_assets = int(n_assets)
    weights = parse_weights(weights, n_assets)
    if n_assets == 3:
        mu, vol, corr, default_w = _DEFAULT_MU, _DEFAULT_VOL, _DEFAULT_CORR, _DEFAULT_WEIGHTS
    else:
        rng = np.random.default_rng(seed)
        mu = rng.uniform(0.03, 0.12, n_assets)
        vol = rng.uniform(0.08, 0.30, n_assets)
        a = rng.normal(size=(n_assets, n_assets))
        c = a @ a.T + n_assets * np.eye(n_assets)         # positive definite
        d = np.sqrt(np.diag(c))
        corr = c / np.outer(d, d)
        corr = (corr + corr.T) / 2.0
        np.fill_diagonal(corr, 1.0)
        default_w = np.full(n_assets, 1.0 / n_assets)
    return build_portfolio(default_w if weights is None else weights, mu, vol, corr)


def save_portfolio(model: dict, path: str) -> None:
    data = {k: np.asarray(model[k]).tolist() for k in ("weights", "mu", "vol", "corr")}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def load_portfolio(path: str) -> dict:
    """Load a portfolio from a JSON file with keys weights, mu, vol, corr."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read portfolio file {path!r}: {exc}") from exc
    missing = [k for k in ("weights", "mu", "vol", "corr") if k not in data]
    if missing:
        raise ValueError(f"portfolio file is missing: {', '.join(missing)}")
    return build_portfolio(data["weights"], data["mu"], data["vol"], data["corr"])

