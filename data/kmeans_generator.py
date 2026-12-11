"""Synthetic / file datasets for K-Means."""
from __future__ import annotations
import numpy as np


def generate_dataset(n: int, d: int = 2, k: int = 5, seed: int = 0,
                     spread: float = 1.0, box: float = 50.0) -> np.ndarray:
    """n points in d dimensions drawn around k Gaussian blobs (reproducible)."""
    rng = np.random.default_rng(seed)
    blob_centers = rng.uniform(-box, box, size=(k, d))
    assign = rng.integers(0, k, size=n)
    return blob_centers[assign] + rng.normal(0.0, spread, size=(n, d))


def save_dataset(X: np.ndarray, path: str) -> None:
    if path.endswith(".npy"):
        np.save(path, X)
    else:
        np.savetxt(path, X, delimiter=",")


def load_dataset(path: str) -> np.ndarray:
    X = np.load(path) if path.endswith(".npy") else np.loadtxt(path, delimiter=",", ndmin=2)
    if X.ndim != 2:
        raise ValueError("dataset must be a 2-D numeric array (n_points, n_features)")
    return X.astype(np.float64)
