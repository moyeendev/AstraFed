"""Local training on one client and model evaluation."""

from __future__ import annotations

import numpy as np


def local_sgd(model, params: np.ndarray, x: np.ndarray, y: np.ndarray, epochs: int, batch: int,
              lr: float, rng: np.random.Generator, clip: float | None = None) -> np.ndarray:
    """Mini-batch SGD for ``epochs`` passes over ``(x, y)``; returns the new parameters."""
    w = params.copy()
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for lo in range(0, n, batch):
            b = order[lo: lo + batch]
            _, g = model.loss_grad(w, x[b], y[b])
            if clip is not None:
                nrm = np.linalg.norm(g)
                if nrm > clip:
                    g = g * (clip / nrm)
            w -= lr * g
    return w
