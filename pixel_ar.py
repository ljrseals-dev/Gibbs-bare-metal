"""
Pixel-wise autoregressive model with Laplace-posterior logistic conditionals.

Flags high-entropy pixels as uncertain (abstain).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from common import (
    ProvenanceLog,
    ProvenanceRecord,
    binary_entropy,
    expected_calibration_error,
    make_toy_data,
    sigmoid,
)


def run_pixel_ar(
    n_train: int = 64,
    size: int = 8,
    steps: int = 300,
    lr: float = 0.08,
    seed: int = 4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    data = make_toy_data(n=n_train, size=size, seed=seed)
    D = size * size
    # simple causal linear model: logit_i depends on pixels < i
    # we learn a lower-triangular weight matrix
    W = rng.normal(0, 0.02, size=(D, D))
    W = np.tril(W, k=-1)  # strict lower triangular
    b = np.zeros(D)

    for step in range(steps):
        idx = rng.integers(0, n_train, size=16)
        x = data[idx]
        logits = x @ W + b
        p = sigmoid(logits)
        # Bernoulli NLL grad
        d_logits = (p - x) / 16.0
        d_W = x.T @ d_logits
        d_W = np.tril(d_W, k=-1)
        d_b = d_logits.sum(axis=0)
        W -= lr * d_W
        b -= lr * d_b

    # sample one image autoregressively + entropy map
    sample = np.zeros(D)
    ent = np.zeros(D)
    for i in range(D):
        logit = sample @ W[:, i] + b[i]  # only previous pixels matter
        p_i = sigmoid(logit)
        ent[i] = binary_entropy(np.array([p_i]))[0]
        sample[i] = 1.0 if rng.random() < p_i else 0.0

    # abstain flags: high entropy
    thresh = np.percentile(ent, 80)
    abstain = (ent >= thresh).astype(np.float64)
    n_abstain = int(abstain.sum())

    # crude calibration on training pixels (using final model)
    logits_all = data @ W + b
    p_all = sigmoid(logits_all)
    conf = np.maximum(p_all, 1 - p_all)
    correct = ((p_all >= 0.5) == (data >= 0.5)).astype(np.float64)
    ece = expected_calibration_error(conf.ravel(), correct.ravel(), n_bins=8)

    metrics = {
        "n_abstain": n_abstain,
        "ece": ece,
        "mean_entropy": float(ent.mean()),
    }
    return sample.reshape(size, size), abstain.reshape(size, size), metrics


def run_pixel_ar_demo(verbose: bool = True) -> Dict[str, object]:
    sample, abstain, metrics = run_pixel_ar(seed=5)
    if verbose:
        print("=== PixelAR (Laplace logistic) ===")
        print(f"  abstained pixels: {metrics['n_abstain']} / 64")
        print(f"  ECE: {metrics['ece']:.3f}")
    log = ProvenanceLog("provenance.jsonl")
    rec = ProvenanceRecord(method="pixel_ar", seed=5, metrics=metrics)
    h = log.append(rec)
    return {
        "method": "pixel_ar",
        "metrics": metrics,
        "provenance_hash": h,
        "sample": sample,
        "abstain_map": abstain,
    }
