"""
Restricted Boltzmann Machine (Hinton / Sejnowski lineage) with CD-k,
Gaussian weight prior, free-energy novelty score, and multi-chain std.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from common import ProvenanceLog, ProvenanceRecord, make_toy_data, sigmoid


def free_energy(v: np.ndarray, W: np.ndarray, bv: np.ndarray, bh: np.ndarray) -> np.ndarray:
    """F(v) = -v·bv - sum_j softplus(bh_j + v·W_j)."""
    from common import softplus
    return -v @ bv - softplus(bh + v @ W).sum(axis=-1)


def run_rbm(
    n_train: int = 64,
    size: int = 8,
    n_hidden: int = 16,
    k: int = 3,
    steps: int = 250,
    lr: float = 0.05,
    weight_prior_std: float = 1.0,
    seed: int = 6,
) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    data = make_toy_data(n=n_train, size=size, seed=seed)
    D = size * size
    W = rng.normal(0, 0.05, size=(D, n_hidden))
    bv = np.zeros(D)
    bh = np.zeros(n_hidden)

    for step in range(steps):
        idx = rng.integers(0, n_train, size=16)
        v0 = data[idx]
        # positive phase
        ph0 = sigmoid(v0 @ W + bh)
        # CD-k
        v = v0.copy()
        for _ in range(k):
            h = (rng.random(ph0.shape) < sigmoid(v @ W + bh)).astype(np.float64)
            v = (rng.random(v.shape) < sigmoid(h @ W.T + bv)).astype(np.float64)
        phk = sigmoid(v @ W + bh)
        # gradients + Gaussian prior
        dW = (v0.T @ ph0 - v.T @ phk) / 16.0 - W / (weight_prior_std**2)
        dbv = (v0 - v).mean(axis=0)
        dbh = (ph0 - phk).mean(axis=0)
        W += lr * dW
        bv += lr * dbv
        bh += lr * dbh

    # free-energy comparison: real vs noise
    real_fe = free_energy(data[:16], W, bv, bh).mean()
    noise = rng.random((16, D))
    noise_fe = free_energy(noise, W, bv, bh).mean()

    # multi-chain sampling for std map
    chains = []
    for c in range(8):
        v = rng.random(D)
        for _ in range(50):
            h = (rng.random(n_hidden) < sigmoid(v @ W + bh)).astype(np.float64)
            v = (rng.random(D) < sigmoid(h @ W.T + bv)).astype(np.float64)
        chains.append(v)
    stack = np.stack(chains)
    sample = stack.mean(axis=0).reshape(size, size)
    std_map = stack.std(axis=0).reshape(size, size)

    metrics = {
        "free_energy_real": float(real_fe),
        "free_energy_noise": float(noise_fe),
        "mean_chain_std": float(std_map.mean()),
    }
    return sample, metrics


def run_rbm_demo(verbose: bool = True) -> Dict[str, object]:
    sample, metrics = run_rbm(seed=8)
    if verbose:
        print("=== RBM (CD-k + Gaussian prior) ===")
        print(f"  free energy real / noise: {metrics['free_energy_real']:.1f} / {metrics['free_energy_noise']:.1f}")
        print(f"  mean multi-chain std: {metrics['mean_chain_std']:.3f}")
    log = ProvenanceLog("provenance.jsonl")
    rec = ProvenanceRecord(method="rbm", seed=8, metrics=metrics)
    h = log.append(rec)
    return {"method": "rbm", "metrics": metrics, "provenance_hash": h, "sample": sample}
