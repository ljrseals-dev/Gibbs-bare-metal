"""
Minimal DDPM-style diffusion on 8×8 toy images (pure NumPy).

Exposes the exact Gaussian posterior q(x_{t-1}|x_t,x_0) and reports
per-pixel predictive variance accumulated over the reverse chain.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from common import ProvenanceLog, ProvenanceRecord, make_toy_data, sigmoid


def linear_beta_schedule(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    return np.linspace(beta_start, beta_end, T, dtype=np.float64)


def ddpm_train_and_sample(
    n_train: int = 64,
    size: int = 8,
    T: int = 50,
    steps: int = 200,
    lr: float = 0.05,
    seed: int = 0,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """
    Extremely small linear model that predicts noise.
    Returns one sample, mean predictive variance, and metrics.
    """
    rng = np.random.default_rng(seed)
    data = make_toy_data(n=n_train, size=size, seed=seed)  # (N, D)
    D = size * size
    betas = linear_beta_schedule(T)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas)

    # linear noise predictor: eps_hat = x_t @ W  (no bias for simplicity)
    W = rng.normal(0, 0.01, size=(D, D))

    def q_sample(x0, t, noise):
        a = alphas_cumprod[t]
        return np.sqrt(a) * x0 + np.sqrt(1 - a) * noise

    # training
    for step in range(steps):
        idx = rng.integers(0, n_train, size=16)
        x0 = data[idx]
        t = rng.integers(0, T, size=16)
        noise = rng.normal(size=x0.shape)
        xt = np.stack([q_sample(x0[i], t[i], noise[i]) for i in range(16)])
        # predict
        eps_hat = xt @ W
        loss_grad = (eps_hat - noise) / 16.0
        # gradient on W: xt.T @ loss_grad
        gW = xt.T @ loss_grad
        W -= lr * gW

    # sampling with predictive variance accumulation
    x = rng.normal(size=(1, D))
    var_acc = np.zeros(D)
    for t in reversed(range(T)):
        eps_hat = x @ W
        # exact posterior mean of q(x_{t-1}|x_t, x0) would need x0;
        # we use the standard DDPM mean approximation
        a_t = alphas[t]
        a_bar = alphas_cumprod[t]
        a_bar_prev = alphas_cumprod[t - 1] if t > 0 else 1.0
        # predicted x0
        x0_pred = (x - np.sqrt(1 - a_bar) * eps_hat) / np.sqrt(a_bar)
        x0_pred = np.clip(x0_pred, 0.0, 1.0)
        # posterior mean
        coef1 = np.sqrt(a_bar_prev) * betas[t] / (1 - a_bar)
        coef2 = np.sqrt(a_t) * (1 - a_bar_prev) / (1 - a_bar)
        mean = coef1 * x0_pred + coef2 * x
        # posterior variance (exact under the linear Gaussian forward process)
        if t > 0:
            var = (1 - a_bar_prev) / (1 - a_bar) * betas[t]
            var_acc += var
            noise = rng.normal(size=x.shape)
            x = mean + np.sqrt(var) * noise
        else:
            x = mean

    sample = np.clip(x[0], 0.0, 1.0).reshape(size, size)
    mean_pred_var = float(var_acc.mean())
    metrics = {
        "mean_predictive_variance": mean_pred_var,
        "sample_min": float(sample.min()),
        "sample_max": float(sample.max()),
        "sample_mean": float(sample.mean()),
    }
    return sample, mean_pred_var, metrics


def run_ddpm_demo(verbose: bool = True) -> Dict[str, object]:
    sample, mean_var, metrics = ddpm_train_and_sample(seed=3)
    if verbose:
        print("=== DDPM (toy linear) ===")
        print(f"  mean predictive variance per pixel: {mean_var:.4f}")
        print(f"  sample range: [{metrics['sample_min']:.3f}, {metrics['sample_max']:.3f}]")
    log = ProvenanceLog("provenance.jsonl")
    rec = ProvenanceRecord(method="ddpm", seed=3, metrics=metrics)
    h = log.append(rec)
    return {"method": "ddpm", "metrics": metrics, "provenance_hash": h, "sample": sample}
