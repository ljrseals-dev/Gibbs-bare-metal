"""
Tiny VAE on 8×8 images (pure NumPy).

ELBO = reconstruction log-likelihood − KL(q(z|x) || p(z)).
Uncertainty map obtained by drawing multiple z and measuring pixel variance.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from common import ProvenanceLog, ProvenanceRecord, make_toy_data, sigmoid, softplus


def run_vae(
    n_train: int = 64,
    size: int = 8,
    z_dim: int = 4,
    hidden: int = 16,
    steps: int = 400,
    lr: float = 0.03,
    seed: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    data = make_toy_data(n=n_train, size=size, seed=seed)
    D = size * size

    # encoder: x -> mu, log_var  (linear)
    W_enc = rng.normal(0, 0.05, size=(D, 2 * z_dim))
    b_enc = np.zeros(2 * z_dim)
    # decoder: z -> logits
    W_dec = rng.normal(0, 0.05, size=(z_dim, D))
    b_dec = np.zeros(D)

    def elbo_batch(x):
        # encode
        h = x @ W_enc + b_enc
        mu, log_var = h[:, :z_dim], h[:, z_dim:]
        std = np.exp(0.5 * log_var)
        eps = rng.normal(size=mu.shape)
        z = mu + std * eps
        # decode
        logits = z @ W_dec + b_dec
        # Bernoulli log-likelihood
        recon = -np.sum(
            softplus(logits) - x * logits, axis=1
        )  # = sum [x log p + (1-x) log(1-p)]
        # KL
        kl = -0.5 * np.sum(1 + log_var - mu**2 - np.exp(log_var), axis=1)
        return recon.mean() - kl.mean(), recon.mean(), kl.mean(), z, logits

    neg_elbo_start = None
    for step in range(steps):
        idx = rng.integers(0, n_train, size=16)
        x = data[idx]
        # forward
        h = x @ W_enc + b_enc
        mu, log_var = h[:, :z_dim], h[:, z_dim:]
        std = np.exp(0.5 * np.clip(log_var, -10, 10))
        eps = rng.normal(size=mu.shape)
        z = mu + std * eps
        logits = z @ W_dec + b_dec

        # gradients (analytic for linear VAE)
        # d_recon / d_logits = sigmoid(logits) - x
        p = sigmoid(logits)
        d_logits = (p - x) / 16.0
        d_W_dec = z.T @ d_logits
        d_b_dec = d_logits.sum(axis=0)

        d_z = d_logits @ W_dec.T
        # reparameterisation
        d_mu = d_z
        d_log_var = d_z * eps * std * 0.5
        # KL grads
        d_mu += mu / 16.0
        d_log_var += 0.5 * (np.exp(log_var) - 1) / 16.0

        d_h = np.concatenate([d_mu, d_log_var], axis=1)
        d_W_enc = x.T @ d_h
        d_b_enc = d_h.sum(axis=0)

        W_dec -= lr * d_W_dec
        b_dec -= lr * d_b_dec
        W_enc -= lr * d_W_enc
        b_enc -= lr * d_b_enc

        if step == 0:
            neg_elbo_start = float(-(elbo_batch(x)[0]))
        if step == steps - 1:
            neg_elbo_end = float(-(elbo_batch(x)[0]))

    # uncertainty map: multiple z for a fixed test image
    x_test = data[0:1]
    maps = []
    for _ in range(20):
        h = x_test @ W_enc + b_enc
        mu, log_var = h[:, :z_dim], h[:, z_dim:]
        std = np.exp(0.5 * log_var)
        z = mu + std * rng.normal(size=mu.shape)
        logits = z @ W_dec + b_dec
        maps.append(sigmoid(logits).reshape(size, size))
    stack = np.stack(maps)
    mean_img = stack.mean(axis=0)
    unc_map = stack.std(axis=0)

    metrics = {
        "neg_elbo_start": neg_elbo_start,
        "neg_elbo_end": neg_elbo_end,
        "mean_uncertainty": float(unc_map.mean()),
    }
    return mean_img, unc_map, metrics


def run_vae_demo(verbose: bool = True) -> Dict[str, object]:
    mean_img, unc_map, metrics = run_vae(seed=2)
    if verbose:
        print("=== VAE (tiny linear) ===")
        print(f"  neg ELBO: {metrics['neg_elbo_start']:.1f} → {metrics['neg_elbo_end']:.1f}")
        print(f"  mean uncertainty (std map): {metrics['mean_uncertainty']:.4f}")
    log = ProvenanceLog("provenance.jsonl")
    rec = ProvenanceRecord(method="vae", seed=2, metrics=metrics)
    h = log.append(rec)
    return {
        "method": "vae",
        "metrics": metrics,
        "provenance_hash": h,
        "mean_img": mean_img,
        "uncertainty_map": unc_map,
    }
