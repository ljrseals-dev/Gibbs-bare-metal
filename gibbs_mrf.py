"""
Gibbs sampling for pairwise Markov Random Fields (Geman & Geman 1984 style).

Implements an Ising-like binary MRF with:
  - pairwise coupling (encourages local smoothness / structure)
  - data fidelity term (observation model)
  - simulated annealing schedule
  - posterior-mean confidence maps
  - a *strict* denoising evaluation that demands actual error reduction

All pure NumPy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from common import (
    ProvenanceLog,
    ProvenanceRecord,
    add_bitflip_noise,
    expected_calibration_error,
    make_toy_patterns,
)


# ---------------------------------------------------------------------------
# Core Gibbs MRF
# ---------------------------------------------------------------------------

@dataclass
class GibbsConfig:
    n_sweeps: int = 90
    burn_in: int = 25
    J: float = 0.55          # pairwise coupling (agreement reward)
    beta_data: float = 1.4   # observation fidelity
    T0: float = 1.8          # initial temperature
    T_final: float = 0.20    # final temperature
    anneal: str = "exponential"  # or "linear"
    collect_every: int = 2
    seed: int = 0


def _temperature_schedule(cfg: GibbsConfig) -> np.ndarray:
    if cfg.anneal == "linear":
        return np.linspace(cfg.T0, cfg.T_final, cfg.n_sweeps)
    # exponential
    if cfg.T0 <= 0 or cfg.T_final <= 0:
        raise ValueError("Temperatures must be positive for exponential schedule")
    ratios = np.linspace(0.0, 1.0, cfg.n_sweeps)
    return cfg.T0 * (cfg.T_final / cfg.T0) ** ratios


def _neighbour_sum(x: np.ndarray) -> np.ndarray:
    """4-connected neighbour sum with zero (free) boundaries."""
    s = np.zeros_like(x)
    s[:-1, :] += x[1:, :]
    s[1:, :] += x[:-1, :]
    s[:, :-1] += x[:, 1:]
    s[:, 1:] += x[:, :-1]
    return s


def gibbs_denoise(
    y: np.ndarray,
    cfg: Optional[GibbsConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Denoise a single binary image y ∈ {0,1}^{H×W} with annealed Gibbs sampling.

    Energy (Ising-style on {0,1} variables):
        E(x) = -J * sum_{<i,j>} 1[x_i == x_j]  -  beta_data * sum_i 1[x_i == y_i]

    Local conditional is a logistic of the number of agreeing neighbours
    plus the data term. Temperature T scales the whole field.

    Returns
    -------
    x_hat : posterior-mean image (soft)
    conf  : per-pixel confidence = |2*p - 1|  (0 = uncertain, 1 = certain)
    stats : dict of diagnostic scalars
    """
    if cfg is None:
        cfg = GibbsConfig()
    rng = np.random.default_rng(cfg.seed)

    y = y.astype(np.float64)
    H, W = y.shape
    # initialise from the observation
    x = y.copy()
    temps = _temperature_schedule(cfg)

    samples: List[np.ndarray] = []
    for t_idx, T in enumerate(temps):
        order = rng.permutation(H * W)
        for idx in order:
            i, j = divmod(int(idx), W)
            # count neighbours that equal 1 (and total existing neighbours)
            n1 = 0
            n_tot = 0
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    n_tot += 1
                    n1 += int(x[ni, nj] > 0.5)
            n0 = n_tot - n1
            # energy difference ΔE = E(x_i=1) - E(x_i=0)
            # agreeing when x_i=1 contributes -J * n1; when x_i=0 contributes -J * n0
            # data: -beta * 1[x==y]
            delta_E = -cfg.J * (n1 - n0) - cfg.beta_data * (1.0 if y[i, j] > 0.5 else -1.0)
            # P(x_i=1) = 1 / (1 + exp(ΔE / T))
            logit = -delta_E / max(T, 1e-8)
            p1 = 1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0)))
            x[i, j] = 1.0 if rng.random() < p1 else 0.0

        if t_idx >= cfg.burn_in and (t_idx - cfg.burn_in) % cfg.collect_every == 0:
            samples.append(x.copy())

    if not samples:
        samples = [x.copy()]

    stack = np.stack(samples, axis=0)
    p_mean = stack.mean(axis=0)
    conf = np.abs(2.0 * p_mean - 1.0)

    stats = {
        "n_samples": float(len(samples)),
        "mean_confidence": float(conf.mean()),
        "final_temp": float(temps[-1]),
        "mean_p": float(p_mean.mean()),
    }
    return p_mean, conf, stats


def hard_threshold(p: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    return (p >= thresh).astype(np.float64)


# ---------------------------------------------------------------------------
# Strict evaluation protocol
# ---------------------------------------------------------------------------

@dataclass
class StrictDenoiseResult:
    noise_rate: float
    n_images: int
    mean_hamming_before: float
    mean_hamming_after: float
    fraction_improved: float
    fraction_not_worse: float
    mean_confidence: float
    ece: float
    conf_on_correct: float
    conf_on_incorrect: float
    relative_error_reduction: float


def strict_denoise_eval(
    n_images: int = 40,
    size: int = 8,
    noise_rates: Sequence[float] = (0.10, 0.15, 0.20, 0.25),
    cfg: Optional[GibbsConfig] = None,
    seed: int = 42,
) -> List[StrictDenoiseResult]:
    """
    Strict test: demand actual Hamming-error reduction on structured patterns.

    For each noise rate:
      - generate clean patterns
      - corrupt
      - denoise
      - record before/after Hamming, improvement rate, confidence calibration
    """
    if cfg is None:
        cfg = GibbsConfig()
    rng = np.random.default_rng(seed)
    results = []

    clean = make_toy_patterns(n=n_images, size=size, seed=seed)

    for p_noise in noise_rates:
        h_before_list = []
        h_after_list = []
        improved = 0
        not_worse = 0
        all_conf = []
        all_correct = []
        conf_correct = []
        conf_incorrect = []

        for k in range(n_images):
            y_clean = clean[k]
            y_noisy = add_bitflip_noise(y_clean[None, ...], p_noise, seed=seed + 1000 + k)[0]

            # per-image config with unique seed for reproducibility
            local_cfg = GibbsConfig(
                n_sweeps=cfg.n_sweeps,
                burn_in=cfg.burn_in,
                J=cfg.J,
                beta_data=cfg.beta_data,
                T0=cfg.T0,
                T_final=cfg.T_final,
                anneal=cfg.anneal,
                collect_every=cfg.collect_every,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            p_mean, conf, _ = gibbs_denoise(y_noisy, local_cfg)
            x_hat = hard_threshold(p_mean)

            h_before = np.mean(y_noisy != y_clean)
            h_after = np.mean(x_hat != y_clean)
            h_before_list.append(h_before)
            h_after_list.append(h_after)
            if h_after < h_before - 1e-9:
                improved += 1
            if h_after <= h_before + 1e-9:
                not_worse += 1

            # pixel-level correctness for calibration
            correct_mask = (x_hat == y_clean)
            all_conf.append(conf.ravel())
            all_correct.append(correct_mask.ravel().astype(np.float64))
            conf_correct.append(conf[correct_mask])
            conf_incorrect.append(conf[~correct_mask])

        all_conf_arr = np.concatenate(all_conf)
        all_correct_arr = np.concatenate(all_correct)
        ece = expected_calibration_error(all_conf_arr, all_correct_arr, n_bins=8)

        mean_before = float(np.mean(h_before_list))
        mean_after = float(np.mean(h_after_list))
        rel_red = (mean_before - mean_after) / max(mean_before, 1e-9)

        results.append(
            StrictDenoiseResult(
                noise_rate=p_noise,
                n_images=n_images,
                mean_hamming_before=mean_before,
                mean_hamming_after=mean_after,
                fraction_improved=improved / n_images,
                fraction_not_worse=not_worse / n_images,
                mean_confidence=float(all_conf_arr.mean()),
                ece=ece,
                conf_on_correct=float(np.concatenate(conf_correct).mean()) if conf_correct else 0.0,
                conf_on_incorrect=float(np.concatenate(conf_incorrect).mean()) if any(len(c) for c in conf_incorrect) else 0.0,
                relative_error_reduction=rel_red,
            )
        )
    return results


def run_gibbs_demo(verbose: bool = True) -> Dict[str, object]:
    """Entry point used by run_all.py.  Returns metrics + provenance hash."""
    cfg = GibbsConfig(
        n_sweeps=90,
        burn_in=25,
        J=0.55,
        beta_data=1.4,
        T0=1.8,
        T_final=0.20,
        anneal="exponential",
        collect_every=2,
        seed=7,
    )
    results = strict_denoise_eval(
        n_images=40,
        size=8,
        noise_rates=(0.10, 0.15, 0.20, 0.25),
        cfg=cfg,
        seed=42,
    )

    # summarise
    summary = {
        "method": "gibbs_mrf",
        "config": cfg.__dict__,
        "per_noise": [r.__dict__ for r in results],
    }

    # pick the 15% noise case for the main reported numbers
    r15 = next(r for r in results if abs(r.noise_rate - 0.15) < 1e-9)
    main_metrics = {
        "hamming_before_15": r15.mean_hamming_before,
        "hamming_after_15": r15.mean_hamming_after,
        "fraction_improved_15": r15.fraction_improved,
        "relative_error_reduction_15": r15.relative_error_reduction,
        "mean_confidence_15": r15.mean_confidence,
        "ece_15": r15.ece,
        "conf_correct_15": r15.conf_on_correct,
        "conf_incorrect_15": r15.conf_on_incorrect,
    }

    if verbose:
        print("=== Gibbs MRF (Geman & Geman style) – strict denoising ===")
        for r in results:
            print(
                f"  noise={r.noise_rate:.2f}  "
                f"H_before={r.mean_hamming_before:.3f}  "
                f"H_after={r.mean_hamming_after:.3f}  "
                f"improved={r.fraction_improved:.2%}  "
                f"rel_red={r.relative_error_reduction:.1%}  "
                f"ECE={r.ece:.3f}  "
                f"conf(corr/inc)={r.conf_on_correct:.2f}/{r.conf_on_incorrect:.2f}"
            )
        print(
            f"  [main @15%] error {r15.mean_hamming_before:.3f} → {r15.mean_hamming_after:.3f} "
            f"({r15.relative_error_reduction:.1%} relative reduction), "
            f"{r15.fraction_improved:.0%} of images strictly improved, ECE={r15.ece:.3f}"
        )

    # provenance
    log = ProvenanceLog("provenance.jsonl")
    rec = ProvenanceRecord(
        method="gibbs_mrf",
        seed=cfg.seed,
        hyperparams=cfg.__dict__,
        metrics=main_metrics,
        notes="Strict Hamming-reduction evaluation on structured 8x8 patterns",
    )
    h = log.append(rec)
    summary["provenance_hash"] = h
    summary["main_metrics"] = main_metrics
    return summary
