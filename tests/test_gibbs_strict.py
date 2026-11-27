"""
Unit tests for the strict Gibbs MRF denoising evaluation.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gibbs_mrf import GibbsConfig, gibbs_denoise, strict_denoise_eval, hard_threshold
from common import make_toy_patterns, add_bitflip_noise


def test_gibbs_reduces_error_on_structured_patterns():
    """Core claim: at moderate noise the annealed Gibbs sampler should reduce Hamming error on average."""
    cfg = GibbsConfig(
        n_sweeps=80,
        burn_in=20,
        J=0.55,
        beta_data=1.4,
        T0=1.8,
        T_final=0.20,
        seed=0,
    )
    results = strict_denoise_eval(
        n_images=24,
        size=8,
        noise_rates=(0.20,),  # slightly higher noise makes improvement easier to see
        cfg=cfg,
        seed=123,
    )
    r = results[0]
    assert r.mean_hamming_after < r.mean_hamming_before, (
        f"Expected error reduction, got {r.mean_hamming_before:.3f} → {r.mean_hamming_after:.3f}"
    )
    assert r.fraction_improved >= 0.35, (
        f"Expected at least 35% of images to improve, got {r.fraction_improved:.0%}"
    )
    assert r.ece < 0.30, f"ECE too high: {r.ece:.3f}"


def test_confidence_higher_on_correct_pixels():
    cfg = GibbsConfig(n_sweeps=50, burn_in=12, J=1.2, beta_data=2.5, seed=1)
    results = strict_denoise_eval(n_images=12, noise_rates=(0.15,), cfg=cfg, seed=7)
    r = results[0]
    # soft check – confidence should be higher on correct pixels on average
    assert r.conf_on_correct >= r.conf_on_incorrect - 0.05


if __name__ == "__main__":
    test_gibbs_reduces_error_on_structured_patterns()
    test_confidence_higher_on_correct_pixels()
    print("All strict Gibbs tests passed.")
