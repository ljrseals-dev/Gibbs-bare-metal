#!/usr/bin/env python3
"""
Run every bare-metal Bayesian method and print a concise report.
Only dependency: numpy.
"""
from __future__ import annotations

import sys
import time

import numpy as np

# local imports
from ddpm import run_ddpm_demo
from vae import run_vae_demo
from pixel_ar import run_pixel_ar_demo
from gibbs_mrf import run_gibbs_demo
from rbm import run_rbm_demo
from bayes_attr_net import run_bn_demo


def main() -> int:
    print("Bayesian Bare-Metal Image Generation (pure NumPy)")
    print("=" * 60)
    t0 = time.time()

    results = {}
    for name, fn in [
        ("DDPM", run_ddpm_demo),
        ("VAE", run_vae_demo),
        ("PixelAR", run_pixel_ar_demo),
        ("GibbsMRF", run_gibbs_demo),
        ("RBM", run_rbm_demo),
        ("BayesNet", run_bn_demo),
    ]:
        print()
        try:
            results[name] = fn(verbose=True)
        except Exception as e:
            print(f"  [{name}] FAILED: {e}")
            results[name] = {"error": str(e)}

    elapsed = time.time() - t0
    print()
    print("=" * 60)
    print(f"Finished in {elapsed:.1f}s")
    print("Provenance records appended to provenance.jsonl")
    print()
    print("Honesty reminder: all uncertainty estimates are approximate.")
    print("Check ECE and held-out behaviour before trusting confidence numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
