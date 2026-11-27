# Bayesian Bare-Metal Image Generation (pure NumPy)

Self-contained classical Bayesian image models implemented from scratch in pure NumPy.
No PyTorch, no TensorFlow, no diffusers, no ComfyUI.

```bash
python run_all.py
```

Requires only `numpy` (and optionally `matplotlib` for plots).

## Methods

| File | Method | Bayesian element |
|------|--------|------------------|
| `ddpm.py` | Diffusion | Exact Gaussian posterior \(q(x_{t-1}\|x_t,x_0)\); accumulated predictive variance |
| `vae.py` | VAE | ELBO = likelihood − KL\((q(z\|x)\|p(z))\); multi-\(z\) uncertainty map |
| `pixel_ar.py` | Autoregressive | Laplace-posterior Bayesian logistic conditionals; entropy abstain flags |
| `gibbs_mrf.py` | Geman & Geman 1984 | Gibbs sampling + annealing; posterior-mean confidence + **strict denoising test** |
| `rbm.py` | Boltzmann lineage | CD-\(k\), Gaussian weight prior, free-energy novelty score, multi-chain std |
| `bayes_attr_net.py` | Pearl-style BN | BIC structure learning, Dirichlet CPTs, exact inference |
| `common.py` | Shared | ECE calibration, entropy, hash-chained provenance |

## Strict Gibbs MRF evaluation

The original weak check (“no worse than input”) is replaced by a proper denoising protocol:

1. Generate clean structured 8×8 binary patterns (lines, blocks, checkerboards).
2. Corrupt with controlled bit-flip noise at several rates.
3. Run annealed Gibbs sampling under a pairwise Ising / MRF prior.
4. Measure:
   - Hamming error before vs after,
   - fraction of trials that **strictly improve**,
   - calibration of the reported posterior-mean confidence (ECE),
   - mean confidence on correctly vs incorrectly restored pixels.

Annealing schedule, coupling strength, and observation fidelity are tuned so that the model actually reduces error on the toy patterns.

## Honesty limits

- Toy 8×8 data only.
- Models are small and exist to expose the mathematics, not to compete with modern generative quality.
- Uncertainty estimates (Laplace, Monte-Carlo samples, residual variance, posterior-mean confidence) are approximations.
- Always inspect ECE and held-out behaviour before trusting any confidence number.
- Observational data alone frequently cannot identify edge directions in the Bayesian network; the learned skeleton is more reliable than the arrow directions.

## Provenance

Every run writes a hash-chained provenance record (seed, hyperparameters, posterior statistics) so results are reproducible and auditable.

## License

MIT
