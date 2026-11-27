"""
Shared utilities: toy data, calibration (ECE), entropy, provenance hashing.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Toy 8×8 data generators
# ---------------------------------------------------------------------------

def make_toy_patterns(n: int = 32, size: int = 8, seed: int = 0) -> np.ndarray:
    """Generate simple structured binary 8×8 patterns (lines, blocks, checker)."""
    rng = np.random.default_rng(seed)
    imgs = []
    for i in range(n):
        kind = i % 4
        img = np.zeros((size, size), dtype=np.float64)
        if kind == 0:  # horizontal line
            r = rng.integers(1, size - 1)
            img[r, :] = 1.0
        elif kind == 1:  # vertical line
            c = rng.integers(1, size - 1)
            img[:, c] = 1.0
        elif kind == 2:  # solid block
            r0, c0 = rng.integers(1, size // 2, size=2)
            img[r0 : r0 + size // 2, c0 : c0 + size // 2] = 1.0
        else:  # checkerboard fragment
            img[::2, ::2] = 1.0
            img[1::2, 1::2] = 1.0
        imgs.append(img)
    return np.stack(imgs, axis=0)


def add_bitflip_noise(imgs: np.ndarray, p: float, seed: int = 0) -> np.ndarray:
    """Flip each pixel independently with probability p."""
    rng = np.random.default_rng(seed)
    flips = rng.random(imgs.shape) < p
    return np.where(flips, 1.0 - imgs, imgs)


def make_toy_data(n: int = 64, size: int = 8, noise_level: float = 0.0, seed: int = 0) -> np.ndarray:
    """Convenience: clean patterns + optional noise, flattened to (N, size*size)."""
    imgs = make_toy_patterns(n=n, size=size, seed=seed)
    if noise_level > 0:
        imgs = add_bitflip_noise(imgs, noise_level, seed=seed + 1)
    return imgs.reshape(n, -1)


# ---------------------------------------------------------------------------
# Calibration & uncertainty helpers
# ---------------------------------------------------------------------------

def expected_calibration_error(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Standard ECE: bin confidences, compute |acc - conf| weighted by bin size.
    confidences, correct : 1-D arrays of same length.
    """
    confidences = np.asarray(confidences, dtype=np.float64).ravel()
    correct = np.asarray(correct, dtype=np.float64).ravel()
    assert confidences.shape == correct.shape
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
        if i == n_bins - 1:
            mask = (confidences >= bins[i]) & (confidences <= bins[i + 1])
        if not np.any(mask):
            continue
        acc = correct[mask].mean()
        conf = confidences[mask].mean()
        ece += (mask.sum() / len(confidences)) * abs(acc - conf)
    return float(ece)


def binary_entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Bernoulli entropy in nats."""
    p = np.clip(p, eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def pixel_entropy_map(prob_map: np.ndarray) -> np.ndarray:
    """Per-pixel entropy from a probability field of shape (..., H, W)."""
    return binary_entropy(prob_map)


# ---------------------------------------------------------------------------
# Provenance / audit log
# ---------------------------------------------------------------------------

@dataclass
class ProvenanceRecord:
    method: str
    seed: int
    timestamp: float = field(default_factory=time.time)
    hyperparams: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    notes: str = ""
    parent_hash: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


class ProvenanceLog:
    """Simple hash-chained log written to a JSONL file."""

    def __init__(self, path: str = "provenance.jsonl"):
        self.path = path
        self._last_hash: Optional[str] = None

    def append(self, record: ProvenanceRecord) -> str:
        record.parent_hash = self._last_hash
        h = record.hash()
        self._last_hash = h
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
        return h


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)
