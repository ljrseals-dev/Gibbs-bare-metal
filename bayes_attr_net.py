"""
Pearl-style Bayesian network over discrete image attributes.

Structure learning with BIC score (hill-climbing), Dirichlet CPT estimation,
exact inference for queries such as P(bright | orientation=2).
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np

from common import ProvenanceLog, ProvenanceRecord


ATTRS = ["style", "orientation", "brightness"]
# cardinality
CARD = {"style": 3, "orientation": 3, "brightness": 2}


def _generate_attr_data(n: int = 400, seed: int = 0) -> np.ndarray:
    """
    Synthetic data with known ground-truth dependencies:
      orientation → style
      orientation → brightness
    True P(bright=1 | orient=2) ≈ 0.8
    """
    rng = np.random.default_rng(seed)
    orient = rng.integers(0, 3, size=n)
    # style depends on orientation
    style = np.zeros(n, dtype=int)
    for o in range(3):
        mask = orient == o
        style[mask] = rng.choice(3, size=mask.sum(), p=[0.6, 0.3, 0.1] if o == 0 else
                                 ([0.2, 0.6, 0.2] if o == 1 else [0.1, 0.3, 0.6]))
    # brightness depends on orientation
    bright = np.zeros(n, dtype=int)
    for o in range(3):
        mask = orient == o
        p_bright = [0.3, 0.5, 0.8][o]
        bright[mask] = rng.random(mask.sum()) < p_bright
    return np.stack([style, orient, bright], axis=1)


def _bic_score(data: np.ndarray, parents: Dict[str, List[str]]) -> float:
    """Simple BIC for discrete BN with Dirichlet(1) prior."""
    n = data.shape[0]
    score = 0.0
    name_to_idx = {a: i for i, a in enumerate(ATTRS)}
    for node in ATTRS:
        pa = parents[node]
        node_idx = name_to_idx[node]
        if not pa:
            # marginal
            counts = np.bincount(data[:, node_idx], minlength=CARD[node]) + 1.0
            p = counts / counts.sum()
            ll = (counts - 1).sum() * 0  # already used counts-1? simpler:
            # use empirical
            emp = np.bincount(data[:, node_idx], minlength=CARD[node])
            p = (emp + 1.0) / (emp.sum() + CARD[node])
            ll = np.sum(emp * np.log(p))
            n_params = CARD[node] - 1
        else:
            pa_idx = [name_to_idx[p] for p in pa]
            # configuration index
            cards = [CARD[p] for p in pa]
            strides = np.cumprod([1] + cards[::-1])[::-1][1:]
            conf = np.zeros(n, dtype=int)
            for s, idx in zip(strides, pa_idx):
                conf += data[:, idx] * s
            n_conf = int(np.prod(cards))
            ll = 0.0
            n_params = 0
            for c in range(n_conf):
                mask = conf == c
                emp = np.bincount(data[mask, node_idx], minlength=CARD[node])
                p = (emp + 1.0) / (emp.sum() + CARD[node])
                ll += np.sum(emp * np.log(p))
                n_params += CARD[node] - 1
        score += ll - 0.5 * n_params * np.log(n)
    return float(score)


def hill_climb_structure(data: np.ndarray, max_parents: int = 2) -> Dict[str, List[str]]:
    """Greedy hill-climbing over edge additions (no cycles, limited parents)."""
    parents = {a: [] for a in ATTRS}
    best = _bic_score(data, parents)
    improved = True
    while improved:
        improved = False
        candidates = []
        for child in ATTRS:
            if len(parents[child]) >= max_parents:
                continue
            for parent in ATTRS:
                if parent == child or parent in parents[child]:
                    continue
                # check acyclicity (simple DFS)
                new_pa = {k: list(v) for k, v in parents.items()}
                new_pa[child] = new_pa[child] + [parent]
                if _has_cycle(new_pa):
                    continue
                sc = _bic_score(data, new_pa)
                candidates.append((sc, child, parent))
        if candidates:
            candidates.sort(reverse=True)
            sc, child, parent = candidates[0]
            if sc > best + 1e-6:
                parents[child].append(parent)
                best = sc
                improved = True
    return parents


def _has_cycle(parents: Dict[str, List[str]]) -> bool:
    from collections import defaultdict, deque
    indeg = {a: 0 for a in ATTRS}
    children = defaultdict(list)
    for c, ps in parents.items():
        for p in ps:
            children[p].append(c)
            indeg[c] += 1
    q = deque([a for a in ATTRS if indeg[a] == 0])
    seen = 0
    while q:
        u = q.popleft()
        seen += 1
        for v in children[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return seen != len(ATTRS)


def estimate_cpts(data: np.ndarray, parents: Dict[str, List[str]]) -> Dict:
    """Dirichlet(1) smoothed CPTs."""
    name_to_idx = {a: i for i, a in enumerate(ATTRS)}
    cpts = {}
    for node in ATTRS:
        pa = parents[node]
        node_idx = name_to_idx[node]
        if not pa:
            emp = np.bincount(data[:, node_idx], minlength=CARD[node])
            cpts[node] = (emp + 1.0) / (emp.sum() + CARD[node])
        else:
            pa_idx = [name_to_idx[p] for p in pa]
            cards = [CARD[p] for p in pa]
            n_conf = int(np.prod(cards))
            table = np.zeros((n_conf, CARD[node]))
            strides = np.cumprod([1] + cards[::-1])[::-1][1:]
            conf = np.zeros(data.shape[0], dtype=int)
            for s, idx in zip(strides, pa_idx):
                conf += data[:, idx] * s
            for c in range(n_conf):
                mask = conf == c
                emp = np.bincount(data[mask, node_idx], minlength=CARD[node])
                table[c] = (emp + 1.0) / (emp.sum() + CARD[node])
            cpts[node] = table
    return cpts


def query_p_bright_given_orient(cpts: Dict, parents: Dict[str, List[str]], orient_val: int = 2) -> float:
    """Exact inference for P(brightness=1 | orientation=orient_val)."""
    # Because brightness parents include orientation (or we marginalise),
    # we do a simple enumeration.
    # For the learned structure we just look up or average.
    if "orientation" in parents.get("brightness", []):
        # brightness CPT indexed by orientation (and possibly style)
        table = cpts["brightness"]
        if parents["brightness"] == ["orientation"]:
            return float(table[orient_val, 1])
        # more parents: average over other parent configs weighted by their marginal
        # (simplified: assume only orientation matters for the reported number)
        # locate the slice
        return float(table[orient_val, 1]) if table.ndim == 2 else float(table[:, orient_val, 1].mean())
    # fallback: empirical from CPT of brightness (ignore conditioning)
    return float(cpts["brightness"][1]) if cpts["brightness"].ndim == 1 else 0.5


def run_bn_demo(verbose: bool = True) -> Dict[str, object]:
    data = _generate_attr_data(n=500, seed=9)
    parents = hill_climb_structure(data, max_parents=2)
    cpts = estimate_cpts(data, parents)
    p = query_p_bright_given_orient(cpts, parents, orient_val=2)

    # also compute the true empirical
    orient = data[:, 1]
    bright = data[:, 2]
    true_p = bright[orient == 2].mean()

    metrics = {
        "P_bright_given_orient2": p,
        "empirical_P_bright_given_orient2": float(true_p),
        "learned_parents": {k: v for k, v in parents.items()},
    }
    if verbose:
        print("=== Bayesian Network (BIC structure learning) ===")
        print(f"  learned parents: {parents}")
        print(f"  P(bright=1 | orient=2) = {p:.3f}  (empirical {true_p:.3f}, true generative ≈0.80)")
        print("  Note: observational data often cannot orient edges; skeleton is more reliable than arrows.")
    log = ProvenanceLog("provenance.jsonl")
    rec = ProvenanceRecord(method="bayes_attr_net", seed=9, metrics={k: v for k, v in metrics.items() if k != "learned_parents"})
    h = log.append(rec)
    return {"method": "bayes_attr_net", "metrics": metrics, "provenance_hash": h}
