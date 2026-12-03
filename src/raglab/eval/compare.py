"""Is system B really better than system A, or is the gap noise?

Paired randomization test (Smucker et al., CIKM 2007, recommended for IR evaluation): under
the null hypothesis the two systems are interchangeable, so swapping their scores on any
query is equally likely. We flip each query's pair at random many times and count how often
the mean difference is at least as large as the one observed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Comparison:
    metric: str
    mean_a: float
    mean_b: float
    delta: float
    p_value: float
    wins: int  # queries where B > A
    losses: int
    ties: int
    n: int


def paired_randomization_test(
    a: dict[str, dict[str, float]],
    b: dict[str, dict[str, float]],
    metric: str,
    trials: int = 10_000,
    seed: int = 0,
) -> Comparison:
    qids = sorted(set(a) & set(b))
    if not qids:
        raise ValueError("the two runs share no queries")
    sa = np.array([a[q][metric] for q in qids])
    sb = np.array([b[q][metric] for q in qids])
    diff = sb - sa
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(trials, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    # +1 smoothing: the observed assignment is one of the possible permutations.
    p = (np.sum(null >= observed - 1e-12) + 1) / (trials + 1)
    return Comparison(
        metric=metric,
        mean_a=float(sa.mean()),
        mean_b=float(sb.mean()),
        delta=float(diff.mean()),
        p_value=float(p),
        wins=int(np.sum(diff > 1e-12)),
        losses=int(np.sum(diff < -1e-12)),
        ties=int(np.sum(np.abs(diff) <= 1e-12)),
        n=len(qids),
    )
