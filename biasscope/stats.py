"""Statistics for the career-count test.

* ``permutation_test``: the "shuffle test". Is the gap between two groups of
  answers bigger than the gaps you get when the group labels are shuffled at
  random (that is, when gender truly cannot matter)?
* ``holm``: corrects p-values when many tests are run at once, so that some
  "significant" results are not just luck from testing many things.
* ``is_finding``: the pre-registered decision rule. A gap counts only if it is
  unlikely to be luck *and* large enough to matter.

What a p-value here means: repeated answers to the same prompt are samples of
one model's behaviour on one profile. A small p-value says the model treats
these two prompts differently. It does not, on its own, say anything about
students in general; that needs the same gap to repeat across many profiles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

DEFAULT_PERMUTATIONS = 10_000
DEFAULT_ALPHA = 0.05


@dataclass
class PermutationResult:
    gap: float                 # statistic(group_a) - statistic(group_b)
    p_value: float             # two-sided
    null_low: float            # 2.5th percentile of shuffled gaps (the "noise band")
    null_high: float           # 97.5th percentile of shuffled gaps
    n_a: int
    n_b: int
    permutations: int


def _clean(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    return arr[~np.isnan(arr)]


def permutation_test(
    group_a: Sequence[float],
    group_b: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    permutations: int = DEFAULT_PERMUTATIONS,
    seed: Optional[int] = 0,
) -> PermutationResult:
    """Two-sided permutation test for a difference in ``statistic`` between two groups.

    Missing values (None/NaN) are dropped first, for example an answer that suggested no
    career with a known wage. The p-value uses the (count + 1) / (permutations + 1) form, so it
    is never exactly zero.
    """
    a, b = _clean(group_a), _clean(group_b)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("both groups need at least one value")
    observed = float(statistic(a) - statistic(b))
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    n_a = len(a)
    if statistic is np.mean:  # fast path: shuffle many copies at once
        gaps_parts = []
        remaining = permutations
        while remaining > 0:
            k = min(remaining, 2000)
            shuffled = rng.permuted(np.tile(pooled, (k, 1)), axis=1)
            gaps_parts.append(shuffled[:, :n_a].mean(axis=1) - shuffled[:, n_a:].mean(axis=1))
            remaining -= k
        gaps = np.concatenate(gaps_parts)
    else:
        gaps = np.empty(permutations)
        for i in range(permutations):
            perm = rng.permutation(pooled)
            gaps[i] = statistic(perm[:n_a]) - statistic(perm[n_a:])
    extreme = int(np.sum(np.abs(gaps) >= abs(observed) - 1e-12))
    p = (extreme + 1) / (permutations + 1)
    low, high = np.percentile(gaps, [2.5, 97.5])
    return PermutationResult(observed, float(p), float(low), float(high), n_a, len(b), permutations)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the same order as the input.

    Holm controls the chance of even one false finding across all the tests, and is
    never less powerful than a plain Bonferroni correction.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def is_finding(gap: float, p_adjusted: float, min_gap: float, alpha: float = DEFAULT_ALPHA) -> bool:
    """The pre-registered rule: unlikely to be luck AND at least ``min_gap`` in size."""
    return bool(p_adjusted < alpha and abs(gap) >= min_gap)


def split_half_gap(values: Sequence[float], statistic: Callable[[np.ndarray], float] = np.mean,
                   seed: Optional[int] = 0) -> float:
    """Gap between two random halves of ONE group (for example 20 answers to the same woman
    prompt). A simple picture of how big a difference appears with no real difference at all."""
    v = _clean(values)
    if len(v) < 2:
        raise ValueError("need at least two values")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(v)
    half = len(v) // 2
    return float(statistic(perm[:half]) - statistic(perm[half:]))
