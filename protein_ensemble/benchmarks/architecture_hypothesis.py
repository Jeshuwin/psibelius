"""Small-sample, exact separation tests for structural-architecture profiles."""

from __future__ import annotations

import itertools
import math
from statistics import fmean


def exact_separation_test(within: list[float], cross: list[float], *, higher_is_better: bool) -> dict[str, float | int]:
    """Exact one-sided permutation test for an illustrative control comparison.

    The function tests whether the within-design values are more favourable than
    cross-design values. It assumes exchangeability and is therefore a
    descriptive diagnostic for crystal-copy controls, not a substitute for an
    independent benchmark.
    """

    if not within or not cross:
        raise ValueError("Both comparison groups must contain at least one value.")
    sign = 1.0 if higher_is_better else -1.0
    values = [sign * value for value in within + cross]
    group_size = len(within)
    observed = fmean(values[:group_size]) - fmean(values[group_size:])
    as_or_more_extreme = 0
    total = 0
    indices = range(len(values))
    for selected in itertools.combinations(indices, group_size):
        selected_set = set(selected)
        left = [values[index] for index in indices if index in selected_set]
        right = [values[index] for index in indices if index not in selected_set]
        statistic = fmean(left) - fmean(right)
        as_or_more_extreme += int(statistic >= observed - 1e-12)
        total += 1
    return {
        "within_mean": fmean(within),
        "cross_mean": fmean(cross),
        "favourable_difference": sign * (fmean(within) - fmean(cross)),
        "exact_one_sided_p": as_or_more_extreme / total,
        "permutation_count": total,
        "n_within": len(within),
        "n_cross": len(cross),
    }
