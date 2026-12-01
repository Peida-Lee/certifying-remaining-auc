"""Exact small-design comparisons under each certificate's sampling model."""

import argparse
import json
from heapq import heappop, heappush
from itertools import product
from math import comb, factorial
from pathlib import Path

import numpy as np
from scipy.stats import binom

from clean_bounds import ROUNDING_ALLOWANCE, binomial_limits, comparison_sign
from registry import hypergeometric_limits


ALPHA, DELTA = 0.05, 0.01


def likelihood_region(weights, reciprocal_alpha):
    """Invert the exact likelihood-ratio test, including the entire boundary tie."""
    best = weights.max(axis=0)
    ratios = weights / best
    order = np.argsort(ratios, axis=1, kind="stable")
    sorted_ratio = np.take_along_axis(ratios, order, axis=1)
    accumulated = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    total = weights.sum(axis=1)
    accepted = np.empty_like(weights, dtype=bool)
    for i, (ratio, reference) in enumerate(zip(ratios, sorted_ratio, strict=True)):
        ends = np.searchsorted(reference, ratio, side="right") - 1
        accepted[i] = reciprocal_alpha * accumulated[i, ends] > total[i]
    return accepted


def score_quantities(p, q, scores):
    i, j = np.triu_indices(len(scores), 1)
    d = p[..., i] * q[..., j] - p[..., j] * q[..., i]
    signed = d * comparison_sign(scores[i], scores[j])
    pair_gap = (np.abs(d) - signed) / 2
    return pair_gap, 0.5 + np.abs(d).sum(axis=-1) / 2, 0.5 + signed.sum(axis=-1) / 2


def summarize(limits, observation_probability, gap):
    coverage = limits >= gap - 1e-12
    stop = limits <= DELTA
    return {
        "true_gap": float(gap),
        "coverage": float(observation_probability[coverage].sum()),
        "mean_upper": float(observation_probability @ limits),
        "stop_probability": float(observation_probability[stop].sum()),
        "false_stop_probability": float(observation_probability[stop].sum()) if gap > DELTA else 0.0,
    }


def registry_comparison():
    """Joint product hypergeometric inversion versus simultaneous cell limits."""
    size, draws, states = 8, 4, 4
    totals = np.asarray(list(product(range(size + 1), repeat=states)))
    totals = totals[(totals.sum(axis=1) > 0) & (totals.sum(axis=1) < size * states)]
    observations = np.asarray(list(product(range(draws + 1), repeat=states)))
    # All candidate and observation tables have the same denominator.
    local = np.array([[comb(k, x) * comb(size - k, draws - x) for x in range(draws + 1)]
                      for k in range(size + 1)], dtype=np.int64)
    weights = local[totals[:, None, :], observations[None, :, :]].prod(axis=2)
    denominator = comb(size, draws) ** states
    joint = likelihood_region(weights, reciprocal_alpha=20)
    lower, upper = hypergeometric_limits(size, draws, observations, ALPHA / (2 * states))
    rectangle = ((totals[:, None, :] >= lower) & (totals[:, None, :] <= upper)).all(axis=-1)
    p, q = totals / totals.sum(axis=1, keepdims=True), (size - totals) / (size - totals).sum(axis=1, keepdims=True)
    pairs, oracle, frozen = score_quantities(p, q, np.arange(states))
    gap = pairs.sum(axis=1)
    limits = {name: [] for name in ("rectangle_direct", "rectangle_split", "rectangle_pairwise", "joint_direct")}
    for mask, joint_mask in zip(rectangle.T, joint.T, strict=True):
        limits["rectangle_direct"].append(gap[mask].max(initial=0) if mask.any() else 1.0)
        limits["rectangle_split"].append(min(1.0, oracle[mask].max() - frozen[mask].min()) if mask.any() else 1.0)
        limits["rectangle_pairwise"].append(min(1.0, pairs[mask].max(axis=0).sum()) if mask.any() else 1.0)
        limits["joint_direct"].append(gap[joint_mask].max(initial=0) if joint_mask.any() else 1.0)
    limits = {name: np.asarray(values) for name, values in limits.items()}
    rows = []
    for truth in ((1, 3, 5, 7), (4, 4, 4, 4), (1, 4, 3, 8), (7, 5, 3, 1)):
        index = np.flatnonzero(np.all(totals == truth, axis=1)).item()
        for method, values in limits.items():
            rows.append({"positives": truth, "method": method, **summarize(values, weights[index] / denominator, gap[index])})
    minimum = (weights * joint).sum(axis=1).min() / denominator
    assert minimum >= 1 - ALPHA - 1e-12
    return {"candidate_tables": len(totals), "observable_tables": len(observations),
            "minimum_joint_region_coverage": float(minimum), "results": rows}


def count_vectors(total):
    return np.array([(i, j, total - i - j) for i in range(total + 1) for j in range(total - i + 1)])


def multinomial_comparison():
    """Exact multinomial comparison on a declared lattice of class probabilities."""
    class_total, draws = 10, 14
    possible = count_vectors(class_total)
    observations = count_vectors(draws)
    multinomial_coefficient = np.array([factorial(draws) // np.prod([factorial(int(x)) for x in row])
                                       for row in observations], dtype=np.int64)
    weights = np.prod(possible[:, None, :] ** observations[None, :, :], axis=2) * multinomial_coefficient
    denominator = class_total**draws
    assert np.all(weights.sum(axis=1) == denominator)
    joint = likelihood_region(weights, reciprocal_alpha=40)
    probabilities = possible / class_total
    lower, upper = binomial_limits(observations, draws, ALPHA / 12)
    rectangle = ((probabilities[:, None, :] >= lower) & (probabilities[:, None, :] <= upper)).all(axis=-1)
    pairs, oracle, frozen = score_quantities(probabilities[:, None, :], probabilities[None, :, :], np.arange(3))
    gap = pairs.sum(axis=-1)
    limits = {name: np.empty((len(observations), len(observations)))
              for name in ("rectangle_direct", "rectangle_split", "rectangle_pairwise", "joint_direct")}
    for a in range(len(observations)):
        for b in range(len(observations)):
            mask = rectangle[:, a, None] & rectangle[None, :, b]
            joint_mask = joint[:, a, None] & joint[None, :, b]
            limits["rectangle_direct"][a, b] = gap[mask].max(initial=0) if mask.any() else 1.0
            limits["rectangle_split"][a, b] = min(1.0, oracle[mask].max() - frozen[mask].min()) if mask.any() else 1.0
            limits["rectangle_pairwise"][a, b] = min(1.0, pairs[mask].max(axis=0).sum()) if mask.any() else 1.0
            limits["joint_direct"][a, b] = gap[joint_mask].max(initial=0) if joint_mask.any() else 1.0
    rows = []
    for a, b in (((1, 3, 6), (6, 3, 1)), ((3, 3, 4), (3, 3, 4)), ((4, 3, 3), (5, 2, 3))):
        i = np.flatnonzero(np.all(possible == a, axis=1)).item()
        j = np.flatnonzero(np.all(possible == b, axis=1)).item()
        chance = np.outer(weights[i] / denominator, weights[j] / denominator)
        for method, values in limits.items():
            rows.append({"case_masses": a, "control_masses": b, "method": method,
                         **summarize(values.ravel(), chance.ravel(), gap[i, j])})
    minimum = ((weights * joint).sum(axis=1).min() / denominator) ** 2
    assert minimum >= 1 - ALPHA - 1e-12
    return {"known_class_denominator": class_total, "draws_per_class": draws,
            "candidate_masses_per_class": len(possible), "observable_counts_per_class": len(observations),
            "minimum_joint_region_coverage": float(minimum), "results": rows}


def difference_tail(x, size, count_difference, p, q):
    return float(binom.pmf(x, size, p) @ binom.cdf(x + count_difference, size, q))


def rejects_binary_threshold(x, size, difference, delta):
    """Bound the nuisance maximum by monotonicity over a partition."""
    queue = []

    def add_interval(lo, hi):
        # The lower tail increases with the case rate and decreases with the control rate.
        bound = difference_tail(x, size, difference, hi, lo + delta)
        if bound + ROUNDING_ALLOWANCE > ALPHA:
            heappush(queue, (-bound, lo, hi))

    add_interval(0.0, 1 - delta)
    for _ in range(4096):
        if not queue:
            return True
        _, lo, hi = heappop(queue)
        mid = (lo + hi) / 2
        if difference_tail(x, size, difference, mid, mid + delta) + ROUNDING_ALLOWANCE >= ALPHA:
            return False
        add_interval(lo, mid)
        add_interval(mid, hi)
    return False


def binary_comparison():
    rows = []
    for size in (100, 500, 2000):
        x = np.arange(size + 1)
        lo, hi = -size - 1, size
        while hi - lo > 1:
            middle = (hi + lo) // 2
            if rejects_binary_threshold(x, size, middle, DELTA):
                lo = middle
            else:
                hi = middle
        p_lo, q_hi = binomial_limits(x, size, ALPHA / 2)
        cp_cutoff = np.searchsorted(q_hi, p_lo + DELTA, side="right") - 1
        for label, p, q in (("separated", 0.55, 0.45), ("tied", 0.5, 0.5),
                            ("below", 0.498, 0.502), ("above", 0.4949, 0.5051)):
            rows.append({
                "scenario": label, "each_class": size, "true_gap": max(0.0, q - p),
                "exact_difference_stop_probability": difference_tail(x, size, lo, p, q),
                "marginal_cp_stop_probability": float(binom.pmf(x, size, p) @ binom.cdf(cp_cutoff, size, q)),
                "rejection_cutoff_for_control_minus_case_count": lo,
            })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {"finite_registry": registry_comparison(), "known_lattice_multinomial": multinomial_comparison(),
              "independent_binary_samples": binary_comparison()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
