"""Exact composite inference when one known subtotal leaves two unknown cells."""

import argparse
import json
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

from exact_stop_audit import exact_headroom
from registry import hypergeometric_limits
from threshold_power_ceiling import hypergeometric_counts
from verification_study import proportional_apportion


SHARES = ("0.40", "0.60", *(f"0.{p}" for p in range(80, 91)), "0.95", "0.99", "1.00")


def observed_counts(size, positives, draws):
    result = np.zeros(draws + 1, dtype=object)
    for observed, weight in hypergeometric_counts(size, positives, draws).items():
        result[observed] = weight
    return result


def draw_weights(sizes, subtotal, draws, cases):
    return (observed_counts(sizes[0], cases, draws[0]),
            observed_counts(sizes[1], subtotal - cases, draws[1]))


def threshold_stop(sizes, subtotal, draws, allowed, good, size_limit):
    """Control the two null tails separately at their nearest boundary tables."""
    possible_statistics = sum(draws) + 1
    left, right = np.zeros(possible_statistics, dtype=object), np.zeros(possible_statistics, dtype=object)
    if allowed[0] < good[0]:
        a, b = draw_weights(sizes, subtotal, draws, good[0] - 1)
        left = np.cumsum(np.convolve(a, b[::-1])[::-1])[::-1]
    if good[1] < allowed[1]:
        a, b = draw_weights(sizes, subtotal, draws, good[1] + 1)
        right = np.cumsum(np.convolve(a, b[::-1]))
    stop = (left <= size_limit) & (right <= size_limit)
    upper_size = max(max(left[stop], default=0), max(right[stop], default=0))
    return stop, int(upper_size)


def box_stop(sizes, subtotal, draws, good, alpha):
    """Project exact single-cell intervals with the same known subtotal."""
    observations = [np.arange(d + 1) for d in draws]
    tail = float(alpha / 4)
    L0, U0 = hypergeometric_limits(sizes[0], draws[0], observations[0], tail)
    L1, U1 = hypergeometric_limits(sizes[1], draws[1], observations[1], tail)
    lower = np.maximum(L0[:, None], subtotal - U1[None, :])
    upper = np.minimum(U0[:, None], subtotal - L1[None, :])
    return (lower <= upper) & (lower >= good[0]) & (upper <= good[1])


def validate_inversion(sizes, subtotal, draws, allowed, gaps, alpha, tolerance, expected_stop):
    """Invert the nested tests and enumerate coverage at every eligible truth."""
    denominator = comb(sizes[0], draws[0]) * comb(sizes[1], draws[1])
    values = sorted(set(gaps.values()))
    assigned = np.full(sum(draws) + 1, -1)
    for j, value in enumerate(values):
        within = [r for r, gap in gaps.items() if gap <= value]
        stop, _ = threshold_stop(sizes, subtotal, draws, allowed, (min(within), max(within)), alpha * denominator)
        if np.any((assigned >= 0) & ~stop):
            raise AssertionError("The inverted rejection sets must be nested.")
        assigned[stop & (assigned < 0)] = j
    assert np.all(assigned >= 0)
    endpoints = np.asarray(values, dtype=object)[assigned]
    np.testing.assert_array_equal(endpoints <= tolerance, expected_stop)
    maximum_miss = 0
    for r, truth in gaps.items():
        a, b = draw_weights(sizes, subtotal, draws, r)
        mass = np.convolve(a, b[::-1])
        missed = sum(mass[endpoints < truth])
        maximum_miss = max(maximum_miss, missed)
    assert Fraction(maximum_miss, denominator) <= alpha
    return {"exact_miscoverage_max": float(Fraction(maximum_miss, denominator)),
            "true_tables": len(gaps), "distinct_endpoint_values": len(set(endpoints))}


def study(reference):
    above, below = (reference["truth"][side] for side in ("above_threshold", "below_threshold"))
    population = np.asarray(above["ordinary_cells"])
    a, b = (np.asarray(world["latent_cell_counts"]) for world in (above, below))
    changed = a != b
    row0, row1 = np.argwhere(changed)
    assert changed.sum() == 2 and row0[1] == row1[1]
    sizes = list(map(int, population[changed]))
    subtotal = int(a[changed].sum())
    assert subtotal == int(b[changed].sum())
    scores = above["frozen_scores"]
    alpha = Fraction(str(reference["protocol"]["confidence_error"]))
    tolerance = Fraction(str(reference["protocol"]["minimum_useful_gain"]))
    allowed = (max(0, subtotal - sizes[1]), min(subtotal, sizes[0]))
    candidates = a.copy()
    gaps = {}
    for cases in range(allowed[0], allowed[1] + 1):
        candidates[changed] = [cases, subtotal - cases]
        gaps[cases] = exact_headroom(population, candidates, scores)
    good_cases = [cases for cases, gap in gaps.items() if gap <= tolerance]
    good = (min(good_cases), max(good_cases))
    assert good_cases == list(range(good[0], good[1] + 1))
    first_above, first_below = int(a[tuple(row0)]), int(b[tuple(row0)])
    assert gaps[first_below] <= tolerance < gaps[first_above]
    evaluated = {"above": first_above, "below": first_below}
    if good[0] > allowed[0]:
        evaluated["lower_null_boundary"] = good[0] - 1
    if good[1] < allowed[1]:
        evaluated["upper_null_boundary"] = good[1] + 1

    sizes_array = np.asarray(sizes)
    base_labels = int(population.sum()) - sum(sizes)
    rows = []
    for share in SHARES:
        draws = list(map(int, proportional_apportion(
            sizes_array, sizes_array, round(sum(sizes) * Fraction(share)))))
        denominator = comb(sizes[0], draws[0]) * comb(sizes[1], draws[1])
        stop, size_upper = threshold_stop(sizes, subtotal, draws, allowed, good, alpha * denominator)
        cell_bounds = box_stop(sizes, subtotal, draws, good, alpha)
        probabilities = {}
        for label, cases in evaluated.items():
            w0, w1 = draw_weights(sizes, subtotal, draws, cases)
            statistic = np.convolve(w0, w1[::-1])
            assert sum(statistic) == denominator
            tail_stop = Fraction(sum(statistic[stop]), denominator)
            projection_stop = Fraction(w0 @ cell_bounds @ w1, denominator)
            if gaps[cases] > tolerance and max(tail_stop, projection_stop) > alpha:
                raise AssertionError("A known threshold-exceeding table has too much stopping power.")
            probabilities[label] = {"tail_test": float(tail_stop), "projection": float(projection_stop)}
        result = {"fraction_of_two_cells": share, "two_cell_labels": draws,
                  "total_labels": base_labels + sum(draws),
                  "maximum_null_tail_upper": float(Fraction(size_upper, denominator)),
                  "stop_probabilities": probabilities}
        if share == "0.81":
            result["inversion_check"] = validate_inversion(sizes, subtotal, draws, allowed, gaps, alpha, tolerance, stop)
        rows.append(result)
    return {"total_population": int(population.sum()), "base_labels": base_labels,
            "two_cell_capacity": sizes, "known_subtotal": subtotal, "possible_first_cell_counts": allowed,
            "certifiable_first_cell_counts": good,
            "evaluation_tables": {name: {"first_cell_cases": k, "headroom": str(gaps[k])}
                                  for name, k in evaluated.items()},
            "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = study(json.loads(args.reference.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
