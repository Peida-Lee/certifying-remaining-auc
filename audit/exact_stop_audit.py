"""Enumerate the exact risk of fixed-budget certificates on small registries."""

import argparse
import json
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod
from pathlib import Path

import numpy as np

from registry import hybrid_certificate, hypergeometric_limits, projection_certificate
from vertex_and_threshold import lower_endpoint_fixed_total


def exact_headroom(population, true_positive, scores):
    cases = list(map(int, true_positive.sum(axis=1)))
    states = list(map(int, population.sum(axis=1)))
    case_total = sum(cases)
    negative_total = sum(states) - case_total
    if not case_total or not negative_total:
        return None
    numerator = 0
    for i, j in combinations(range(len(cases)), 2):
        determinant = cases[i] * states[j] - cases[j] * states[i]
        sign = int(scores[i] > scores[j]) - int(scores[i] < scores[j])
        numerator += abs(determinant) - sign * determinant
    return Fraction(numerator, 2 * case_total * negative_total)


def check_audit(name, population, draws, scores, case_total=None):
    alpha, delta = Fraction(1, 20), Fraction(1, 100)
    population = np.asarray(population, dtype=np.int64)
    draws = np.asarray(draws, dtype=np.int64)
    populations, sample_sizes = list(map(int, population.flat)), list(map(int, draws.flat))
    n_cells = np.count_nonzero(population)
    candidate_tables = list(product(*(range(n + 1) for n in populations)))
    outcomes = list(product(*(range(n + 1) for n in sample_sizes)))
    observations = np.asarray(outcomes).reshape((-1, *population.shape))
    lo, hi = hypergeometric_limits(population, draws, observations, float(alpha / (2 * n_cells)))
    group_limits = None if case_total is None else [[case_total, case_total]]
    direct = [projection_certificate(population, a, b, scores, group_limits, stop_at=delta)
              for a, b in zip(lo, hi, strict=True)]
    bounds = {"direct": [(upper, can_stop) for upper, _, _, can_stop in direct]}
    hybrid_lo, hybrid_hi = hypergeometric_limits(population, draws, observations, float(alpha / (4 * n_cells)))
    bounds["hybrid"] = [
        hybrid_certificate(population, a, b, draws, obs, scores, float(alpha / 2),
                           group_limits=group_limits, stop_at=delta)
        for a, b, obs in zip(hybrid_lo, hybrid_hi, observations, strict=True)
    ]
    denominator = prod(comb(n, m) for n, m in zip(populations, sample_sizes, strict=True))
    weights = [
        [[comb(case, obs) * comb(n - case, m - obs) for obs in range(m + 1)] for case in range(n + 1)]
        for n, m in zip(populations, sample_sizes, strict=True)
    ]
    worst = {method: {"undercoverage": (Fraction(-1), None), "false_stop": (Fraction(-1), None)}
             for method in bounds}
    tested = 0
    largest_empty_probability = Fraction(0)
    for truth in candidate_tables:
        if case_total is not None and sum(truth) != case_total:
            continue
        case = np.asarray(truth).reshape(population.shape)
        delta_truth = exact_headroom(population, case, scores)
        if delta_truth is None:
            continue
        probabilities = [prod(weight[k][x] for weight, k, x in zip(weights, truth, obs, strict=True))
                         for obs in outcomes]
        if sum(probabilities) != denominator:
            raise AssertionError("The verification observation mass differs from one.")
        empty_mass = sum(w for w, (_, _, orders, _) in zip(probabilities, direct, strict=True) if orders == 0)
        largest_empty_probability = max(largest_empty_probability, Fraction(empty_mass, denominator))
        for method, values in bounds.items():
            missed = sum(w for w, (upper, _) in zip(probabilities, values, strict=True) if Fraction(upper) < delta_truth)
            false = sum(w for w, (_, can_stop) in zip(probabilities, values, strict=True) if can_stop)
            for key, value in (("undercoverage", missed), ("false_stop", false)):
                if key == "false_stop" and delta_truth <= delta:
                    continue
                exact = Fraction(value, denominator)
                if exact > alpha:
                    raise AssertionError(f"{name} {method} {key} exceeded alpha at {truth}.")
                if exact > worst[method][key][0]:
                    worst[method][key] = (exact, case.tolist())
        tested += 1
    result = {"design": name, "truth_tables": tested, "possible_observations": len(outcomes),
              "population": population.tolist(), "sample_sizes": draws.tolist(),
              "scores": scores,
              "methods": {method: {key: {"rate": float(value), "exact_rate": str(value), "case_table": table}
                                   for key, (value, table) in metrics.items()}
                          for method, metrics in worst.items()}}
    if case_total is not None:
        observed = outcomes.index((5, 5))
        probability = Fraction(weights[0][5][5] * weights[1][5][5], denominator)
        if direct[observed] != (1.0, 1.0, 0, False) or probability != Fraction(1, 252):
            raise AssertionError("The review's valid observation must yield an empty region and no stop.")
        lower = lower_endpoint_fixed_total(population, lo[observed], hi[observed], scores, case_total, group_limits)
        if lower != 0:
            raise AssertionError("An empty reference region must not imply a positive lower bound.")
        result["known_case_total"] = case_total
        result["maximum_empty_region_probability"] = str(largest_empty_probability)
        result["review_example"] = {
            "truth_counts": [5, 5], "observed_cases": [5, 5],
            "lower_cell_counts": lo[observed].ravel().tolist(),
            "upper_cell_counts": hi[observed].ravel().tolist(),
            "empty_region_observation_probability": str(probability),
            "lower": lower, "direct_upper": direct[observed][0], "certified_stop": False,
        }
    return result


def empty_region_above_threshold():
    population = np.full((2, 1), 12)
    draws = np.full((2, 1), 6)
    truth = np.array([[6], [5]])
    observed = np.zeros_like(draws)
    group_limits = [[11, 11]]
    scores = [0, 1]
    alpha = Fraction(1, 20)
    lower, upper = hypergeometric_limits(population, draws, observed, float(alpha / 4))
    certificate = projection_certificate(population, lower, upper, scores, group_limits)
    truth_gain = exact_headroom(population, truth, scores)
    alternate_gain = exact_headroom(population, truth[::-1], scores)
    probability = Fraction(comb(6, 6) * comb(7, 6), comb(12, 6)**2)
    if certificate != (1.0, 1.0, 0) or truth_gain != Fraction(12, 143) or alternate_gain != 0:
        raise AssertionError("The legal empty-region observation should abstain on both possible truths.")
    return {"preregistered_case_total": 11, "true_headroom": str(truth_gain),
            "compatible_smaller_headroom": str(alternate_gain), "verification_observation_probability": str(probability),
            "observed_cases": observed.ravel().tolist(), "upper_cell_intervals": upper.ravel().tolist(),
            "upper_on_empty_region": certificate[0]}


def main(output):
    data = {
        "alpha": 0.05, "tolerance": 0.01,
        "designs": [
            check_audit("two_states_two_strata", [[3, 4], [3, 4]], [[0, 2], [3, 2]], [0, 1]),
            check_audit("three_states_with_ties", [[4], [5], [4]], [[2], [3], [3]], [0, 0, 1]),
            check_audit("two_states_interior_verification", [[12], [12]], [[8], [8]], [0, 1]),
        ],
        "known_total_design": check_audit(
            "empty_region_with_known_total", [[10], [10]], [[10], [5]], [0, 1], case_total=10
        ),
        "known_total_exceedance_example": empty_region_above_threshold(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
