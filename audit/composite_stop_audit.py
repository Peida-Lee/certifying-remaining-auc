"""Compare exact fixed-budget stopping rules under the complete composite null."""

import argparse
import json
from fractions import Fraction
from itertools import product
from math import comb, prod
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from exact_stop_audit import exact_headroom
from registry import hybrid_certificate, hypergeometric_limits, projection_certificate
from verification_study import proportional_apportion


PROTOCOL = Path(__file__).with_name("composite_stop_protocol.json")


def audit_law(population, draws, tables):
    """Return the joint verification law in exact integer weights."""
    sizes = population.ravel().tolist()
    draws = draws.ravel().tolist()
    observations = np.asarray(list(product(*(range(n + 1) for n in draws))))
    denominator = prod(comb(n, d) for n, d in zip(sizes, draws, strict=True))
    weights = np.ones((len(tables), len(observations)), dtype=np.int64)
    for j, (n, d) in enumerate(zip(sizes, draws, strict=True)):
        lookup = np.asarray([
            [comb(k, x) * comb(n - k, d - x) if x <= k and d - x <= n - k else 0
             for x in range(d + 1)]
            for k in range(n + 1)
        ], dtype=np.int64)
        weights *= lookup[tables[:, j, None], observations[None, :, j]]
    np.testing.assert_array_equal(weights.sum(axis=1), denominator)
    possible = weights.any(axis=0)
    return observations[possible, :, None], weights[:, possible], denominator


def likelihood_rejections(weights, null, denominator, alpha):
    """Calibrate the profile likelihood ratio against every null table."""
    null_weights = weights[null]
    ratios = [Fraction(int(a), int(b)) for a, b in
              zip(null_weights.max(axis=0), weights.max(axis=0), strict=True)]
    groups = {}
    for j, ratio in enumerate(ratios):
        groups.setdefault(ratio, []).append(j)
    tail_mass = np.zeros(len(null_weights), dtype=np.int64)
    stopped = np.zeros(weights.shape[1], dtype=bool)
    for _, columns in sorted(groups.items()):
        tail_mass += null_weights[:, columns].sum(axis=1)
        if Fraction(int(tail_mass.max()), denominator) > alpha:
            break
        stopped[columns] = True
    return stopped


def projection_rejections(population, draws, observed, scores, group_limits, alpha, tolerance):
    cells = len(scores)
    lower, upper = hypergeometric_limits(population, draws, observed, float(alpha / (2 * cells)))
    half_lower, half_upper = hypergeometric_limits(population, draws, observed, float(alpha / (4 * cells)))
    direct = np.asarray([projection_certificate(population, lo, hi, scores, group_limits, stop_at=tolerance)[3]
                         for lo, hi in zip(lower, upper, strict=True)])
    hybrid = np.asarray([hybrid_certificate(population, lo, hi, draws, cases, scores, float(alpha / 2),
                                           group_limits=group_limits, stop_at=tolerance)[1]
                         for lo, hi, cases in zip(half_lower, half_upper, observed, strict=True)])
    return {"direct": direct, "hybrid": hybrid}


def optimal_power_bounds(weights, null, denominator, alpha):
    """Solve the minimax LP and certify its power on both sides using rationals."""
    null_weights, alternative_weights = weights[null], weights[~null]
    probability_null = null_weights / denominator
    probability_alternative = alternative_weights / denominator
    n = weights.shape[1]
    constraints = np.vstack((
        np.column_stack((probability_null, np.zeros(len(null_weights)))),
        np.column_stack((-probability_alternative, np.ones(len(alternative_weights)))),
    ))
    fit = linprog(
        np.r_[np.zeros(n), -1.0],
        A_ub=constraints, b_ub=np.r_[np.full(len(null_weights), float(alpha)), np.zeros(len(alternative_weights))],
        bounds=[(0, 1)] * n + [(None, None)], method="highs",
    )
    if not fit.success:
        raise ArithmeticError(f"Minimax power optimization failed: {fit.message}")

    resolution = 2**36
    chosen = np.floor(np.clip(fit.x[:n], 0, 1) * resolution).astype(np.int64).astype(object)
    max_size_numerator = int((null_weights @ chosen).max())
    allowed = int(alpha * denominator * resolution)
    if max_size_numerator > allowed:
        chosen = chosen * allowed // max_size_numerator
    assert int((null_weights @ chosen).max()) <= allowed
    lower = Fraction(int((alternative_weights @ chosen).min()), denominator * resolution)

    # Any mix of alternatives and any nonnegative null multipliers bound
    # worst-case power from above, even if the LP's proposed dual is inexact.
    multipliers = [Fraction(float(max(0, -x))) for x in fit.ineqlin.marginals]
    penalties = multipliers[:len(null_weights)]
    mixture = multipliers[len(null_weights):]
    mixture_total = sum(mixture)
    if not mixture_total:
        raise ArithmeticError("The power LP supplied no alternative mixture.")
    residual = np.zeros(n, dtype=object)
    for multiplier, row in zip(mixture, alternative_weights, strict=True):
        if multiplier:
            residual += (multiplier / mixture_total) * row.astype(object)
    for multiplier, row in zip(penalties, null_weights, strict=True):
        if multiplier:
            residual -= multiplier * row.astype(object)
    positive_residual = sum((max(0, term) for term in residual), Fraction(0))
    upper = min(Fraction(1), alpha * sum(penalties) + positive_residual / denominator)
    if not 0 <= upper - lower <= Fraction(1, 10**6):
        raise ArithmeticError(f"Unverified minimax power interval: {lower} to {upper}")
    return lower, upper


def method_results(stopped, tables, weights, null, boundary, denominator, alpha):
    mass = weights @ stopped.astype(np.int64)
    size = Fraction(int(mass[null].max()), denominator)
    if size > alpha:
        raise AssertionError(f"A stopping rule exceeded its exact worst-case size: {size}")
    good = np.flatnonzero(~null)
    worst = good[np.argmin(mass[good])]
    return {
        "worst_false_stop": str(size),
        "minimum_power": str(Fraction(int(mass[worst]), denominator)),
        "least_favorable_stop_table": tables[worst].tolist(),
        "minimum_near_threshold_power": str(Fraction(int(mass[boundary].min()), denominator)),
        "maximum_near_threshold_power": str(Fraction(int(mass[boundary].max()), denominator)),
    }


def study(design, alpha, tolerance, power_target):
    population = np.asarray(design["population"])[:, None]
    scores = design["frozen_score"]
    known = design["known_case_total"]
    group = None if known is None else [[known, known]]
    cases, gaps = [], []
    for counts in product(*(range(n + 1) for n in design["population"])):
        if known is not None and sum(counts) != known:
            continue
        gap = exact_headroom(population, np.asarray(counts)[:, None], scores)
        if gap is not None:
            cases.append(counts)
            gaps.append(gap)
    tables = np.asarray(cases, dtype=np.int64)
    null = np.array([gap > tolerance for gap in gaps])
    nearest = max(gap for gap in gaps if gap <= tolerance)
    boundary = np.array([gap == nearest for gap in gaps])
    eligible = {}
    rows = []
    for labels in design["labels"]:
        draws = proportional_apportion(population, population, labels)
        observed, weights, denominator = audit_law(population, draws, tables)
        methods = projection_rejections(population, draws, observed, scores, group, alpha, tolerance)
        methods["profile_likelihood"] = likelihood_rejections(weights, null, denominator, alpha)
        values = {name: method_results(rule, tables, weights, null, boundary, denominator, alpha)
                  for name, rule in methods.items()}
        lower, upper = optimal_power_bounds(weights, null, denominator, alpha)
        for name, value in values.items():
            power = Fraction(value["minimum_power"])
            if power > upper:
                raise AssertionError("A feasible method exceeds the certified minimax ceiling.")
            if power >= power_target:
                eligible.setdefault(name, labels)
        if lower >= power_target:
            eligible.setdefault("randomized_minimax", labels)
        rows.append({
            "labels": labels, "draws": draws.ravel().tolist(), "possible_observations": len(observed),
            "methods": values, "minimax_power_lower": str(lower), "minimax_power_upper": str(upper),
        })
    return {
        "design": design, "null_tables": int(null.sum()), "stop_tables": int((~null).sum()),
        "nearest_stop_gain": str(nearest), "nearest_nonstop_gain": str(min(gap for gap in gaps if gap > tolerance)),
        "first_tested_budget_meeting_minimum_power": eligible, "budgets": rows,
    }


def main(output):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    tolerance = Fraction(protocol["tolerance"])
    alpha = Fraction(protocol["alpha"])
    power_target = Fraction(protocol["minimum_stopping_power"])
    studies = [study(design, alpha, tolerance, power_target) for design in protocol["designs"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"protocol": protocol, "studies": studies}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
