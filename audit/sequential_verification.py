"""Anytime AUC certificates for outcome-adaptive, within-cell random verification."""

import argparse
import json
from fractions import Fraction
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

from clean_bounds import comparison_sign
from exact_stop_audit import exact_headroom
from registry import hypergeometric_limits, projection_certificate
from threshold_power_ceiling import hypergeometric_counts
from verification_study import ROOT, clinical_panels, proportional_apportion, verification_orders


PROTOCOL = Path(__file__).with_name("sequential_verification_protocol.json")


@lru_cache(maxsize=131072)
def mixture_cell_limits(population, draws, cases, alpha):
    """Invert the uniform-mixture likelihood ratio at one within-cell look."""
    physical_min = cases
    physical_max = population - (draws - cases)
    if draws == 0 or draws == population:
        return physical_min, physical_max
    threshold = alpha.numerator * comb(population, draws)
    multiplier = alpha.denominator * (draws + 1)
    controls = draws - cases

    def accepted(hypothesized):
        weight = comb(hypothesized, cases) * comb(population - hypothesized, controls)
        return weight * multiplier >= threshold

    # The integer likelihood increases up to a mode and decreases thereafter.
    mode = min(physical_max, max(physical_min, (population + 1) * cases // draws))
    lo, hi = physical_min, mode
    while lo < hi:
        middle = (lo + hi) // 2
        if accepted(middle):
            hi = middle
        else:
            lo = middle + 1
    lower = lo
    lo, hi = mode, physical_max
    while lo < hi:
        middle = (lo + hi + 1) // 2
        if accepted(middle):
            lo = middle
        else:
            hi = middle - 1
    return lower, lo


def mixture_region(cells, draws, verified, error):
    limits = [mixture_cell_limits(int(N), int(n), int(x), error)
              for N, n, x in zip(cells.flat, draws.flat, verified.flat, strict=True)]
    lower, upper = np.asarray(limits).T
    return lower.reshape(cells.shape), upper.reshape(cells.shape)


def validate_mixture_inversion(alpha):
    checked = 0
    for population in range(1, 25):
        for draws in range(population + 1):
            denominator = comb(population, draws)
            for cases in range(draws + 1):
                weights = [comb(k, cases) * comb(population - k, draws - cases) for k in range(population + 1)]
                assert Fraction(sum(weights), (population + 1) * denominator) == Fraction(1, draws + 1)
                accepted = [k for k, weight in enumerate(weights)
                            if Fraction(weight * (draws + 1), denominator) >= alpha]
                lower, upper = mixture_cell_limits(population, draws, cases, alpha)
                assert accepted == list(range(lower, upper + 1))
                checked += 1
    return checked


def next_batch(cells, previous_draws, previous_cases, scores, size, planned_share, planning_tail):
    """Choose the quotas before seeing the next batch's reference labels."""
    remaining = cells - previous_draws
    if not previous_draws.any() or size == remaining.sum():
        return proportional_apportion(remaining, remaining, size)
    lower, upper = hypergeometric_limits(cells, previous_draws, previous_cases, planning_tail)
    sizes = cells.sum(axis=1)
    a, b = np.triu_indices(len(scores), k=1)
    lo = lower.sum(axis=1)
    hi = upper.sum(axis=1)
    determinant_lo = lo[a] * sizes[b] - hi[b] * sizes[a]
    determinant_hi = hi[a] * sizes[b] - lo[b] * sizes[a]
    sign = comparison_sign(scores[a], scores[b])
    loss_lo = np.abs(determinant_lo) - sign * determinant_lo
    loss_hi = np.abs(determinant_hi) - sign * determinant_hi
    smallest = np.where((determinant_lo <= 0) & (determinant_hi >= 0), 0, np.minimum(loss_lo, loss_hi))
    width = np.maximum(loss_lo, loss_hi) - smallest
    state_capacity = remaining.sum(axis=1)
    width[(state_capacity[a] + state_capacity[b]) == 0] = -1
    target = int(np.argmax(width))
    if width[target] <= 0:
        return proportional_apportion(remaining, remaining, size)
    base = proportional_apportion(remaining, remaining, size - int(size * planned_share))
    still_available = remaining - base
    weights = np.zeros_like(remaining)
    selected = [a[target], b[target]]
    weights[selected] = still_available[selected]
    return base + proportional_apportion(still_available, weights, size - int(base.sum()))


def run_paths(name, cells, truth, scores, config, seed, alpha, tolerance):
    alpha_cell = alpha / int(np.count_nonzero(cells))
    truth_gap = exact_headroom(cells, truth, scores.tolist())
    rng = np.random.default_rng(seed)
    repetitions = config["repetitions"]
    prefixes = verification_orders(cells, truth, repetitions, rng)
    population = int(cells.sum())
    budgets = [round(population * Fraction(f)) for f in config["budget_fractions"]]
    conditional_tail = float(alpha_cell / (2 * len(budgets)))
    planned_share = Fraction(config["targeted_share_after_first_look"])
    outcomes = {key: [] for key in ("mixture", "conditional_bonferroni")}
    cover = {key: 0 for key in outcomes}
    per_look = {key: np.zeros(len(budgets), dtype=int) for key in outcomes}
    paths_differ = 0
    for repetition in range(repetitions):
        draws = np.zeros_like(cells)
        cases = np.zeros_like(cells)
        regions = {key: (np.zeros_like(cells), cells.copy()) for key in outcomes}
        first_stop = dict.fromkeys(outcomes)
        all_covered = dict.fromkeys(outcomes, True)
        adaptive = False
        for i, total in enumerate(budgets):
            increment = total - int(draws.sum())
            batch = next_batch(cells, draws, cases, scores, increment, planned_share, config["planning_tail"])
            if not adaptive:
                standard = proportional_apportion(cells - draws, cells - draws, increment)
                adaptive = not np.array_equal(batch, standard)
            next_draws = draws + batch
            next_cases = np.asarray([prefix[repetition, n] for prefix, n in zip(prefixes, next_draws.flat, strict=True)]
                                    ).reshape(cells.shape)
            batch_lo, batch_hi = hypergeometric_limits(cells - draws, batch, next_cases - cases, conditional_tail)
            current = {"mixture": mixture_region(cells, next_draws, next_cases, alpha_cell),
                       "conditional_bonferroni": (batch_lo + cases, batch_hi + cases)}
            for key, (lo, hi) in current.items():
                prev_lo, prev_hi = regions[key]
                lo, hi = np.maximum(lo, prev_lo), np.minimum(hi, prev_hi)
                if total == population:
                    lo = hi = next_cases
                regions[key] = (lo, hi)
                bound, _, _, can_stop = projection_certificate(cells, lo, hi, scores, stop_at=tolerance)
                all_covered[key] &= Fraction(bound) >= truth_gap
                if first_stop[key] is None and can_stop:
                    first_stop[key] = total
                per_look[key][i] += int(first_stop[key] is not None)
            draws, cases = next_draws, next_cases
        np.testing.assert_array_equal(draws, cells)
        np.testing.assert_array_equal(cases, truth)
        paths_differ += int(adaptive)
        for key in outcomes:
            outcomes[key].append(first_stop[key])
            cover[key] += int(all_covered[key])
    methods = {key: {
        "cumulative_stops": per_look[key].tolist(), "first_stop_labels": observed,
        "joint_headroom_coverage": cover[key],
        "false_stops": sum(value is not None and truth_gap > tolerance for value in observed),
    } for key, observed in outcomes.items()}
    print(f"{name}: {repetitions} completed sequential audits", flush=True)
    return {"name": name, "population": population, "headroom": str(truth_gap),
            "repetitions": repetitions, "total_label_looks": budgets,
            "paths_with_adaptive_quotas": paths_differ, "methods": methods}


def first_hit_probability(population, truth, rejection):
    """Count full binary label orders according to the first successful look."""
    active = [1]
    absorbed = 0
    for n in range(1, population + 1):
        active = [a + b for a, b in zip([0, *active], [*active, 0], strict=True)]
        lo, hi = max(0, truth - (population - n)), min(truth, n)
        for x, count in enumerate(active):
            if x < lo or x > hi:
                active[x] = 0
            elif rejection[n, x]:
                absorbed += count * comb(population - n, truth - x)
                active[x] = 0
    total = comb(population, truth)
    assert sum(active) + absorbed == total
    return Fraction(absorbed, total)


def exact_example(config, alpha, tolerance):
    example = config["exact_example"]
    first, second = example["state_sizes"]
    known = example["known_high_score_state_cases"]
    cells = np.array([[first], [second]])
    scores = example["frozen_scores"]
    gaps = [exact_headroom(cells, np.array([[k], [known]]), scores) for k in range(first + 1)]
    boundary = max(k for k, gap in enumerate(gaps) if gap <= tolerance) + 1
    assert all(gap <= tolerance for gap in gaps[:boundary])
    assert all(gap > tolerance for gap in gaps[boundary:])
    looks = example["additional_label_looks"]
    rules = {key: np.zeros((first + 1, first + 1), dtype=bool)
             for key in ("nominal_repeated", "fixed_looks_bonferroni", "mixture")}
    for n in looks:
        null_weights = hypergeometric_counts(first, boundary, n)
        denominator = comb(first, n)
        lower_tail = 0
        for x in range(n + 1):
            lower_tail += null_weights.get(x, 0)
            p = Fraction(lower_tail, denominator)
            rules["nominal_repeated"][n, x] = p <= alpha
            rules["fixed_looks_bonferroni"][n, x] = p <= alpha / len(looks)
            rules["mixture"][n, x] = mixture_cell_limits(first, n, x, alpha)[1] < boundary
    alternative = example["illustrative_below_threshold_low_state_cases"]
    results = {}
    for key, rule in rules.items():
        least_favorable = max((first_hit_probability(first, k, rule), k) for k in range(boundary, first + 1))
        power = first_hit_probability(first, alternative, rule)
        results[key] = {"maximum_false_stop": str(least_favorable[0]), "achieved_at_low_state_cases": least_favorable[1],
                        "alternative_final_stop_power": str(power)}
        if key != "nominal_repeated":
            assert least_favorable[0] <= alpha
    return {"frozen_design": example, "null_boundary_low_state_cases": boundary, "boundary_gain": str(gaps[boundary]),
            "total_label_looks": [second + n for n in looks], "results": results}


def main(threshold, source, output):
    config = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    fixture = json.loads(threshold.read_text(encoding="utf-8"))
    verification = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    alpha, tolerance = Fraction(config["alpha"]), Fraction(config["tolerance"])
    reports = [exact_example(config, alpha, tolerance)]
    for name, panel in fixture["truth"].items():
        reports.append(run_paths(name, np.array(panel["ordinary_cells"]), np.array(panel["latent_cell_counts"]),
                                 np.array(panel["frozen_scores"]), config, config["seed"], alpha, tolerance))
    for j, (name, cells, truth, scores, _, _) in enumerate(clinical_panels(verification, source), start=1):
        reports.append(run_paths(name, cells, truth, scores, config, config["seed"] + j, alpha, tolerance))
    output.parent.mkdir(parents=True, exist_ok=True)
    count = validate_mixture_inversion(alpha)
    output.write_text(json.dumps({"protocol": config, "integer_inversions_checked": count,
                                 "exact_example": reports[0], "panels": reports[1:]},
                                 indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("threshold", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sources" / "nhanes_2017_2018")
    args = parser.parse_args()
    main(args.threshold, args.source, args.output)
