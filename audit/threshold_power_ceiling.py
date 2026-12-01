"""Exact two-table stopping-power ceiling for the frozen near-threshold study."""

import argparse
import json
from fractions import Fraction
from itertools import product
from math import comb, prod
from pathlib import Path

import numpy as np


def hypergeometric_counts(population, case_count, draws):
    observed = range(max(0, draws - (population - case_count)), min(draws, case_count) + 1)
    return {x: comb(case_count, x) * comb(population - case_count, draws - x) for x in observed}


def power_ceiling(populations, below, above, draws, alpha):
    """Fill the exact null-mass budget in decreasing alternative/null likelihood ratio."""
    under = [hypergeometric_counts(n, c, a) for n, c, a in zip(populations, below, draws, strict=True)]
    over = [hypergeometric_counts(n, c, a) for n, c, a in zip(populations, above, draws, strict=True)]
    sample_count = prod(comb(n, a) for n, a in zip(populations, draws, strict=True))
    support = [set(x) | set(y) for x, y in zip(under, over, strict=True)]
    feasible = []
    certainty = under_sum = over_sum = 0
    for counts in product(*support):
        benefit = prod(cell.get(x, 0) for cell, x in zip(under, counts, strict=True))
        cost = prod(cell.get(x, 0) for cell, x in zip(over, counts, strict=True))
        under_sum += benefit
        over_sum += cost
        if not cost:
            certainty += benefit
        elif benefit:
            feasible.append((Fraction(benefit, cost), cost))
    if under_sum != sample_count or over_sum != sample_count:
        raise AssertionError("The exact probability weights do not sum to one.")
    available = alpha * sample_count
    achieved = Fraction(certainty)
    for likelihood_ratio, cost in sorted(feasible, reverse=True):
        used = min(available, cost)
        achieved += likelihood_ratio * used
        available -= used
        if not available:
            break
    return achieved / sample_count, float((alpha * sample_count - available) / sample_count)


def main(reference, output):
    experiment = json.loads(reference.read_text(encoding="utf-8"))
    near = experiment["truth"]["below_threshold"]
    far = experiment["truth"]["above_threshold"]
    totals = np.array(near["ordinary_cells"])
    below, above = (np.array(world["latent_cell_counts"]) for world in (near, far))
    changed = below != above
    if changed.sum() != 2 or near["ordinary_cells"] != far["ordinary_cells"]:
        raise ValueError("The registered experiment must differ in exactly two cells.")
    alpha = Fraction(str(experiment["protocol"]["confidence_error"]))
    output_rows = []
    for result in experiment["results"]:
        if result["panel"] != "below_threshold" or result["projection"] != "hybrid":
            continue
        allocation = np.array(result["allocation_cells"])
        draws = tuple(map(int, allocation[changed]))
        upper, spent = power_ceiling(tuple(map(int, totals[changed])), tuple(map(int, below[changed])),
                                     tuple(map(int, above[changed])), draws, alpha)
        output_rows.append({"allocation": result["allocation"], "fraction": result["budget_fraction"],
                            "changed_cell_labels": draws, "exact_two_world_power_ceiling": float(upper),
                            "used_false_stop_budget": spent, "observed_stops": result["stop"],
                            "verification_trials": result["repeats"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {"false_stop_limit": float(alpha), "two_world_gains": [near["headroom"], far["headroom"]],
            "changed_cells": np.argwhere(changed).tolist(), "results": output_rows}
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.reference, args.output)
