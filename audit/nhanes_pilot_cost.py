"""Compare separate pilot and audit purchases at a common NHANES label budget."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from exact_stop_audit import exact_headroom
from pilot_variability import evaluate_quota
from verification_study import (
    ROOT, allocation, clinical_panels, proxy_target_mask, verification_orders, weights_for_allocation,
)


PROTOCOL = Path(__file__).with_name("nhanes_pilot_cost_protocol.json")


def split_counts(population, n, rng):
    """Draw a person-level random split represented by outcome-verified cell counts."""
    return rng.multivariate_hypergeometric(population.ravel(), n).reshape(population.shape)


def compare_panel(index, name, cells, truth, development, dev_positive, design, protocol):
    dev_table = np.stack((development - dev_positive, dev_positive), axis=-1)
    training_size = protocol["model_training_labels"]
    training_rng = np.random.default_rng(protocol["training_seed"] + 100 * index)
    training = split_counts(dev_table, training_size, training_rng)
    reservoir = dev_table - training
    assert training.sum() == training_size and min(reservoir.flat) >= 0
    scores = (training[..., 1].sum(axis=1) + 0.5) / (training.sum(axis=(1, 2)) + 1)
    gap = exact_headroom(cells, truth, scores.tolist())
    alpha = design["alpha"]
    tolerance = Fraction(str(design["minimum_useful_gain"]))
    base = design["base_fraction_proportional"]
    repeats = protocol["verification_paths_per_pilot"]
    pilot_rng = np.random.default_rng(protocol["pilot_seed"] + 100 * index)
    budget_sizes = [(share, round(int(cells.sum()) * Fraction(share))) for share in protocol["total_fractions"]]
    pilot_sizes = protocol["pilot_labels"]
    proxy = proxy_target_mask(cells, scores)
    policies = [("proportional", 0), ("equal", 0), ("proxy_targeted_equal", 0), ("training_targeted_equal", 0),
                *(("targeted_equal", n) for n in pilot_sizes),
                *(("training_targeted_equal", n) for n in pilot_sizes)]
    outcomes = {(share, method, pilot): [] for share, _ in budget_sizes for method, pilot in policies}
    training_targets = weights_for_allocation(
        cells, training.sum(axis=2), training[..., 1], scores, design
    )["targeted_equal"]
    for block in range(protocol["pilot_draws"]):
        path_rng = np.random.default_rng(protocol["verification_seed"] + 100 * index + block)
        paths = verification_orders(cells, truth, repeats, path_rng)
        purchased = np.zeros_like(reservoir)
        weights = {("proportional", 0): cells, ("equal", 0): np.ones_like(cells), ("proxy_targeted_equal", 0): proxy,
                   ("training_targeted_equal", 0): training_targets}
        for n in pilot_sizes:
            purchased += split_counts(reservoir - purchased, n - int(purchased.sum()), pilot_rng)
            for method, labels in (("targeted_equal", purchased), ("training_targeted_equal", training + purchased)):
                weights[method, n] = weights_for_allocation(
                    cells, labels.sum(axis=2), labels[..., 1], scores, design
                )["targeted_equal"]
        seen_quota = {}
        for share, total_labels in budget_sizes:
            for method, pilot_cost in policies:
                audit_budget = total_labels - pilot_cost
                allocation_method = "targeted_equal" if method == "training_targeted_equal" else method
                draws = allocation(cells, weights[method, pilot_cost], audit_budget, allocation_method, base)
                assert draws.sum() + pilot_cost == total_labels
                key = tuple(draws.ravel())
                if key not in seen_quota:
                    seen_quota[key] = evaluate_quota(cells, draws, paths, scores, alpha, gap, tolerance)
                stops, covered = seen_quota[key]
                outcomes[(share, method, pilot_cost)].append(
                    {"stops": int(stops.sum()), "covered": int(covered), "quotas": draws.tolist()})
    rows = []
    for share, budget in budget_sizes:
        for method, pilot in policies:
            blocks = outcomes[(share, method, pilot)]
            n_stops = sum(b["stops"] for b in blocks)
            rows.append({
                "total_fraction": share, "total_labels": budget, "pilot_labels": pilot,
                "audit_labels": budget - pilot, "method": method,
                "total_including_common_model_training": budget + training_size,
                "stops": n_stops, "false_stops": n_stops if gap > tolerance else 0,
                "covered": sum(b["covered"] for b in blocks),
                "trials": repeats * len(blocks), "pilot_blocks": blocks,
            })
    comparisons = [
        ("training_minus_proportional", ("training_targeted_equal", 0), ("proportional", 0)),
        ("equal_minus_training", ("equal", 0), ("training_targeted_equal", 0)),
        *((f"training_plus_{n}_minus_training", ("training_targeted_equal", n), ("training_targeted_equal", 0))
          for n in pilot_sizes),
    ]
    paired_differences = []
    for share, budget in budget_sizes:
        contrasts = {}
        for label, left, right in comparisons:
            left_blocks = outcomes[(share, *left)]
            right_blocks = outcomes[(share, *right)]
            contrasts[label] = [a["stops"] - b["stops"] for a, b in zip(left_blocks, right_blocks, strict=True)]
        paired_differences.append({"total_fraction": share, "total_labels": budget, "contrasts": contrasts})
    print(f"{name}: headroom {float(gap):.8f}, {len(rows)} paired cost cells", flush=True)
    return {"population": int(cells.sum()), "common_training_labels": training_size,
            "candidate_pilot_reservoir": int(reservoir.sum()), "frozen_scores": scores.tolist(),
            "exact_headroom": str(gap), "training_cells": training.tolist(),
            "pilot_reservoir_cells": reservoir.tolist(), "results": rows, "paired_block_differences": paired_differences}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sources" / "nhanes_2017_2018")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    design = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    design["clinical_panels"] = protocol["panels"]
    panels = {name: compare_panel(i, name, cells, truth, dev, dev_pos, design, protocol)
              for i, (name, cells, truth, _, dev, dev_pos) in enumerate(clinical_panels(design, args.source))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"protocol": protocol, "panels": panels}, indent=2) + "\n", encoding="utf-8")
