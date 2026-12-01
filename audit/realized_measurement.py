"""Audit realized AUC from a frozen measurement score against every coarse rank."""

import argparse
import json
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np

from nested_measurement import auc_by_sorted_groups
from registry import compatible_orders, hypergeometric_limits, registry_contrast_bounds
from verification_study import ROOT, clinical_measurements, proportional_apportion, tabulate, verification_orders


PROTOCOL = Path(__file__).with_name("realized_measurement_protocol.json")


def train_score(fine, labels, group, weight):
    totals = np.bincount(fine, minlength=len(group))
    cases = np.bincount(fine[labels == 1], minlength=len(group))
    parents = np.arange(group.max() + 1)[:, None] == group
    coarse_risk = (parents @ cases + 0.5) / (parents @ totals + 1)
    return (cases + 0.5 + weight * coarse_risk[group]) / (totals + 1 + weight)


def choose_weight(fine, labels, group, protocol):
    rng = np.random.default_rng(protocol["training_seed"])
    folds = np.empty(len(labels), dtype=int)
    for status in (0, 1):
        participants = rng.permutation(np.flatnonzero(labels == status))
        folds[participants] = np.arange(len(participants)) % protocol["folds"]
    grid = protocol["shrinkage_grid"]
    concordance = dict.fromkeys(grid, Fraction(0))
    pairs = 0
    for fold in range(protocol["folds"]):
        held = folds == fold
        total = np.bincount(fine[held], minlength=len(group))
        cases = np.bincount(fine[held & (labels == 1)], minlength=len(group))
        fold_pairs = int(cases.sum()) * int((total - cases).sum())
        for weight in grid:
            score = train_score(fine[~held], labels[~held], group, weight)
            concordance[weight] += fold_pairs * auc_by_sorted_groups(total, cases, score)
        pairs += fold_pairs
    winner = max(grid, key=lambda w: (concordance[w], w))
    return winner, {str(w): float(auc_count / pairs) for w, auc_count in concordance.items()}


def exact_gaps(cells, cases, group, scores):
    sizes, positives = cells.sum(axis=1), cases.sum(axis=1)
    aggregate = np.arange(group.max() + 1)[:, None] == group
    coarse_n, coarse_y = aggregate @ sizes, aggregate @ positives
    risks = [Fraction(int(y), int(n)) if n else Fraction(0) for y, n in zip(coarse_y, coarse_n, strict=True)]
    coarse_best = auc_by_sorted_groups(coarse_n, coarse_y, risks)
    return {name: auc_by_sorted_groups(sizes, positives, score) - coarse_best for name, score in scores.items()}


def lifted_coarse_orders(cells, lower, upper, group):
    aggregate = np.arange(group.max() + 1)[:, None] == group
    coarse_n = (aggregate @ cells).sum(axis=1)
    return compatible_orders(aggregate @ lower, aggregate @ upper, coarse_n)[:, group]


def realized_interval(cells, lower, upper, score, lifted):
    """Sharp lower and conservative upper bounds against the best coarse rank."""
    contrast_lower, contrast_upper = registry_contrast_bounds(cells, lower, upper, score, lifted)
    return -float(contrast_upper.max()), -float(contrast_lower.max())


def fixed_budget(cells, cases, group, scores, protocol, exact):
    quota = proportional_apportion(cells, np.ones_like(cells), round(int(cells.sum()) * Fraction(protocol["verification_share"])))
    rng = np.random.default_rng(protocol["verification_seed"])
    paths = protocol["verification_paths"]
    orders = verification_orders(cells, cases, paths, rng)
    verified = np.column_stack([order[:, q] for order, q in zip(orders, quota.flat, strict=True)]).reshape(paths, *cells.shape)
    cutoff = Fraction(protocol["threshold"])
    tail = float(Fraction(protocol["alpha"]) / (2 * np.count_nonzero(cells)))
    low, high = hypergeometric_limits(cells, quota, verified, tail)
    all_coarse_scores = np.asarray(list(permutations(range(group.max() + 1))))[:, group]
    rows = {name: [] for name in scores}
    checked = min(16, paths)
    for trial, (lo, hi) in enumerate(zip(low, high, strict=True)):
        lifted = lifted_coarse_orders(cells, lo, hi, group)
        for name, score in scores.items():
            bounds = realized_interval(cells, lo, hi, score, lifted)
            if trial < checked:
                reference = realized_interval(cells, lo, hi, score, all_coarse_scores)
                assert bounds[0] == reference[0]
                assert bounds[1] >= reference[1]
            rows[name].append(bounds)
    out = {}
    for name, bounds in rows.items():
        lower, upper = zip(*bounds, strict=True)
        cover = [Fraction(lo) <= exact[name] <= Fraction(hi) for lo, hi in bounds]
        passed = [Fraction(lo) > cutoff for lo in lower]
        out[name] = {"covered": sum(cover), "lower_exceeds_threshold": sum(passed),
                     "upper_at_most_threshold": sum(Fraction(hi) <= cutoff for hi in upper),
                     "lower_first_path": lower[0], "upper_first_path": upper[0],
                     "lower_median": float(np.median(lower)), "upper_median": float(np.median(upper))}
    return {"paths": paths, "verified_people": int(quota.sum()), "quotas": quota.tolist(), "scores": out,
            "full_coarse_order_checks_per_score": checked, "unscreened_coarse_orders": len(all_coarse_scores)}


def main(args):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    config = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    training, audit, proxy, outcome, age, readings = clinical_measurements(config, args.source)
    coarse = 3 * age + readings[protocol["baseline"]]
    refined = 3 * coarse + readings[protocol["added"]]
    group = np.repeat(np.arange(6), 3)
    weight, cv = choose_weight(refined[training], outcome[training], group, protocol)
    scores = {"no_pooling": train_score(refined[training], outcome[training], group, 0),
              "development_selected": train_score(refined[training], outcome[training], group, weight)}
    cells, cases = tabulate(refined[audit], proxy[audit], outcome[audit], len(group))
    exact = exact_gaps(cells, cases, group, scores)
    result = {"protocol": protocol, "training_people": len(training), "audit_people": len(audit),
              "selected_weight": weight, "development_fold_auc": cv,
              "frozen_scores": {name: value.tolist() for name, value in scores.items()},
              "retrospective_exact_gain": {name: str(value) for name, value in exact.items()},
              "retrospective_fixed_budget": fixed_budget(cells, cases, group, scores, protocol, exact),
              "external_status": "no eligible independent records supplied"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Selected weight {weight}. Exact gains against the coarse optimum: {exact}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sources" / "nhanes_2017_2018")
    main(parser.parse_args())
