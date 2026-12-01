"""Compare matched audit allocations for simultaneous model and measurement decisions."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from nested_measurement import NestedRanking, auc_by_sorted_groups, measurement_tables
from registry import (
    compatible_count_coefficients, doubled_ranking_coefficients, hypergeometric_limits,
    projection_certificate, rank_prerequisites,
)
from verification_study import ROOT, clinical_measurements, proportional_apportion, verification_orders


PROTOCOL = Path(__file__).with_name("nested_allocation_protocol.json")


def coarse_completion(projections, frozen, lower, upper):
    """Recover an integer maximizer of the original-input AUC gap."""
    coarse_lower, coarse_upper = projections.aggregate @ lower, projections.aggregate @ upper
    sizes = projections.group_sizes
    frozen_coeff = doubled_ranking_coefficients(frozen[None, :], sizes)[0]
    oracle_coeff = compatible_count_coefficients(rank_prerequisites(coarse_lower, coarse_upper, sizes),
                                                 tuple(map(int, sizes)))
    floor = coarse_lower.sum(axis=1)
    capacity = coarse_upper.sum(axis=1) - floor
    first_case = int(floor.sum())
    best_ratio, best = Fraction(-1), None
    for coeff in oracle_coeff - frozen_coeff:
        order = np.argsort(-coeff, kind="stable")
        room = capacity[order]
        before = np.r_[0, np.cumsum(room)]
        counts = np.unique(np.clip(before + first_case, 1, projections.size - 1))
        for total in map(int, counts):
            filled = np.clip(total - first_case - before[:-1], 0, room)
            candidate = floor.copy()
            candidate[order] += filled
            if int(candidate.sum()) != total:
                continue
            ratio = Fraction(int(coeff @ candidate), 2 * total * (projections.size - total))
            if ratio > best_ratio:
                best_ratio, best = ratio, candidate
    assert best is not None
    result = lower.copy()
    for state, members in enumerate(projections.aggregate):
        indices = np.flatnonzero(members)
        room = (upper[indices] - lower[indices]).ravel()
        pending = int(best[state] - lower[indices].sum())
        added = np.clip(pending - np.r_[0, np.cumsum(room)[:-1]], 0, room)
        result[indices] += added.reshape(-1, lower.shape[1])
    np.testing.assert_array_equal(projections.aggregate @ result.sum(axis=1), best)
    assert np.all(lower <= result) and np.all(result <= upper)
    risks = [Fraction(int(x), int(n)) if n else Fraction(0) for x, n in zip(best, sizes, strict=True)]
    match = auc_by_sorted_groups(sizes, best, risks) - auc_by_sorted_groups(sizes, best, frozen)
    assert match == best_ratio
    return result, match


def paired_witness(projections, frozen, cells, cases, stages, cutoff):
    prop_quotas, prop_seen, prop_lo, prop_hi = stages["proportional"]
    equal_quotas, equal_seen, equal_lo, equal_hi = stages["equal"]
    completion, gap = coarse_completion(projections, frozen, prop_lo, prop_hi)
    assert np.all(prop_lo <= cases) and np.all(cases <= prop_hi)
    assert np.all(equal_lo <= cases) and np.all(cases <= equal_hi)
    measurement, challenger = projections.bounds(completion.sum(axis=1), completion.sum(axis=1))[1:]
    physical_exclusions = (completion < equal_seen) | (completion > equal_seen + cells - equal_quotas)
    excluded = []
    for state, proxy in zip(*np.nonzero((completion < equal_lo) | (completion > equal_hi)), strict=True):
        i = (state, proxy)
        excluded.append({"fine_state": int(state), "proxy_stratum": int(proxy), "completion_cases": int(completion[i]),
                         "cell_size": int(cells[i]), "full_table_cases": int(cases[i]),
                         "excluded_by_revealed_labels": bool(physical_exclusions[i]),
                         "proportional": list(map(int, (prop_quotas[i], prop_seen[i], prop_lo[i], prop_hi[i]))),
                         "equal": list(map(int, (equal_quotas[i], equal_seen[i], equal_lo[i], equal_hi[i])))})
    assert gap > cutoff and excluded
    return {"path": 1, "completion_counts": completion.tolist(), "same_input_gap": str(gap),
            "added_input_gain": str(measurement[0]), "challenger_gain": str(challenger[0]),
            "excluded_cells": excluded, "cell_entry_order": ["quota", "observed_cases", "lower", "upper"]}


def evaluate_paths(cells, cases, group, frozen, challenger, config, seed):
    paths = config["paths_per_seed"]
    orders = verification_orders(cells, cases, paths, np.random.default_rng(seed))
    n = int(cells.sum())
    projections = NestedRanking(cells.sum(axis=1), group, frozen, challenger)
    exact = tuple(lo for lo, _ in projections.bounds(cases.sum(axis=1), cases.sum(axis=1)))
    cutoff = Fraction(config["threshold"])
    shares = config["budget_shares"]
    tail = float(Fraction(config["alpha"]) / (2 * len(shares) * len(config["allocations"]) * np.count_nonzero(cells)))
    coarse_cells = projections.aggregate @ cells
    discordant = group % 3 != np.arange(len(group)) % 3
    weights = {"proportional": cells, "equal": np.ones_like(cells)}
    after = {rule: np.zeros_like(cells) for rule in config["allocations"]}
    joint_coverage = {rule: np.ones(paths, dtype=bool) for rule in after}
    summary = []
    witness = None
    for share in shares:
        budget = round(n * Fraction(share))
        stage = {}
        paired = {}
        results = []
        for rule, quotas in after.items():
            quotas += proportional_apportion(cells - quotas, weights[rule], budget - int(quotas.sum()))
            revealed = np.column_stack([order[:, q] for order, q in zip(orders, quotas.flat, strict=True)])
            revealed = revealed.reshape(paths, *cells.shape)
            lower, upper = hypergeometric_limits(cells, quotas, revealed, tail)
            if share == config["witness_budget_share"] and seed == config["seeds"][0]:
                stage[rule] = (quotas.copy(), revealed[0], lower[0], upper[0])
            fine_total_lower, fine_total_upper = lower.sum(axis=2), upper.sum(axis=2)
            coarse_lower, coarse_upper = projections.aggregate @ lower, projections.aggregate @ upper
            confirmed_same, confirmed_measurement = [], []
            upper_same, lower_measurement = [], []
            for pos, (lo, hi) in enumerate(zip(fine_total_lower, fine_total_upper, strict=True)):
                current, _, _, stop = projection_certificate(coarse_cells, coarse_lower[pos], coarse_upper[pos],
                                                            frozen, stop_at=cutoff)
                lo_measurement, hi_measurement = projections.bounds(lo, hi)[1]
                joint_coverage[rule][pos] &= Fraction(current) >= exact[0] and lo_measurement <= exact[1] <= hi_measurement
                confirmed_same.append(stop)
                confirmed_measurement.append(lo_measurement > cutoff)
                upper_same.append(current)
                lower_measurement.append(float(lo_measurement))
            same, measurement = np.asarray(confirmed_same), np.asarray(confirmed_measurement)
            paired[rule] = same & measurement
            results.append({"allocation": rule, "both_decisions": int(paired[rule].sum()),
                            "same_input_stop": int(same.sum()), "added_input_gain_above_threshold": int(measurement.sum()),
                            "median_same_input_upper": float(np.median(upper_same)),
                            "median_added_input_lower": float(np.median(lower_measurement)),
                            "discordant_people_verified": int(quotas[discordant].sum()), "quotas": quotas.tolist()})
        equal, proportional = paired["equal"], paired["proportional"]
        if stage:
            assert equal[0] and not proportional[0]
            witness = {"reference_labels": budget, **paired_witness(projections, frozen, cells, cases, stage, cutoff)}
        summary.append({"budget_share": share, "budget": budget, "results": results,
                        "only_equal": int(np.count_nonzero(equal & ~proportional)),
                        "only_proportional": int(np.count_nonzero(proportional & ~equal))})
    return {"seed": seed, "paths": paths, "audit_people": n, "discordant_total": int(cells[discordant].sum()),
            "same_input_truth": str(exact[0]), "added_input_truth": str(exact[1]),
            "all_looks_jointly_covered": {rule: int(covered.sum()) for rule, covered in joint_coverage.items()},
            "coverage_across_both_allocations": int(np.logical_and.reduce(list(joint_coverage.values())).sum()),
            "budgets": summary, "paired_witness": witness}


def main(args):
    config = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    observation = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    data = clinical_measurements(observation, args.source)
    counts = measurement_tables(config["baseline"], config["added"], data)
    results = [evaluate_paths(*counts, config, seed) for seed in config["seeds"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"protocol": config, "results": results}, indent=2) + "\n", encoding="utf-8")
    for run in results:
        print(f"{run['seed']}: {[row['only_equal'] for row in run['budgets']]} equal-only paths", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sources" / "nhanes_2017_2018")
    main(parser.parse_args())
