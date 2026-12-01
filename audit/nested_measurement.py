"""Bound the AUC gain from appending a paired measurement in a fixed registry."""

import argparse
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from registry import hypergeometric_limits
from verification_study import ROOT, clinical_measurements, proportional_apportion, tabulate, verification_orders


PROTOCOL = Path(__file__).with_name("nested_measurement_protocol.json")
TARGETS = ("same_input_headroom", "measurement_headroom", "frozen_challenger_gain")


def determinants(total, lower, upper):
    first, second = np.triu_indices(len(total), 1)
    minimum = lower[first] * total[second] - upper[second] * total[first]
    maximum = upper[first] * total[second] - lower[second] * total[first]
    return minimum, maximum


def direction(scores):
    first, second = np.triu_indices(len(scores), 1)
    return np.greater(scores[first], scores[second]).astype(int) - np.less(scores[first], scores[second])


class NestedRanking:
    """Use one refined count region for three paired AUC targets."""

    def __init__(self, sizes, group, frozen, challenger):
        self.sizes = np.asarray(sizes, dtype=np.int64)
        self.size = sum(map(int, self.sizes))
        if self.size**2 > np.iinfo(np.int64).max // 4:
            raise OverflowError("The registry exceeds the supported integer determinant range.")
        self.aggregate = (np.arange(len(frozen))[:, None] == group).astype(np.int64)
        self.group_sizes = self.aggregate @ self.sizes
        self.coarse_sign = direction(frozen)
        self.challenger_twice_weight = direction(challenger) - direction(frozen[group])
        first, second = np.triu_indices(len(self.sizes), 1)
        self.within = group[first] == group[second]
        i, j = np.triu_indices(len(frozen), 1)
        self.across = [(group[first] == a) & (group[second] == b) for a, b in zip(i, j, strict=True)]
        if np.any(np.diff(group) < 0):
            raise ValueError("Refined states must be ordered by their coarse groups.")

    def bounds(self, lower, upper):
        minimum_cases = max(1, int(lower.sum()))
        maximum_cases = min(self.size - 1, int(upper.sum()))
        if minimum_cases > maximum_cases:
            return ((Fraction(0), Fraction(1)), (Fraction(0), Fraction(1, 2)), (Fraction(-1), Fraction(1)))
        center = min(maximum_cases, max(minimum_cases, self.size // 2))
        denom_min = 2 * min(minimum_cases * (self.size - minimum_cases),
                            maximum_cases * (self.size - maximum_cases))
        denom_max = 2 * center * (self.size - center)
        lo, hi = determinants(self.sizes, lower, upper)
        coarse_lo, coarse_hi = determinants(self.group_sizes, self.aggregate @ lower, self.aggregate @ upper)

        absolute_lo = np.maximum.reduce((lo, -hi, np.zeros_like(lo)))
        absolute_hi = np.maximum(np.abs(lo), np.abs(hi))
        measurement_lo = int(absolute_lo[self.within].sum())
        measurement_hi = int(absolute_hi[self.within].sum())
        for index, pairs in enumerate(self.across):
            positive_lo = int(np.maximum(lo[pairs], 0).sum())
            negative_lo = int(np.maximum(-hi[pairs], 0).sum())
            measurement_lo += 2 * min(positive_lo, negative_lo)
            positive_hi = int(np.maximum(hi[pairs], 0).sum())
            negative_hi = int(np.maximum(-lo[pairs], 0).sum())
            coarse_abs_min = max(0, int(coarse_lo[index]), -int(coarse_hi[index]))
            measurement_hi += min(2 * min(positive_hi, negative_hi), int(absolute_hi[pairs].sum()) - coarse_abs_min)

        loss_at_lo = np.abs(coarse_lo) - self.coarse_sign * coarse_lo
        loss_at_hi = np.abs(coarse_hi) - self.coarse_sign * coarse_hi
        gap_lo = int(np.where((coarse_lo <= 0) & (coarse_hi >= 0), 0, np.minimum(loss_at_lo, loss_at_hi)).sum())
        gap_hi = int(np.maximum(loss_at_lo, loss_at_hi).sum())
        a, b = self.challenger_twice_weight * lo, self.challenger_twice_weight * hi
        challenge_lo, challenge_hi = int(np.minimum(a, b).sum()), int(np.maximum(a, b).sum())
        return (
            (Fraction(gap_lo, denom_max), min(Fraction(1), Fraction(gap_hi, denom_min))),
            (Fraction(measurement_lo, denom_max), min(Fraction(1, 2), Fraction(measurement_hi, denom_min))),
            (max(Fraction(-1), Fraction(challenge_lo, denom_min if challenge_lo < 0 else denom_max)),
             min(Fraction(1), Fraction(challenge_hi, denom_max if challenge_hi < 0 else denom_min))),
        )


def auc_by_sorted_groups(sizes, cases, scores):
    """Independent direct count of correctly ordered and tied case-control pairs."""
    tied = {}
    for n, k, s in zip(map(int, sizes), map(int, cases), scores, strict=True):
        positives, negatives = tied.get(s, (0, 0))
        tied[s] = positives + k, negatives + n - k
    below, twice_concordant = 0, 0
    for score in sorted(tied):
        positives, negatives = tied[score]
        twice_concordant += positives * (2 * below + negatives)
        below += negatives
    denominator = 2 * int(sum(cases)) * int(sum(sizes - cases))
    return Fraction(twice_concordant, denominator)


def check_small_tables():
    sizes = np.array([2, 3, 2, 3])
    group = np.array([0, 0, 1, 1])
    frozen = np.array([0, 1])
    challenger = np.array([1, 0, 3, 2])
    audit = NestedRanking(sizes, group, frozen, challenger)
    boxes = 0
    checked = 0
    truth = []
    for values in product(*(range(n + 1) for n in sizes)):
        cases = np.array(values)
        if cases.sum() in (0, sizes.sum()):
            continue
        coarse_sizes, coarse_cases = audit.group_sizes, audit.aggregate @ cases
        base = auc_by_sorted_groups(coarse_sizes, coarse_cases, frozen)
        oracle = auc_by_sorted_groups(coarse_sizes, coarse_cases, np.divide(coarse_cases, coarse_sizes))
        refined = auc_by_sorted_groups(sizes, cases, np.divide(cases, sizes))
        challenge = auc_by_sorted_groups(sizes, cases, challenger)
        values = (oracle - base, refined - oracle, challenge - base)
        assert audit.bounds(cases, cases) == tuple((x, x) for x in values)
        truth.append((cases, values))
    ranges = [[(lo, hi) for lo in range(n + 1) for hi in range(lo, n + 1)] for n in sizes]
    for box in product(*ranges):
        lower, upper = np.array(box).T
        bounds = audit.bounds(lower, upper)
        boxes += 1
        for cases, values in truth:
            if np.all(lower <= cases) and np.all(cases <= upper):
                assert all(lo <= x <= hi for x, (lo, hi) in zip(values, bounds, strict=True))
                checked += 1
    return {"boxes": boxes, "nondegenerate_exact_tables": len(truth), "compatible_completions": checked}


def fit_score(cells, cases):
    return (cases.sum(axis=1) + 0.5) / (cells.sum(axis=1) + 1)


def measurement_tables(ordinary, added, data):
    training, frame, proxy, reference, age, readings = data
    coarse = 3 * age + readings[ordinary]
    fine = 3 * coarse + readings[added]
    group = np.repeat(np.arange(6), 3)
    frozen = fit_score(*tabulate(coarse[training], proxy[training], reference[training], 6))
    challenger = fit_score(*tabulate(fine[training], proxy[training], reference[training], 18))
    cells, cases = tabulate(fine[frame], proxy[frame], reference[frame], 18)
    return cells, cases, group, frozen, challenger


def evaluate_panel(ordinary, added, data, design, comparison_index):
    cells, cases, group, frozen, challenger = measurement_tables(ordinary, added, data)
    sizes = cells.sum(axis=1)
    audit = NestedRanking(sizes, group, frozen, challenger)
    truth = tuple(lo for lo, _ in audit.bounds(cases.sum(axis=1), cases.sum(axis=1)))
    rng = np.random.default_rng(design["seed"] + comparison_index)
    paths = design["paths"]
    orders = verification_orders(cells, cases, paths, rng)
    budgets = [round(int(cells.sum()) * Fraction(q)) for q in design["budget_shares"]]
    tail = float(Fraction(design["alpha"]) / (2 * len(budgets) * np.count_nonzero(cells)))
    threshold = Fraction(design["threshold"])
    summary = []
    quotas = np.zeros_like(cells)
    covered_all = {kind: np.ones(paths, dtype=bool) for kind in ("confidence", "completion")}
    for share, budget in zip(design["budget_shares"], budgets, strict=True):
        quotas += proportional_apportion(cells - quotas, cells, budget - int(quotas.sum()))
        observed = np.column_stack([order[:, n] for order, n in zip(orders, quotas.flat, strict=True)]).reshape(-1, *cells.shape)
        lo, hi = hypergeometric_limits(cells, quotas, observed, tail)
        distributions = {"confidence": (lo, hi), "completion": (observed, observed + cells - quotas)}
        look = {"reveal_fraction": share, "reference_labels": budget, "quotas": quotas.tolist()}
        for kind, (lo, hi) in distributions.items():
            values = [audit.bounds(a, b) for a, b in zip(lo.sum(axis=2), hi.sum(axis=2), strict=True)]
            joint = np.ones(paths, dtype=bool)
            look[kind] = {}
            for name, expected, pairs in zip(TARGETS, truth, zip(*values, strict=True), strict=True):
                covered = np.asarray([a <= expected <= b for a, b in pairs], dtype=bool)
                joint &= covered
                below = sum(b <= threshold for _, b in pairs)
                above = sum(a > threshold for a, _ in pairs)
                lower, upper = np.asarray(pairs, dtype=float).T
                look[kind][name] = {"covered": int(covered.sum()), "upper_at_most_threshold": below,
                                    "lower_above_threshold": above, "median_lower": float(np.median(lower)),
                                    "median_upper": float(np.median(upper)), "path_1": [lower[0], upper[0]]}
            if kind == "completion" or budget == audit.size:
                assert joint.all()
            covered_all[kind] &= joint
        summary.append(look)
    return {"baseline": ordinary, "additional_measurement": added, "audit_people": audit.size,
            "training_people": len(data[0]), "nonempty_fine_states": int(np.count_nonzero(sizes)),
            "truth": dict(zip(TARGETS, map(str, truth), strict=True)),
            "all_targets_at_all_looks_covered": {kind: int(found.sum()) for kind, found in covered_all.items()},
            "looks": summary}


def main(args):
    design = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    config = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    data = clinical_measurements(config, args.source)
    validation = check_small_tables()
    panels = []
    for index, (ordinary, added) in enumerate(design["comparisons"]):
        result = evaluate_panel(ordinary, added, data, design, index)
        panels.append(result)
        print(f"{ordinary} + {added}: {result['truth']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"protocol": design, "validation": validation, "panels": panels}, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sources" / "nhanes_2017_2018")
    main(parser.parse_args())
