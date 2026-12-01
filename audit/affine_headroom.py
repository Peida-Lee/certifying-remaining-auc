"""Upper bounds on the finite-frame AUC gap with a fixed case total."""

import argparse
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from v749_masked_reveal import PANELS, PROTOCOL, Headroom, headroom_pair_counts, truth_limits

import numpy as np


def affine_upper(auditor, lower, upper):
    """Maximize an affine majorant of the ranking gap over common totals."""
    dl, dh = auditor.determinant_bounds(lower, upper)
    loss_low = np.abs(dl) - auditor.direction * dl
    loss_high = np.abs(dh) - auditor.direction * dh
    # With |slope| <= 2 * scale, 8 * scale * N**2 bounds the integer intermediates.
    n = len(auditor.states)
    scale = min(1 << 16, np.iinfo(np.int64).max // (8 * n**2))
    if scale < 1:
        raise OverflowError("The finite frame is too large for the integer affine bound.")
    slope = np.divide(
        scale * (loss_high - loss_low), dh - dl, where=dh != dl, out=np.zeros_like(dl, dtype=float)
    )
    slope = np.rint(slope).astype(np.int64)
    intercept = np.maximum(scale * loss_low - slope * dl, scale * loss_high - slope * dh)
    coefficient = np.zeros_like(auditor.totals)
    np.add.at(coefficient, auditor.i, slope * auditor.s_j)
    np.add.at(coefficient, auditor.j, -slope * auditor.s_i)
    order = np.argsort(-coefficient, kind="stable")
    remaining = auditor.positives - int(lower.sum())
    capacity = (upper - lower)[order]
    added = np.clip(remaining - (np.cumsum(capacity) - capacity), 0, capacity)
    if added.sum() != remaining:
        raise ValueError("The case total is incompatible with the state bounds.")
    numerator = int(intercept.sum() + coefficient @ lower + coefficient[order] @ added)
    if numerator == 0:
        return 0.0
    return min(1.0, float(np.nextafter(numerator / (scale * int(auditor.denominator)), np.inf)))


def exhaustive_check():
    rng = np.random.default_rng(2611260135)
    completions = 0
    largest_discrepancy = 0.0
    strict_improvements = 0
    for _ in range(200):
        populations = rng.integers(1, 5, size=rng.integers(2, 7))
        states = np.repeat(np.arange(len(populations)), populations)
        scores = rng.integers(0, 4, size=len(populations))[states]
        n = len(states)
        cases = int(rng.integers(1, n))
        labels = np.zeros(n, dtype=np.int64)
        labels[rng.choice(n, cases, replace=False)] = 1
        pending = rng.choice(n, min(n, int(rng.integers(1, 12))), replace=False)
        seen = np.setdiff1d(np.arange(n), pending)
        auditor = Headroom(states, scores, cases)
        _, lower, upper = auditor.count_bounds(seen, labels[seen])
        original = auditor.bound(seen, labels[seen])[1]
        improved = min(original, affine_upper(auditor, lower, upper))
        values = []
        candidate = labels.copy()
        for positive_ids in combinations(pending, cases - int(labels[seen].sum())):
            candidate[pending] = 0
            candidate[list(positive_ids)] = 1
            oracle, frozen = headroom_pair_counts(auditor, candidate)
            values.append(oracle - frozen)
        sharp = Fraction(max(values), auditor.denominator)
        if Fraction(improved) < sharp:
            raise AssertionError(f"The affine upper bound missed a compatible completion: {improved} < {sharp}")
        completions += len(values)
        largest_discrepancy = max(largest_discrepancy, float(Fraction(improved) - sharp))
        strict_improvements += int(improved < original - 2e-12)
        _, lower, upper = auditor.count_bounds(np.arange(n), labels)
        oracle, frozen = headroom_pair_counts(auditor, labels)
        full = Fraction(oracle - frozen, auditor.denominator)
        upper_rounded = affine_upper(auditor, lower, upper)
        if not full <= Fraction(upper_rounded) <= Fraction(np.nextafter(float(full), np.inf)):
            raise AssertionError("The full-verification affine bound was not tight after rounding.")
    return {
        "tables": 200, "feasible_completions": completions,
        "strict_improvements": strict_improvements,
        "largest_upper_minus_sharp_gap": largest_discrepancy,
    }


def evaluate_paths(source, protocol):
    rows = []
    n_headroom = protocol["unrestricted_oracle_trajectories"]
    n_random = protocol["random_trajectories"]
    strategies = np.asarray(["random"] * n_headroom + protocol["structured_trajectories"])
    strategy_masks = {name: strategies == name for name in dict.fromkeys(strategies)}
    for panel in PANELS:
        directory = source / panel
        with np.load(directory / "frozen_frame.npz") as frame:
            cases = int(frame["positive_count"])
            auditors = [Headroom(states, scores, cases) for states, scores in
                        zip(frame["states"], frame["oracle_frozen_scores"], strict=True)]
        with np.load(directory / "certified_paths.npz") as original:
            bounds = original["oracle"]
        with np.load(directory / "held_reference.npz") as reference:
            labels = reference["labels"]
            exact = []
            for auditor in auditors:
                oracle, frozen = headroom_pair_counts(auditor, labels)
                exact.append(Fraction(oracle - frozen, auditor.denominator))
        _, true_upper = truth_limits(exact)
        upper_so_far = np.ones_like(bounds[0, :, :, 1])
        for look, share in enumerate(protocol["reveal_percentages"]):
            with np.load(directory / f"revealed_{share:03d}.npz") as observed:
                seen = np.concatenate((observed["seen"][:n_headroom], observed["seen"][n_random:]))
                labels = np.concatenate((observed["labels"][:n_headroom], observed["labels"][n_random:]))
            previous = bounds[look, :, :, 1]
            for i, (indices, outcomes) in enumerate(zip(seen, labels, strict=True)):
                for j, auditor in enumerate(auditors):
                    _, lower, upper = auditor.count_bounds(indices, outcomes)
                    upper_so_far[i, j] = min(upper_so_far[i, j], previous[i, j],
                                            affine_upper(auditor, lower, upper))
            if np.any(upper_so_far < true_upper):
                raise AssertionError(f"The affine upper bound missed the full-table gap in {panel} at {share}%.")
            for j, model in enumerate(protocol["oracle_methods"]):
                for strategy, mask in strategy_masks.items():
                    old, new = previous[mask, j], upper_so_far[mask, j]
                    rows.append({
                        "panel": panel, "method": model, "percent_verified": share, "strategy": strategy,
                        "paths": int(mask.sum()), "improved": int(np.count_nonzero(new < old - 2e-12)),
                        "previous_median": float(np.median(old)), "combined_median": float(np.median(new)),
                    })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=PROTOCOL.with_name("v749_masked_reveal"))
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    result = {"enumeration": exhaustive_check(), "frozen_path_results": evaluate_paths(args.data, protocol)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["enumeration"]), flush=True)
