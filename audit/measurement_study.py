"""Discrete input-channel audits and failures of the observation assumptions."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from clean_bounds import ROUNDING_ALLOWANCE, auc_gap, binomial_limits, box_comparators
from registry import hypergeometric_limits, projection_certificate


ALPHA, DELTA = 0.05, 0.01


def and_headroom(h):
    return 2 * np.maximum(0, 0.1 - 2 * h) / 3


def and_channel():
    """Neither the ordinary row totals nor the marginal flip rates identify h."""
    state = np.arange(4)
    scores = np.array([1, 0, 0, 2])
    for h in np.linspace(0, 0.1, 101):
        error = np.array([0.8 + h, 0.1 - h, 0.1 - h, h])
        channel = error[state[:, None] ^ state[None, :]]
        positive, negative = channel[:, 3], channel[:, :3].mean(axis=1)
        np.testing.assert_allclose(0.25 * positive + 0.75 * negative, 0.25, atol=1e-14)
        np.testing.assert_allclose(auc_gap(positive, negative, scores)[-1], and_headroom(h), atol=1e-14)
    rows = []
    for total in (100, 500, 2000):
        double_flips = np.arange(total + 1)
        lower = binomial_limits(double_flips, total, ALPHA)[0]
        limits = np.where(lower <= 0.1, and_headroom(lower) + ROUNDING_ALLOWANCE, 1.0)
        for label, validation_h, target_h in (
            ("separated_null", 0.06, 0.06),
            ("below_threshold", 0.044, 0.044),
            ("above_threshold", 0.04235, 0.04235),
            ("shifted_validation_channel", 0.06, 0.04235),
        ):
            chance = binom.pmf(double_flips, total, validation_h)
            truth = float(and_headroom(target_h))
            rows.append({
                "scenario": label, "reference_pairs": total, "validation_h": validation_h, "target_h": target_h,
                "true_gap": truth, "sharp_marginal_only_upper": float(and_headroom(0.0)),
                "coverage": float(chance[limits >= truth - 1e-12].sum()),
                "stop_probability": float(chance[limits <= DELTA].sum()),
                "false_stop_probability": float(chance[limits <= DELTA].sum()) if truth > DELTA else 0.0,
                "mean_upper": float(chance @ limits),
            })
    return rows


def channel_drift():
    source = 0.06
    target = 0.04235
    return [{
        "declared_radius": radius,
        "source_h": source,
        "target_h": target,
        "target_in_set": abs(source - target) <= radius,
        "sharp_upper": float(and_headroom(max(0.0, source - radius))),
        "target_gap": float(and_headroom(target)),
    } for radius in (0, 0.01, 0.02, 0.06)]


def erased_bit_interval(lower, upper):
    """Intersect the ordinary four-state box with the known erased-bit channel."""
    p_min = max(0.0, 2 * lower[[1, 3]].max(), 1 - 2 * upper[[0, 2]].min())
    p_max = min(1.0, 2 * upper[[1, 3]].min(), 1 - 2 * lower[[0, 2]].max())
    return p_min, p_max


def erased_bit_study():
    rng = np.random.default_rng(2611260317)
    scores = np.array([0, 1, 0, 1])
    rows = []
    repeats = 512
    for scenario, p, q in (("optimal", 0.56, 0.44), ("reversed", 0.493, 0.507)):
        true_gap = max(0.0, q - p)
        for size in (128, 512, 2048):
            probabilities = [np.tile([1 - prob, prob], 2) / 2 for prob in (p, q)]
            counts = [rng.multinomial(size, probs, size=repeats) for probs in probabilities]
            observed = np.array([
                box_comparators(pos, neg, scores[None, :], ALPHA)["direct"][0]
                for pos, neg in zip(*counts, strict=True)
            ])
            bands = [binomial_limits(class_counts, size, ALPHA / 16) for class_counts in counts]
            with_channel, empty = [], 0
            for j in range(repeats):
                p_bounds, q_bounds = [erased_bit_interval(lo[j], hi[j]) for lo, hi in bands]
                if p_bounds[0] > p_bounds[1] or q_bounds[0] > q_bounds[1]:
                    empty += 1
                    with_channel.append(1.0)
                else:
                    with_channel.append(max(0.0, q_bounds[1] - p_bounds[0]) + ROUNDING_ALLOWANCE)
            for method, values in (("ordinary_box", observed), ("known_rank_two_channel", with_channel)):
                values = np.asarray(values)
                covered = values >= true_gap - 1e-12
                stopped = values <= DELTA
                rows.append({
                    "scenario": scenario, "cases_and_controls_each": size, "method": method,
                    "true_gap": true_gap, "trials": repeats, "covered": int(covered.sum()),
                    "stopped": int(stopped.sum()), "false_stops": int(stopped.sum()) if true_gap > DELTA else 0,
                    "median_upper": float(np.median(values)),
                    "incompatible_regions": empty if method == "known_rank_two_channel" else 0,
                })
    return rows


def assumption_counterexamples():
    # The audit drops a feature that is available when the model is used.
    binned = auc_gap(np.array([0.35, 0.65]), np.array([0.65, 0.35]), [0, 1])
    full = auc_gap(np.array([0, 0.35, 0, 0.65]), np.array([0.65, 0, 0.35, 0]), [0, 0, 1, 1])

    # Preferential verification reveals negatives in state 0 and positives in state 1.
    population = np.array([[100], [100]])
    actual = np.array([[70], [30]])
    draws, verified = np.array([[20], [20]]), np.array([[0], [20]])
    score = np.array([0, 1])
    lower, upper = hypergeometric_limits(population, draws, verified, ALPHA / 4)
    srs_bound = projection_certificate(population, lower, upper, score)[0]
    logical_bound = projection_certificate(population, verified, verified + population - draws, score)[0]
    true_gap = (actual[0, 0] - actual[1, 0]) / 100
    assert binned[2] == 0 and full[2] > DELTA
    assert srs_bound <= DELTA < true_gap <= logical_bound
    return {
        "within_bin_signal": {"binned_gap": binned[-1], "full_deployment_gap": full[-1]},
        "preferential_verification": {
            "true_gap": float(true_gap), "incorrect_random_sampling_upper": srs_bound,
            "valid_deterministic_completion_upper": logical_bound,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {"alpha": ALPHA, "tolerance": DELTA, "and_channel": and_channel(), "channel_drift": channel_drift(),
              "erased_bit_study": erased_bit_study(), "assumption_counterexamples": assumption_counterexamples()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
