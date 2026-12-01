"""Information-matched comparisons with prior AUC inference approaches."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from clean_bounds import RankingFamily, auc_gap, comparison_sign, rank_comparators


ALPHA, DELTA, REPEATS = 0.05, 0.01, 512


def metrics(method, size, label, truth, upper):
    upper = np.clip(upper, 0, 1)
    stops = upper <= DELTA
    return {
        "method": method, "n": size, "scenario": label, "truth": truth, "repeats": len(upper),
        "covered": int(np.count_nonzero(upper >= truth - 1e-12)),
        "stopped": int(stops.sum()), "false_stops": int(stops.sum()) if truth > DELTA else 0,
        "median_upper": float(np.median(upper)),
    }


def score_kernel(scores):
    return 0.5 * (1 + comparison_sign(scores[:, None], scores[None, :]))


def paired_crossfit(case, control, frozen):
    """Two-fold AUC contrast and paired Wald upper limit."""
    size = case[0].sum()
    point, variance = [], []
    for i in (0, 1):
        pilot = (case[1 - i] + 0.5) / (control[1 - i] + 0.5)
        kernel = score_kernel(pilot) - frozen
        p, q = case[i] / size, control[i] / size
        p_score, q_score = kernel @ q, p @ kernel
        mean = p @ p_score
        point.append(mean)
        variance.append((p @ (p_score - mean) ** 2 + q @ (q_score - mean) ** 2) / (size - 1))
    return float(np.mean(point) + norm.isf(ALPHA) * np.sqrt(sum(variance)) / 2)


def hard_label_comparison(rng):
    rows = []
    ranking = RankingFamily(4)
    scores = np.arange(4)
    frozen = score_kernel(scores)
    q = np.repeat(0.25, 4)
    for label, p in (
        ("regular_below", [0.15, 0.278, 0.242, 0.33]),
        ("regular_above", [0.15, 0.282, 0.238, 0.33]),
        ("tied_null", q),
    ):
        p = np.asarray(p)
        truth = auc_gap(p, q, scores)[-1]
        for size in (256, 1024, 4096):
            cases = rng.multinomial(size // 2, p, size=(REPEATS, 2))
            controls = rng.multinomial(size // 2, q, size=(REPEATS, 2))
            asymptotic = [paired_crossfit(a, b, frozen) for a, b in zip(cases, controls, strict=True)]
            finite = [rank_comparators(a.sum(axis=0), b.sum(axis=0), scores[None, :],
                                       ranking, ALPHA, 4096)["rank"][0]
                      for a, b in zip(cases, controls, strict=True)]
            rows.append(metrics("crossfit_paired_wald", size, label, truth, np.asarray(asymptotic)))
            rows.append(metrics("screened_directional", size, label, truth, np.asarray(finite)))
    return rows


def hoeffding_radius(kernel, size, error):
    return np.ptp(kernel) * np.sqrt(np.log(1 / error) / (2 * size))


def interval_comparison(rng, masses, p, q, eta):
    rows = []
    family = RankingFamily(len(eta))
    for radius in (0.012, 0.05):
        low, high = eta - radius, eta + radius
        feasible = ((family.sign > 0) | (low[family.left] <= high[family.right])) & (
            (family.sign < 0) | (low[family.right] <= high[family.left])
        )
        orders = np.flatnonzero(feasible.all(axis=1))
        interval_upper = (high[:, None] > low[None, :]).astype(float)
        interval_upper += 0.5 * (high[:, None] == low[None, :])
        np.fill_diagonal(interval_upper, 0.5)
        for label, scores in masses.items():
            true_gap = auc_gap(p, q, scores)[-1]
            frozen = score_kernel(scores)
            kernels = family.kernels(orders, scores)
            for size in (1024, 4096):
                case = rng.multinomial(size, p, size=REPEATS) / size
                control = rng.multinomial(size, q, size=REPEATS) / size
                delta = np.einsum("ri,kij,rj->rk", case, kernels, control)
                width = np.ptp(kernels, axis=(1, 2)) * np.sqrt(np.log(1 / ALPHA) / (2 * size))
                direct = (delta + width).max(axis=1)
                split = np.einsum("ri,ij,rj->r", case, interval_upper - frozen, control)
                split += hoeffding_radius(interval_upper, size, ALPHA / 2) + hoeffding_radius(frozen, size, ALPHA / 2)
                for method, upper in (("direct_with_risk_orders", direct), ("interval_auc_split_tie_aware", split)):
                    rows.append({"risk_halfwidth": radius, "candidate_orders": len(orders),
                                 **metrics(method, size, label, true_gap, upper)})
    return rows


def soft_moment(counts, kernel):
    size = counts.sum(axis=1)
    return (np.einsum("ri,ij,rj->r", counts, kernel, counts) - counts @ np.diag(kernel)) / (size * (size - 1))


def soft_label_comparison(rng, scores_by_label, p, q, mass, eta):
    rows = []
    prevalence = mass @ eta
    normalizer = 4 * prevalence * (1 - prevalence)
    raw_difference = eta[:, None] - eta[None, :]
    min_kernel = np.minimum(eta[:, None], eta[None, :]) * (1 - np.maximum(eta[:, None], eta[None, :]))
    bayes_direct = 1 - (mass @ min_kernel @ mass) / (2 * prevalence * (1 - prevalence))
    for label, scores in scores_by_label.items():
        oracle, _, truth = auc_gap(p, q, scores)
        np.testing.assert_allclose(bayes_direct, oracle, atol=1e-14)
        observed_kernel = comparison_sign(scores[:, None], scores[None, :]) * raw_difference / normalizer
        direct_kernel = np.abs(raw_difference) / normalizer - observed_kernel
        np.testing.assert_allclose(mass @ direct_kernel @ mass, truth, atol=1e-14)
        for size in (1024, 4096):
            counts = rng.multinomial(size, mass, size=REPEATS)
            direct = soft_moment(counts, direct_kernel) + hoeffding_radius(direct_kernel, size // 2, ALPHA)
            bayes = 1 - soft_moment(counts, min_kernel) / (2 * prevalence * (1 - prevalence))
            bayes_upper = np.minimum(1, np.clip(bayes, 0.5, 1) +
                                     np.sqrt(np.log(4 / ALPHA) / (prevalence * (1 - prevalence) * size)))
            frozen_lower = 0.5 + soft_moment(counts, observed_kernel)
            frozen_lower -= hoeffding_radius(observed_kernel, size // 2, ALPHA / 2)
            split = bayes_upper - np.maximum(0, frozen_lower)
            rows.append(metrics("paired_soft_moment", size, label, truth, direct))
            rows.append(metrics("ushio_theorem_2_6_split", size, label, truth, split))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(2611260341)
    eta = np.array([0.20, 0.29, 0.40, 0.47, 0.55, 0.64, 0.73, 0.82])
    mass = np.repeat(1 / len(eta), len(eta))
    p, q = mass * eta / (mass @ eta), mass * (1 - eta) / (mass @ (1 - eta))
    scores = {
        "optimal": np.arange(8),
        "one_reversal": np.array([0, 1, 2, 4, 3, 5, 6, 7]),
        "two_reversals": np.array([1, 0, 2, 3, 4, 5, 7, 6]),
    }
    result = {"hard_labels": hard_label_comparison(rng), "risk_intervals": interval_comparison(rng, scores, p, q, eta),
              "true_soft_labels": soft_label_comparison(rng, scores, p, q, mass, eta)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
