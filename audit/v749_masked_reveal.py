"""Calculate and validate two-sided masked-label intervals on frozen scores."""

import argparse
import csv
import json
import os
from fractions import Fraction
from itertools import combinations
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import rankdata

from clean_bounds import comparison_sign, score_array, signed_counts, stopping_cutoff
from registry import decision_threshold, half_log_inverse_upper


PANELS = ("registered", "disjoint")
PROTOCOL = Path(__file__).with_name("v749_mask_protocol.json")
TOLERANCE = 2e-12


def doubled_ranks(scores):
    return (2 * rankdata(scores, method="average", axis=0)).astype(np.int64)


def outward_interval(numerators, denominator):
    """Enclose a pair of integer-ratio endpoints in binary64."""
    numerators = np.asarray(numerators)
    values = np.fromiter((int(n) / denominator for n in numerators.flat), dtype=float,
                         count=numerators.size).reshape(numerators.shape)
    return np.where(numerators == 0, 0, np.stack((
        np.nextafter(values[0], -np.inf), np.nextafter(values[1], np.inf))))


def truth_limits(values):
    """Exact floor and ceiling in binary64 for independent rational truths."""
    lower, upper = [], []
    for exact in values:
        rounded = float(exact)
        represented = Fraction(rounded)
        lower.append(np.nextafter(rounded, -np.inf) if represented > exact else rounded)
        upper.append(np.nextafter(rounded, np.inf) if represented < exact else rounded)
    return np.asarray(lower), np.asarray(upper)


def exact_linear_bounds(weights, seen, verified, positives):
    """Sharp positive-weight sum bounds among completions with known class total."""
    positives = int(signed_counts(positives).item())
    unknown = np.ones(len(weights), dtype=bool)
    unknown[seen] = False
    if int(unknown.sum()) != len(weights) - len(verified) or np.any((verified != 0) & (verified != 1)):
        raise ValueError("Verification must give one binary label per distinct disclosed person.")
    observed_sum = weights[seen][verified == 1].sum(axis=0)
    remaining = positives - int(verified.sum())
    if not 0 <= remaining <= unknown.sum():
        raise ValueError("The released labels contradict the specified total.")
    if remaining == 0:
        return np.array([observed_sum, observed_sum])
    ordered = np.sort(weights[unknown], axis=0)
    return np.array([observed_sum + ordered[:remaining].sum(axis=0),
                     observed_sum + ordered[-remaining:].sum(axis=0)])


def sampled_linear_bounds(weights, seen, verified, positives, alpha):
    """Finite-population bounds on the positive sum, conditional on sample class counts."""
    if len(verified) == 0:
        return exact_linear_bounds(weights, seen, verified, positives)
    positives = int(signed_counts(positives).item())
    sample = weights[seen]
    observed_positive = int(verified.sum())
    observed_negative = len(verified) - observed_positive
    negatives = len(weights) - positives

    def radius_factor_squared(sample_n, population_n):
        if sample_n == 0:
            return np.inf
        return Fraction(population_n**2 * min(sample_n, population_n - sample_n), sample_n**2)

    scale_pos = radius_factor_squared(observed_positive, positives)
    scale_neg = radius_factor_squared(observed_negative, negatives)
    if scale_pos <= scale_neg:
        numerator = positives * sample[verified == 1].sum(axis=0)
        divisor, factor_squared = observed_positive, scale_pos
    else:
        numerator = observed_negative * weights.sum(axis=0) - negatives * sample[verified == 0].sum(axis=0)
        divisor, factor_squared = observed_negative, scale_neg
    center = outward_interval([numerator, numerator], divisor)
    variance = np.nextafter(float(factor_squared), np.inf)
    log_factor = half_log_inverse_upper(alpha / 2)
    radius = np.nextafter(np.sqrt(np.nextafter(variance * log_factor, np.inf)), np.inf)
    margin = np.nextafter(np.ptp(weights, axis=0) * radius, np.inf)
    return np.array([np.nextafter(center[0] - margin, -np.inf),
                     np.nextafter(center[1] + margin, np.inf)])


def rank_targets(frame, protocol):
    names = frame["methods"].tolist()
    recorded = [doubled_ranks(scores).sum(axis=1) for scores in frame["scores"]]
    fits = frame["scores"].shape[2]
    positives = int(frame["positive_count"])
    denominator = 2 * fits * positives * (frame["scores"].shape[1] - positives)
    weights = []
    offsets = []
    for _, reference, comparison in protocol["ranks_of_interest"]:
        column = recorded[names.index(reference)]
        if comparison is not None:
            weights.append(column - recorded[names.index(comparison)])
            offsets.append(0)
        else:
            weights.append(column)
            offsets.append(fits * positives * (positives + 1))
    return np.array(weights).T, np.asarray(offsets), denominator


class Headroom:
    """Conservative pairwise projection on the full deployed finite input alphabet."""

    def __init__(self, states, frozen, positives):
        frozen = score_array(frozen).copy()
        states = signed_counts(states).copy()
        positives = int(signed_counts(positives).item())
        if states.ndim != 1 or states.shape != frozen.shape:
            raise ValueError("Each person needs one fixed state and score.")
        if not 0 < positives < len(states):
            raise ValueError("The class total must leave both classes nonempty.")
        frozen.setflags(write=False)
        states.setflags(write=False)
        self.states = states
        self.frozen = frozen
        self.frozen_ranks = doubled_ranks(frozen)
        self.positives = positives
        self.denominator = 2 * positives * (len(states) - positives)
        self.totals = np.bincount(states)
        unique, first = np.unique(states, return_index=True)
        self.state_score = frozen[first]
        if not np.array_equal(unique, np.arange(len(unique))) or not np.array_equal(self.state_score[states], frozen):
            raise ValueError("The deployed score must be constant on the declared states.")
        self.i, self.j = np.triu_indices(len(self.totals), k=1)
        self.s_i, self.s_j = self.totals[self.i], self.totals[self.j]
        self.direction = comparison_sign(self.state_score[self.i], self.state_score[self.j])

    def count_bounds(self, seen, verified):
        counts = np.bincount(self.states[seen], minlength=len(self.totals))
        lower = np.bincount(self.states[seen][verified == 1], minlength=len(self.totals))
        upper = lower + self.totals - counts
        return counts, lower, upper

    def determinant_bounds(self, lower, upper):
        """Pair extrema under the common positive total and the state bounds."""
        i, j = self.i, self.j
        pair_minimum = np.maximum(lower[i] + lower[j], self.positives - (upper.sum() - upper[i] - upper[j]))
        pair_maximum = np.minimum(upper[i] + upper[j], self.positives - (lower.sum() - lower[i] - lower[j]))
        largest_i = np.minimum(upper[i], pair_maximum - lower[j])
        smallest_j = np.maximum(lower[j], pair_minimum - largest_i)
        smallest_i = np.maximum(lower[i], pair_minimum - upper[j])
        largest_j = np.minimum(upper[j], pair_maximum - smallest_i)
        d_low = smallest_i * self.s_j - largest_j * self.s_i
        d_high = largest_i * self.s_j - smallest_j * self.s_i
        return d_low, d_high

    def bound(self, seen, verified, *, stop_at=None):
        counts, lower, upper = self.count_bounds(seen, verified)
        d_low, d_high = self.determinant_bounds(lower, upper)
        low_contribution = np.abs(d_low) - self.direction * d_low
        high_contribution = np.abs(d_high) - self.direction * d_high
        pair_lower = np.where(
            (d_low <= 0) & (d_high >= 0), 0, np.minimum(low_contribution, high_contribution)
        ).sum()
        pair_upper = np.maximum(low_contribution, high_contribution).sum()

        # Any candidate that uses the same states gives a conservative lower bound.
        estimated_risk = (lower + 0.5) / (counts + 1)
        candidate = np.empty_like(lower)
        candidate[np.lexsort((self.state_score, estimated_risk))] = np.arange(len(lower))
        contrast = doubled_ranks(candidate[self.states]) - self.frozen_ranks
        candidate_lower = int(exact_linear_bounds(contrast, seen, verified, self.positives)[0])
        fixed_rank_lower = int(exact_linear_bounds(self.frozen_ranks, seen, verified, self.positives)[0])
        fixed_auc_numerator = fixed_rank_lower - self.positives * (self.positives + 1)
        state_ties = np.minimum(lower * (self.totals - lower), upper * (self.totals - upper)).sum()
        upper_numerator = min(pair_upper, self.denominator - fixed_auc_numerator - state_ties)
        lower_numerator = max(0, pair_lower, candidate_lower)
        bounds = np.clip(outward_interval([lower_numerator, upper_numerator], self.denominator), 0, 1)
        tolerance = decision_threshold(stop_at)
        if tolerance is None:
            return bounds
        can_stop = int(upper_numerator) * tolerance.denominator <= self.denominator * tolerance.numerator
        return bounds, can_stop


def release(location, protocol):
    for panel_index, panel in enumerate(PANELS):
        path = location / panel
        with np.load(path / "held_reference.npz") as sealed, np.load(path / "frozen_frame.npz") as frame:
            labels = sealed["labels"]
            rng = np.random.default_rng(protocol["mask_seed"] + panel_index)
            random_order = np.array([rng.permutation(len(labels)) for _ in range(protocol["random_trajectories"])])
            schur = frame["scores"][frame["methods"].tolist().index("sparse_uncertainty")].mean(axis=1)
            ordered = np.argsort(schur, kind="stable")
            orders = np.vstack([random_order, ordered, ordered[::-1]])
        for percent in protocol["reveal_percentages"]:
            count = round(percent * len(labels) / 100)
            seen = orders[:, :count]
            np.savez_compressed(path / f"revealed_{percent:03d}.npz", seen=seen.astype(np.int16), labels=labels[seen])
        print(f"{panel}: generated {len(orders)} reveal paths", flush=True)


def certify(location, protocol):
    ntraj = protocol["random_trajectories"]
    htraj = protocol["unrestricted_oracle_trajectories"]
    targets = len(protocol["ranks_of_interest"])
    looks = len(protocol["reveal_percentages"]) - 1
    tail = protocol["confidence_alpha_trajectory"] / (looks * targets)
    tolerance = decision_threshold(protocol["gain_tolerance"])
    cutoff = stopping_cutoff(tolerance)
    for panel in PANELS:
        path = location / panel
        with np.load(path / "frozen_frame.npz") as frame:
            weights, offsets, scale = rank_targets(frame, protocol)
            positives = int(frame["positive_count"])
            auditors = [Headroom(state, score, positives)
                        for state, score in zip(frame["states"], frame["oracle_frozen_scores"], strict=True)]
        exact_path, confidence_path, oracle_path = [], [], []
        exact_decisions, confidence_decisions, oracle_decisions = [], [], []
        for percent in protocol["reveal_percentages"]:
            with np.load(path / f"revealed_{percent:03d}.npz") as observed:
                seen, labels = observed["seen"], observed["labels"]
            pairs = list(zip(seen, labels, strict=True))
            exact_numerators = [exact_linear_bounds(weights, i, y, positives) - offsets for i, y in pairs]
            exact = np.array([outward_interval(numerators, scale) for numerators in exact_numerators])
            exact_upper = np.asarray(exact_numerators, dtype=object)[:, 1, :]
            exact_stop = np.asarray(exact_upper * tolerance.denominator <= scale * tolerance.numerator, dtype=bool)
            confidence = exact[:ntraj].copy()
            if percent < 100:
                numerators = np.array([sampled_linear_bounds(weights, i, y, positives, tail)
                                       for i, y in pairs[:ntraj]]) - offsets
                directions = np.array([[-np.inf], [np.inf]])
                statistical = np.nextafter(np.nextafter(numerators, directions) / scale, directions)
                confidence[:, 0] = np.maximum(confidence[:, 0], statistical[:, 0])
                confidence[:, 1] = np.minimum(confidence[:, 1], statistical[:, 1])
            if confidence_path:
                confidence[:, 0] = np.maximum(confidence[:, 0], confidence_path[-1][:, 0])
                confidence[:, 1] = np.minimum(confidence[:, 1], confidence_path[-1][:, 1])
            oracle_results = [[audit.bound(i, y, stop_at=tolerance) for audit in auditors]
                              for i, y in pairs[:htraj] + pairs[ntraj:]]
            headroom = np.asarray([[bounds for bounds, _ in result] for result in oracle_results])
            oracle_stop = np.asarray([[stop for _, stop in result] for result in oracle_results])
            if oracle_path:
                headroom[:, :, 0] = np.maximum(headroom[:, :, 0], oracle_path[-1][:, :, 0])
                headroom[:, :, 1] = np.minimum(headroom[:, :, 1], oracle_path[-1][:, :, 1])
                oracle_stop |= oracle_decisions[-1]
            exact_path.append(exact)
            confidence_path.append(confidence)
            oracle_path.append(headroom)
            exact_decisions.append(exact_stop)
            confidence_decisions.append(exact_stop[:ntraj] | (confidence[:, 1] <= cutoff))
            oracle_decisions.append(oracle_stop)
        np.savez_compressed(path / "certified_paths.npz", exact=exact_path, confidence=confidence_path, oracle=oracle_path,
                            exact_stop=exact_decisions, confidence_stop=confidence_decisions, oracle_stop=oracle_decisions)
        print(f"{panel}: certificates written from disclosed labels", flush=True)


def doubled_pair_counts(scores, labels):
    """Count two for each correctly ordered case-control pair and one for a tie."""
    scores = score_array(scores)
    cases, controls = scores[labels == 1], scores[labels == 0]
    return np.array([
        2 * (case[:, None] > control).sum() + (case[:, None] == control).sum()
        for case, control in zip(cases.T, controls.T, strict=True)
    ])


def direct_pair_auc(scores, labels):
    """Independent per-fit AUC by enumerating every positive-negative comparison."""
    cases = int(labels.sum())
    return doubled_pair_counts(scores, labels) / (2 * cases * (len(labels) - cases))


def headroom_pair_counts(auditor, labels):
    """Independent full-table truth, with exact comparisons of posterior fractions."""
    cases = np.bincount(auditor.states[labels == 1], minlength=len(auditor.totals))
    ordered_pairs = cases[:, None] * (auditor.totals - cases)[None, :]
    ratios = cases[:, None] * auditor.totals[None, :]
    scores = auditor.state_score
    oracle = np.sum(ordered_pairs * (2 * (ratios > ratios.T) + (ratios == ratios.T)))
    frozen = np.sum(ordered_pairs * (2 * (scores[:, None] > scores) + (scores[:, None] == scores)))
    return int(oracle), int(frozen)


def full_headroom(auditor, labels):
    oracle, frozen = headroom_pair_counts(auditor, labels)
    denominator = auditor.denominator
    return {
        "distinct_states": len(auditor.totals), "singletons": int((auditor.totals == 1).sum()),
        "oracle_auc": oracle / denominator, "frozen_auc": frozen / denominator,
        "headroom": (oracle - frozen) / denominator,
        "headroom_fraction": str(Fraction(oracle - frozen, denominator)),
    }


def small_completion_check(weights, offsets, scale, auditors, truth, seed):
    rng = np.random.default_rng(seed)
    hidden = np.r_[rng.choice(np.flatnonzero(truth == 1), 6, replace=False),
                   rng.choice(np.flatnonzero(truth == 0), 6, replace=False)]
    seen = np.setdiff1d(np.arange(len(truth)), hidden)
    tested = truth.copy()
    tested[hidden] = 0
    rank_values = []
    headroom_values = []
    for completion in combinations(hidden, 6):
        current = tested.copy()
        current[list(completion)] = 1
        rank_values.append(weights[current == 1].sum(axis=0) - offsets)
        values = []
        for audit in auditors:
            oracle, frozen = headroom_pair_counts(audit, current)
            values.append(oracle - frozen)
        headroom_values.append(values)
    rank_values, headroom_values = np.asarray(rank_values), np.asarray(headroom_values)
    exact = exact_linear_bounds(weights, seen, truth[seen], int(truth.sum())) - offsets
    enumerated = np.array([rank_values.min(axis=0), rank_values.max(axis=0)])
    computed = np.array([audit.bound(seen, truth[seen]) for audit in auditors])
    minima = [Fraction(int(n), audit.denominator) for n, audit in zip(headroom_values.min(axis=0), auditors, strict=True)]
    maxima = [Fraction(int(n), audit.denominator) for n, audit in zip(headroom_values.max(axis=0), auditors, strict=True)]
    np.testing.assert_array_equal(exact, enumerated)
    assert np.all(computed[:, 0] <= truth_limits(minima)[0])
    assert np.all(computed[:, 1] >= truth_limits(maxima)[1])
    return {
        "completions_checked": len(rank_values),
        "fixed_interval_maximum_error": float(np.max(np.abs(exact - enumerated)) / scale),
        "enumerated_headroom_ranges": [[float(lo), float(hi)] for lo, hi in zip(minima, maxima, strict=True)],
        "pairwise_headroom_bounds": computed.tolist(),
    }


def verify_path(bounds, value, all_valid, exact_census=True):
    assert np.all(np.diff(bounds[..., 0], axis=0) >= 0)
    assert np.all(np.diff(bounds[..., 1], axis=0) <= 0)
    lo, hi = truth_limits(value)
    ok = (bounds[..., 0] <= lo) & (bounds[..., 1] >= hi)
    if all_valid and not ok.all():
        raise AssertionError("A completion bound failed to cover the full-data value.")
    if exact_census:
        # At complete verification the only width is outward rounding.
        assert np.all(bounds[-1, ..., 0] >= np.nextafter(lo, -np.inf))
        assert np.all(bounds[-1, ..., 1] <= np.nextafter(hi, np.inf))
    return ok


def form_rows(panel, method, values, names, found, percentages, npeople, true_values, stops=None):
    cutoff = stopping_cutoff("0.01")
    for level, percentage in enumerate(percentages):
        for k, target in enumerate(names):
            limits = values[level, :, k, :]
            nonempty = limits[:, 0] <= limits[:, 1]
            under_limit = limits[:, 1] <= cutoff if stops is None else stops[level, :, k]
            yield {
                "panel": panel, "bounds": method, "target": target,
                "verified_percentage": percentage, "verified_people": round(npeople * percentage / 100),
                "complete_data_value": float(true_values[k]),
                "trials": len(limits), "covered": int(found[level, :, k].sum()),
                "median_lower": float(np.median(limits[:, 0])), "median_upper": float(np.median(limits[:, 1])),
                "median_width": float(np.median(limits[:, 1] - limits[:, 0])),
                "first_path_lower": float(limits[0, 0]), "first_path_upper": float(limits[0, 1]),
                "lower_above_0p01": int((nonempty & (limits[:, 0] > cutoff)).sum()),
                "upper_at_most_0p01": int((nonempty & under_limit).sum()),
                "excluded_intervals": int((~nonempty).sum()),
            }


def evaluate(location, protocol):
    expected = json.loads((location / "registered_original_auc.json").read_text(encoding="utf-8"))
    rows, summary = [], {}
    n_random = protocol["random_trajectories"]
    n_headroom = protocol["unrestricted_oracle_trajectories"]
    targets = [config[0] for config in protocol["ranks_of_interest"]]
    percentages = protocol["reveal_percentages"]
    for p_index, panel in enumerate(PANELS):
        path = location / panel
        with np.load(path / "held_reference.npz") as sealed, np.load(path / "frozen_frame.npz") as frame:
            truth = sealed["labels"]
            weights, offsets, scale = rank_targets(frame, protocol)
            counts_by_fit = {name: doubled_pair_counts(score, truth)
                             for name, score in zip(frame["methods"], frame["scores"], strict=True)}
            denominator = 2 * int(truth.sum()) * (len(truth) - int(truth.sum()))
            auc_by_fit = {name: counts / denominator for name, counts in counts_by_fit.items()}
            means = {name: Fraction(int(counts.sum()), scale) for name, counts in counts_by_fit.items()}
            auditors = [Headroom(state, score, int(truth.sum()))
                        for state, score in zip(frame["states"], frame["oracle_frozen_scores"], strict=True)]
        if panel == "registered":
            for name, before in expected.items():
                np.testing.assert_allclose(auc_by_fit[name], before, atol=TOLERANCE, rtol=0)
        fixed_truth = [means[base] - (means[comparison] if comparison else 0)
                       for _, base, comparison in protocol["ranks_of_interest"]]
        oracle_truth = [full_headroom(audit, truth) for audit in auditors]
        gaps = [Fraction(row["headroom_fraction"]) for row in oracle_truth]
        completion_test = small_completion_check(
            weights, offsets, scale, auditors, truth, protocol["completion_test_seed"] + p_index
        )
        with np.load(path / "certified_paths.npz") as cert:
            exact = cert["exact"].transpose(0, 1, 3, 2)
            confidence = cert["confidence"].transpose(0, 1, 3, 2)
            oracle = cert["oracle"]
            cutoff = stopping_cutoff(str(protocol["gain_tolerance"]))
            exact_stop = cert["exact_stop"] if "exact_stop" in cert else exact[..., 1] <= cutoff
            confidence_stop = cert["confidence_stop"] if "confidence_stop" in cert else confidence[..., 1] <= cutoff
            oracle_stop = cert["oracle_stop"] if "oracle_stop" in cert else oracle[..., 1] <= cutoff
        exact_hit = verify_path(exact, fixed_truth, True)
        conf_hit = verify_path(confidence, fixed_truth, False, exact_census=False)
        oracle_hit = verify_path(oracle, gaps, True)
        items = (
            ("completion", exact[:, :n_random], targets, exact_hit[:, :n_random], fixed_truth, exact_stop[:, :n_random]),
            ("simultaneous_95", confidence, targets, conf_hit, fixed_truth, confidence_stop),
            ("completion_oracle", oracle[:, :n_headroom], protocol["oracle_methods"], oracle_hit[:, :n_headroom], gaps,
             oracle_stop[:, :n_headroom]),
        )
        for method, values, names, hit, actual, stops in items:
            rows.extend(form_rows(panel, method, values, names, hit, percentages, len(truth), actual, stops))
        for j, structure in enumerate(protocol["structured_trajectories"]):
            rows.extend(form_rows(panel, f"completion_{structure}", exact[:, n_random + j:n_random + j + 1],
                                  targets, exact_hit[:, n_random + j:n_random + j + 1], percentages, len(truth),
                                  fixed_truth, exact_stop[:, n_random + j:n_random + j + 1]))
            rows.extend(form_rows(panel, f"completion_oracle_{structure}", oracle[:, n_headroom + j:n_headroom + j + 1],
                                  protocol["oracle_methods"], oracle_hit[:, n_headroom + j:n_headroom + j + 1],
                                  percentages, len(truth), gaps, oracle_stop[:, n_headroom + j:n_headroom + j + 1]))
        summary[panel] = {
            "n": len(truth), "positive": int(truth.sum()),
            "complete_auc_by_method": {name: float(value) for name, value in means.items()},
            "complete_gains": dict(zip(targets, map(float, fixed_truth), strict=True)),
            "finite_oracles_first_fit": dict(zip(protocol["oracle_methods"], oracle_truth, strict=True)),
            "all_looks_all_fixed_targets_covered": int(conf_hit.all(axis=(0, 2)).sum()),
            "random_trajectories": n_random, "deterministic_headroom_trajectories": n_headroom,
            "random_and_structured_completion_paths_all_cover": bool(exact_hit.all() and oracle_hit.all()),
            "registered_auc_cells_reproduced_by_direct_pairs": int(sum(len(x) for x in auc_by_fit.values()))
            if panel == "registered" else 0,
            "completion_test": completion_test,
        }
        print(panel, json.dumps(summary[panel], ensure_ascii=False), flush=True)
    (location / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (location / "trajectories.csv").open("w", encoding="utf-8", newline="") as file:
        out = csv.DictWriter(file, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("release", "certify", "evaluate"))
    parser.add_argument("location", type=Path)
    args = parser.parse_args()
    config = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    stages = {"release": release, "certify": certify, "evaluate": evaluate}
    stages[args.stage](args.location, config)
