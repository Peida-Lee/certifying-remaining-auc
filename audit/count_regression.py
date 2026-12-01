"""Reproduce three finite-count failures and check the corrected certificates."""

import argparse
import json
from fractions import Fraction
from itertools import product
from math import ceil, comb
from pathlib import Path

import numpy as np

from clean_bounds import RankingFamily, comparison_sign, rank_comparators, stopping_cutoff
from exact_stop_audit import exact_headroom
from registry import hybrid_certificate, hypergeometric_limits, projection_certificate, registry_contrast_bounds
from v749_masked_reveal import Headroom, direct_pair_auc, doubled_pair_counts, doubled_ranks, exact_linear_bounds, outward_interval
from verification_study import proportional_apportion
from vertex_and_threshold import lower_endpoint_fixed_total, vertex_endpoint


TOLERANCE = Fraction(1, 100)


def independent_reversed_gap(cases, controls):
    """Count the excess correctly ordered pairs after reversing a two-state score."""
    a, b = map(int, cases)
    c, d = map(int, controls)
    return Fraction(max(0, a * d - b * c), (a + b) * (c + d))


def clean_unsigned():
    score = np.array([[1, 0]])
    family = RankingFamily(2)
    rows = []
    for draws, dtype in product((2, 250), (np.uint8, np.int16, np.int64)):
        case = np.array([0, draws], dtype=dtype)
        control = np.array([draws, 0], dtype=dtype)
        true_gain = independent_reversed_gap(case[::-1], control[::-1])
        result = rank_comparators(case, control, score, family)
        upper = float(result["rank"][0])
        if upper < true_gain or Fraction(upper) <= TOLERANCE:
            raise AssertionError(f"Incorrect clean-label stop with {dtype} counts of {draws}.")
        rows.append({"dtype": str(case.dtype), "per_class": draws, "true_gain": str(true_gain),
                     "directional_upper": upper, "retained_orders": result["extensions"]})
    return rows


def registry_detection_probability():
    sizes, cases, draws = (304, 192), (156, 96), (192, 128)
    controls = tuple(n - y for n, y in zip(sizes, cases, strict=True))
    true_gain = independent_reversed_gap(cases, controls)
    supports = [range(max(0, n - c), min(n, y) + 1)
                for n, y, c in zip(draws, cases, controls, strict=True)]
    observations = np.array(list(product(*supports)), dtype=np.int64)[..., None]
    local_weights = [
        {x: comb(y, x) * comb(c, n - x) for x in support}
        for y, c, n, support in zip(cases, controls, draws, supports, strict=True)
    ]
    exact_weights = [local_weights[0][int(x)] * local_weights[1][int(y)]
                     for x, y in observations[..., 0]]
    total_weight = comb(sizes[0], draws[0]) * comb(sizes[1], draws[1])
    assert sum(exact_weights) == total_weight

    bounds = []
    results = {}
    for dtype in (np.int16, np.uint16, np.int64):
        cells = np.array(sizes, dtype=dtype)[:, None]
        sample = np.array(draws, dtype=dtype)[:, None]
        seen = observations.astype(dtype)
        lower, upper = hypergeometric_limits(cells, sample, seen, 0.05 / 8)
        endpoints = [
            hybrid_certificate(cells, lo, hi, sample, verified, [0, 1], 0.025)
            for lo, hi, verified in zip(lower, upper, seen, strict=True)
        ]
        bounds.append(endpoints)
        stopped = [Fraction(value) <= TOLERANCE for value in endpoints]
        false_stop = Fraction(sum(weight for weight, stop in zip(exact_weights, stopped, strict=True) if stop),
                              total_weight)
        if not false_stop < Fraction(5, 100):
            raise AssertionError(f"Exact false-stop probability exceeded the nominal limit for {dtype}.")
        results[str(cells.dtype)] = float(false_stop)
    np.testing.assert_array_equal(bounds[0], bounds[1])
    np.testing.assert_array_equal(bounds[0], bounds[2])
    return {"population": sizes, "positive": cases, "draws": draws, "true_gain": str(true_gain),
            "verification_outcomes": len(observations), "exact_false_stop_probability": results}


def imbalanced_registry():
    cells = np.array([[6_866_988], [13_133_948]], dtype=np.uint64)
    controls = np.array([[1], [2]], dtype=np.uint64)
    cases = cells - controls
    true_gain = independent_reversed_gap(cases[:, 0], controls[:, 0])
    score = np.array([0, 1], dtype=np.uint8)
    direct, split, _ = projection_certificate(cells, cases, cases, score, split=True)
    hybrid = hybrid_certificate(cells, cases, cases, cells, cases, score, 0.025)
    vertex = vertex_endpoint(cells, cases, cases, score)
    result = {"joint": direct, "split": split, "hybrid": hybrid, "vertex": vertex}
    if true_gain <= TOLERANCE or any(Fraction(value) < true_gain for value in result.values()):
        raise AssertionError("The extreme-imbalance case crossed the exact stopping threshold.")
    return {"population": cells[:, 0].tolist(), "controls": controls[:, 0].tolist(),
            "true_gain": str(true_gain), "upper_bounds": result}


def exact_lower_endpoint():
    """Compare the LP lower bound with independent enumeration of masked labels."""
    results = []
    scores = np.array([0, 1], dtype=np.uint8)
    limits = (
        (np.array([[305], [191]]), np.array([[156], [96]]), None, 252),
        (np.array([[305], [191]]), np.array([[156], [94]]), np.array([[158], [96]]), 252),
        (np.array([[6_866_988], [13_133_948]]), np.array([[6_866_987], [13_133_946]]), None, 20_000_933),
    )
    for cells, lower, upper, total in limits:
        upper = lower if upper is None else upper
        state0, state1 = cells[:, 0]
        oracle = min(
            independent_reversed_gap((cases, total - cases), (state0 - cases, state1 - total + cases))
            for cases in range(int(lower[0, 0]), int(upper[0, 0]) + 1)
            if lower[1, 0] <= total - cases <= upper[1, 0]
        )
        types = (int, np.int16, np.uint16, np.int64) if total <= 32767 else (int, np.int64)
        endpoints = {dtype.__name__: lower_endpoint_fixed_total(cells, lower, upper, scores, dtype(total))
                     for dtype in types}
        for dtype, value in endpoints.items():
            if Fraction(value) > oracle or float(oracle) - value > 1e-10:
                raise AssertionError(f"Lower endpoint failed for {dtype} in a frame of {cells.sum()}.")
        results.append({"population": int(cells.sum()), "total_cases": total, "lower_truth": str(oracle),
                        "certified_lower": endpoints})
    states = np.repeat([0, 1], [305, 191])
    labels = np.r_[np.arange(305) < 156, np.arange(191) < 96]
    passed = Headroom(states, scores[states], np.uint16(252)).bound(np.arange(len(states)), labels)
    np.testing.assert_allclose(passed, [float(Fraction(43, 5124))] * 2, atol=2e-12, rtol=0)
    return results


def mixed_score_comparisons():
    """Check each ranking before any cross-model combination of its coefficients."""
    cells = np.array([[10], [10]])
    cases = np.array([[10], [0]])
    integer = np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64)
    floating = np.array([1, 0], dtype=np.float64)
    opposing = np.array([-(2**63), 2**63 - 1], dtype=np.int64)
    labels = np.repeat([1, 0], 10)
    states = np.repeat([0, 1], 10)
    rows = []
    for frozen, candidates in ((integer, (floating, opposing)), (floating, (integer, opposing))):
        frozen_auc = direct_pair_auc(frozen[states, None], labels)[0]
        expected = [float(direct_pair_auc(candidate[states, None], labels)[0] - frozen_auc)
                    for candidate in candidates]
        lo, hi = registry_contrast_bounds(cells, cases, cases, frozen, candidates)
        np.testing.assert_allclose(lo, expected, atol=3e-12, rtol=0)
        np.testing.assert_allclose(hi, expected, atol=3e-12, rtol=0)
        assert np.all(lo <= expected) and np.all(hi >= expected)
        rows.append({"frozen": str(frozen.dtype), "challengers": [str(g.dtype) for g in candidates],
                     "pair_counts_truth": expected, "lower": lo.tolist(), "upper": hi.tolist()})
    mixed = (integer[0], integer[1], 0.5)
    cells_with_unused_state = np.r_[cells, [[0]]]
    cases_with_unused_state = np.r_[cases, [[0]]]
    exact_mixed = projection_certificate(cells_with_unused_state, cases_with_unused_state,
                                         cases_with_unused_state, mixed)[0]
    if exact_mixed != 1.0:
        raise AssertionError("A heterogeneous score vector lost its two distinct unsigned values.")
    rows.append({"frozen": ["uint64", "uint64", "float"], "full_verification_upper": exact_mixed})
    longdouble_limit = 2 ** (int(np.finfo(np.longdouble).nmant) + 1)
    extended = np.longdouble(str(longdouble_limit))
    higher = longdouble_limit + 1
    order = comparison_sign([higher], [extended]).item()
    upper = projection_certificate(cells, cases, cases, (extended, higher))[0]
    if order != 1 or upper != 1.0:
        raise AssertionError("An extended floating score erased a mixed-integer ordering.")
    rows.append({"frozen": ["longdouble", "int"], "full_verification_upper": upper})
    return rows


def review_full_verification_cases():
    """Run the reviewer's two counterexamples with the pinned NumPy build."""
    cells = np.full((2, 2), 100, dtype=np.uint16)
    cases = np.array([[51, 50], [49, 50]], dtype=np.uint16)
    margins = np.full((2, 2), 100, dtype=np.uint16)
    frozen = np.array([0.0, 0.0])
    lower = lower_endpoint_fixed_total(cells, cases, cases, frozen, np.int16(200), margins)
    upper = projection_certificate(cells, cases, cases, frozen, margins)[0]
    truth = Fraction(1, 200)
    if not Fraction(lower) <= truth <= Fraction(upper) or upper - lower > 5e-12:
        raise AssertionError("The lower and upper endpoints did not enclose the complete-table truth.")
    cells = np.array([[10], [10]])
    cases = np.array([[10], [0]])
    challenger = np.array([2**53 + 1, 2**53], dtype=np.int64)
    lo, hi = registry_contrast_bounds(cells, cases, cases, frozen, (challenger,))
    if not lo[0] <= 0.5 <= hi[0] or hi[0] - lo[0] > 5e-12:
        raise AssertionError("The integer challenger lost its positive-negative ordering.")
    return {"numpy_version": np.__version__, "tied_score_complete_headroom": [lower, upper],
            "mixed_incumbent_and_challenge_gain": [float(lo[0]), float(hi[0])]}


def large_cell_verification_limits():
    """Check exact thin-sample limits and the logical fallback at large counts."""
    population = 20_000_936
    boundary = population // 11
    threshold = float(Fraction(boundary, population)) - 1e-12
    audited = Fraction(float(np.nextafter(threshold, 0.0)))
    one, high = hypergeometric_limits(population, 1, 1, threshold)
    if (one, high) != (ceil(population * audited), population):
        raise AssertionError("The exact one-record audit excluded the correct endpoint.")
    complement = hypergeometric_limits(population, population - 1, 0, 0.025)
    fallback = hypergeometric_limits(population, 5000, 200, 0.025)
    assert complement == (0, 0)
    assert 200 < fallback[0] <= round(0.04 * population) <= fallback[1] < population - 4800
    return {"population": population, "one_record_limits": [int(one), int(high)],
            "one_unverified_record_limits": list(map(int, complement)),
            "concentration_large_cell_limits": list(map(int, fallback))}


def allocation_rounding():
    """Split distinct remainders once and preserve exact budgets under caps."""
    samples = [
        ([10, 10, 10, 10], [1, 1, 1, 1], 3, [1, 1, 1, 0]),
        ([1, 4, 4], [1, 1, 1], 8, [1, 4, 3]),
        ([1, 4, 4], [5, 0, 0], 6, [1, 3, 2]),
        ([100, 100, 100, 100], [4, 3, 2, 1], 17, [7, 5, 3, 2]),
        ([0, 30, 30], [100, 0, 0], 9, [0, 5, 4]),
    ]
    for cells, weight, budget, expected in samples:
        observed = proportional_apportion(np.array(cells, dtype=np.uint8), weight, budget)
        np.testing.assert_array_equal(observed, expected)
    return {"cases": len(samples), "four_equal_cells_three_labels": samples[0][-1]}


def registry_population_boundary():
    """Reproduce the review's adjacent-size example with both upper certificates."""
    draws = np.full((2, 1), 1024)
    verified = np.array([[4], [30]])
    rows = []
    for size in (4096, 4097):
        cells = np.full((2, 1), size)
        lower, upper = hypergeometric_limits(cells, draws, verified, 0.05 / 4)
        direct = projection_certificate(cells, lower, upper, [0, 1])[0]
        half_lo, half_hi = hypergeometric_limits(cells, draws, verified, 0.05 / 8)
        hybrid = hybrid_certificate(cells, half_lo, half_hi, draws, verified, [0, 1], 0.025)
        if max(direct, hybrid) > stopping_cutoff("0.01"):
            raise AssertionError("One extra ordinary record per state flipped the certification.")
        rows.append({"state_n": size, "direct_cell_intervals": np.column_stack((lower, upper)).tolist(),
                     "hybrid_cell_intervals": np.column_stack((half_lo, half_hi)).tolist(),
                     "direct_upper": direct, "hybrid_upper": hybrid})
    return rows


def gain_hidden_by_float_rounding():
    """A gap above the tolerance that rounds to the same binary64 value."""
    case_count, control_count = 100_000_009, 100_000_011
    cases = np.array([[case_count - 44_500_004], [44_500_004]])
    controls = np.array([[control_count - 45_500_005], [45_500_005]])
    cells = cases + controls
    truth = independent_reversed_gap(cases[:, 0], controls[:, 0])
    assert truth == TOLERANCE + Fraction(1, 100 * case_count * control_count)
    assert float(truth) == float(TOLERANCE)
    frozen = np.array([0, 1])
    direct, separate, _, direct_stop = projection_certificate(cells, cases, cases, frozen, split=True,
                                                               stop_at=TOLERANCE)
    hybrid, hybrid_stop = hybrid_certificate(cells, cases, cases, cells, cases, frozen, 0.025, stop_at=TOLERANCE)
    vertex, vertex_stop = vertex_endpoint(cells, cases, cases, frozen, stop_at=TOLERANCE)
    uppers = [direct, separate, hybrid, vertex]
    if any(Fraction(value) < truth or value <= stopping_cutoff("0.01") for value in uppers):
        raise AssertionError("A gain was rounded down across the decimal stopping threshold.")
    if direct_stop or hybrid_stop or vertex_stop:
        raise AssertionError("An exact decision stopped at a gain just above the tolerance.")
    return {"truth_as_fraction": str(truth), "binary64_truth": float(truth), "uppers": uppers}


def exactly_at_closed_threshold():
    cells = np.full((2, 1), 200)
    cases = np.array([[101], [99]])
    scores = [0, 1]
    truth = independent_reversed_gap(cases[:, 0], (cells - cases)[:, 0])
    assert truth == TOLERANCE
    upper, _, _, stop = projection_certificate(cells, cases, cases, scores, stop_at=TOLERANCE)
    hybrid = hybrid_certificate(cells, cases, cases, cells, cases, scores, 0.025, stop_at=TOLERANCE)
    vertex = vertex_endpoint(cells, cases, cases, scores, stop_at=TOLERANCE)
    for bound, decision in ((upper, stop), hybrid, vertex):
        assert Fraction(bound) >= truth and decision
    states = np.repeat(scores, 200)
    labels = np.r_[np.arange(200) < 101, np.arange(200) < 99]
    completed, completion_stop = Headroom(states, states, 200).bound(
        np.arange(len(labels)), labels, stop_at=TOLERANCE
    )
    assert Fraction(completed[0]) <= truth <= Fraction(completed[1]) and completion_stop
    return {"truth_as_fraction": str(truth), "direct_upper_and_stop": [upper, stop],
            "vertex_upper_and_stop": list(vertex), "hybrid_upper_and_stop": list(hybrid),
            "high_cardinality_interval_and_stop": [completed.tolist(), completion_stop]}


def exact_decisions_against_enumeration():
    rng = np.random.default_rng(2611261916)
    checked = 0
    below_by = Fraction(1, 10**25)
    for _ in range(80):
        cells = rng.integers(1, 9, (3, 1))
        lower = rng.integers(cells + 1)
        upper = rng.integers(lower, cells + 1)
        scores = rng.integers(0, 4, size=3).tolist()
        counts = [range(lo, hi + 1) for lo, hi in zip(lower[:, 0], upper[:, 0], strict=True)]
        gaps = [exact_headroom(cells, np.asarray(table)[:, None], scores) for table in product(*counts)]
        feasible = [gap for gap in gaps if gap is not None]
        if not feasible:
            continue
        sharp = max(feasible)
        assert projection_certificate(cells, lower, upper, scores, stop_at=sharp)[3]
        if sharp:
            assert not projection_certificate(cells, lower, upper, scores, stop_at=sharp - below_by)[3]
        checked += 1
    return {"feasible_tables_checked": checked, "below_boundary_offset": str(below_by)}


def frozen_high_cardinality_inputs():
    states = np.repeat([0, 1], 10).astype(np.uint64)
    scores = states.astype(float)
    labels = np.repeat([1, 0], 10)
    auditor = Headroom(states, scores, np.uint8(10))
    states[:] = 0
    scores[:] = 0
    interval = auditor.bound(np.arange(len(labels)), labels)
    np.testing.assert_allclose(interval, [1.0, 1.0], atol=2e-12, rtol=0)
    weights = np.array([-2, 5, 1])
    values = exact_linear_bounds(weights, np.array([0]), np.array([0]), np.uint8(1))
    np.testing.assert_array_equal(values, [1, 5])
    return {"immutable_state_and_scores_interval": interval.tolist(), "unsigned_total_linear_limits": values.tolist()}


def exact_census_endpoint():
    exact = Fraction(17357, 245000)
    nearest = float(exact)
    assert Fraction(nearest) < exact
    lower, upper = outward_interval([exact.numerator, exact.numerator], exact.denominator)
    assert Fraction(lower) <= exact <= Fraction(upper)
    observed = np.array([1, 0, 0, 0])
    scores = np.array([[1, 0], [0, 1], [2, 1], [2, 1]])
    pair_counts = doubled_pair_counts(scores, observed)
    ranks = doubled_ranks(scores)
    weights = np.column_stack((ranks[:, 0] - 2, ranks[:, 1] - ranks[:, 0]))
    endpoints = outward_interval(exact_linear_bounds(weights, np.arange(4), observed, 1), 6)
    truth = (Fraction(int(pair_counts[0]), 6), Fraction(int(pair_counts[1] - pair_counts[0]), 6))
    assert truth == (Fraction(1, 3), Fraction(-1, 3))
    for (bound_lo, bound_hi), value in zip(endpoints.T, truth, strict=True):
        assert Fraction(bound_lo) <= value <= Fraction(bound_hi)
    return {"exact_headroom": str(exact), "nearest_binary64_below_truth": nearest,
            "outward_interval": [lower, upper], "full_four_person_auc_and_signed_gain": endpoints.T.tolist()}


def total_case_interval():
    cells = np.array([[3, 1], [1, 3]])
    lower = np.zeros_like(cells)
    group = [[0, 1], [0, 4]]
    score = [0, 1]
    case_limits = (4, 5)
    people_scores = np.repeat(score, cells.sum(axis=1))
    gains = []
    for counts in product(*(range(n + 1) for n in cells.flat)):
        table = np.asarray(counts).reshape(cells.shape)
        if not case_limits[0] <= table.sum() <= case_limits[1] or table[:, 0].sum() > 1:
            continue
        labels = np.r_[np.arange(4) < table[0].sum(), np.arange(4) < table[1].sum()]
        correct, reversed_correct = doubled_pair_counts(np.column_stack((people_scores, 1 - people_scores)), labels)
        gain = Fraction(int(reversed_correct - correct), 2 * int(labels.sum()) * int((~labels).sum()))
        gains.append(gain)
    assert len(gains) and max(gains) == 0
    group_only = projection_certificate(cells, lower, cells, score, group)[0]
    direct, split, orders = projection_certificate(cells, lower, cells, score, group, split=True,
                                                   case_limits=case_limits)
    hybrid = hybrid_certificate(cells, lower, cells, lower, lower, score, 0.025,
                                group_limits=group, case_limits=case_limits)
    left, right = registry_contrast_bounds(cells, lower, cells, score, ([1, 0],),
                                          group_limits=group, case_limits=case_limits)
    invalid = projection_certificate(cells, lower, cells, score, group, case_limits=(6, 7))
    if not orders or invalid != (1.0, 1.0, 0):
        raise AssertionError("The prevalence cuts did not distinguish a feasible region and an empty region.")
    assert Fraction(group_only) >= Fraction(2, 3)
    assert direct <= stopping_cutoff("0.01") and hybrid <= stopping_cutoff("0.01") and split >= direct
    assert Fraction(left[0]) <= min(gains) <= max(gains) <= Fraction(right[0])
    assert abs(left[0] - float(min(gains))) <= 3e-12 and right[0] <= 3e-12
    return {"eligible_tables": len(gains), "exact_reversed_contrast": [str(min(gains)), str(max(gains))],
            "stratum_only_upper": group_only, "joint_case_and_stratum_upper": direct, "hybrid_upper": hybrid,
            "split_upper": split, "challenger_interval": [float(left[0]), float(right[0])],
            "empty_region_public_result": list(invalid)}


def main(output):
    cutoff = stopping_cutoff("0.01")
    assert Fraction(float(cutoff)) <= TOLERANCE < Fraction(float(np.nextafter(cutoff, np.inf)))
    result = {"clean_count_representations": clean_unsigned(),
              "registry_narrow_counts": registry_detection_probability(),
              "rare_control_threshold": imbalanced_registry(),
              "lower_endpoint_total_types": exact_lower_endpoint(),
              "mixed_score_challenger_comparisons": mixed_score_comparisons(),
              "review_fully_verified_cases": review_full_verification_cases(),
              "large_cell_verification_limits": large_cell_verification_limits(),
              "gain_hidden_by_float_rounding": gain_hidden_by_float_rounding(),
              "exactly_at_closed_threshold": exactly_at_closed_threshold(),
              "exact_decisions_against_enumeration": exact_decisions_against_enumeration(),
              "allocation_rounding": allocation_rounding(),
              "registry_population_boundary": registry_population_boundary(),
              "frozen_high_cardinality_inputs": frozen_high_cardinality_inputs(),
              "exact_census_endpoint": exact_census_endpoint(),
              "total_case_interval": total_case_interval()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["registry_narrow_counts"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
