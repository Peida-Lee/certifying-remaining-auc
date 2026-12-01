"""Vertex baseline and lower-endpoint check for registry AUC certificates."""

import argparse
import json
import os
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter_ns

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import linprog

from clean_bounds import ROUNDING_ALLOWANCE, comparison_sign, score_array, signed_counts
from registry import (
    count_inputs, decision_threshold, exact_threshold, feasible_case_range, hypergeometric_limits,
    integer_ratio_upper, projection_certificate,
)
from verification_study import (
    METHODS,
    ROOT,
    allocation,
    clinical_panels,
    simulated_panel,
    verification_orders,
    weights_for_allocation,
)


@lru_cache(maxsize=None)
def endpoint_choices(size):
    return np.arange(1 << size)[:, None] & (1 << np.arange(size)) != 0


def aggregate_vertices(lower, upper, total_interval):
    """Vertices of the statewise box with applicable case-total cuts."""
    case_min, case_max = total_interval
    corners = np.where(endpoint_choices(len(lower)), upper, lower)
    sums = corners.sum(axis=1)
    blocks = [corners[(sums >= case_min) & (sums <= case_max)]]
    for cut in dict.fromkeys((case_min, case_max)):
        if not lower.sum() < cut < upper.sum():
            continue
        for free in range(len(lower)):
            fixed = np.delete(np.arange(len(lower)), free)
            boundary = np.where(endpoint_choices(len(fixed)), upper[fixed], lower[fixed])
            remaining = cut - boundary.sum(axis=1)
            valid = (remaining >= lower[free]) & (remaining <= upper[free])
            vertices = np.empty((valid.sum(), len(lower)), dtype=lower.dtype)
            vertices[:, fixed] = boundary[valid]
            vertices[:, free] = remaining[valid]
            blocks.append(vertices)
    return np.concatenate(blocks)


def vertex_endpoint(counts, lower_counts, upper_counts, scores, case_total=None, *, case_limits=None, stop_at=None):
    """Exact direct upper endpoint when the constraints aggregate to a box."""
    limit = decision_threshold(stop_at)
    size, counts, lower_counts, upper_counts, _ = count_inputs(counts, lower_counts, upper_counts)
    if case_total is not None:
        case_total = int(signed_counts(case_total).item())
        lo, hi = (case_total, case_total) if case_limits is None else case_limits
        case_limits = (max(case_total, lo), min(case_total, hi))
    prevalence = feasible_case_range(lower_counts, upper_counts, size, case_limits=case_limits)
    if prevalence[0] > prevalence[1]:
        return 1.0 if limit is None else (1.0, False)
    totals = counts.sum(axis=1)
    vertices = aggregate_vertices(lower_counts.sum(axis=1), upper_counts.sum(axis=1), prevalence)
    if len(vertices) == 0:
        return 1.0 if limit is None else (1.0, False)
    i, j = np.triu_indices(len(totals), k=1)
    determinant = vertices[:, i] * totals[j] - vertices[:, j] * totals[i]
    scores = score_array(scores)
    orientation = comparison_sign(scores[i], scores[j])
    numerator = (np.abs(determinant) - determinant * orientation).sum(axis=1)
    cases = vertices.sum(axis=1)
    denominator = 2 * cases * (size - cases)
    value = np.max(integer_ratio_upper(numerator, denominator, size))
    upper = float(np.clip(value + ROUNDING_ALLOWANCE, 0, 1))
    return upper if limit is None else (upper, bool(exact_threshold(numerator, denominator, limit, size)))


def lower_endpoint_fixed_total(counts, lower, upper, scores, case_total, group_limits=None):
    """Compute the continuous lower endpoint, returning zero for an empty region."""
    counts = signed_counts(counts)
    case_total = int(signed_counts(case_total).item())
    states, strata = counts.shape
    cells = states * strata
    totals = [sum(map(int, row)) for row in counts]
    total = sum(totals)
    if not 0 < case_total < total:
        raise ValueError("The fixed case total must leave both classes nonempty.")
    if states == 1:
        return 0.0
    totals_array = np.asarray(totals, dtype=np.int64 if total <= 2**30 else object)
    i, j = np.triu_indices(states, k=1)
    pairs = len(i)
    state_sum = np.eye(states, dtype=np.int64).repeat(strata, axis=1)
    determinants = state_sum[i] * totals_array[j, None] - state_sum[j] * totals_array[i, None]
    scores = score_array(scores)
    signs = comparison_sign(scores[i], scores[j])
    bounds = list(zip(np.asarray(lower).ravel().tolist(), np.asarray(upper).ravel().tolist(), strict=True))
    if group_limits is not None:
        group_limits = np.asarray(group_limits).tolist()
    if case_total > total - case_total:
        case_total = total - case_total
        signs = -signs
        bounds = [(int(n) - hi, int(n) - lo) for n, (lo, hi) in zip(counts.flat, bounds, strict=True)]
        if group_limits is not None:
            group_sizes = [sum(map(int, column)) for column in counts.T]
            group_limits = [(n - hi, n - lo) for n, (lo, hi) in zip(group_sizes, group_limits, strict=True)]
    bounds = [(max(0, lo), min(case_total, hi)) for lo, hi in bounds]
    if any(lo > hi for lo, hi in bounds):
        return 0.0
    by_stratum = [bounds[j::strata] for j in range(strata)]
    minimums = [sum(lo for lo, _ in region) for region in by_stratum]
    maximums = [sum(hi for _, hi in region) for region in by_stratum]
    if group_limits is not None:
        minimums = [max(lo, group[0]) for lo, group in zip(minimums, group_limits, strict=True)]
        maximums = [min(hi, group[1]) for hi, group in zip(maximums, group_limits, strict=True)]
    if (any(lo > hi for lo, hi in zip(minimums, maximums, strict=True))
            or not sum(minimums) <= case_total <= sum(maximums)):
        return 0.0
    numerator_units = total * case_total
    slack = np.eye(pairs, dtype=np.int64)
    constraint = np.block([[determinants, -slack], [-determinants, -slack]])
    right = [Fraction(0)] * len(constraint)
    row_units = [numerator_units] * len(constraint)
    if group_limits is not None:
        group_rows = np.zeros((strata, cells + pairs), dtype=np.int64)
        group_rows[:, :cells] = np.tile(np.eye(strata, dtype=np.int64), states)
        constraint = np.vstack((constraint, group_rows, -group_rows))
        group_floor, group_cap = zip(*group_limits, strict=True)
        right.extend([Fraction(value) for value in group_cap])
        right.extend([-Fraction(value) for value in group_floor])
        row_units.extend([case_total] * (2 * strata))
    mass_constraint = np.r_[np.ones(cells, dtype=int), np.zeros(pairs, dtype=int)]
    objective = [*map(int, -signs @ determinants), *([1] * pairs)]
    variable_units = [case_total] * cells + [numerator_units] * pairs
    bounds.extend((0, min(totals[a] * totals[b], case_total * max(totals[a], totals[b])))
                  for a, b in zip(i, j, strict=True))
    scaled_constraint = np.asarray(constraint, dtype=float) * np.asarray(variable_units, dtype=float)
    scaled_constraint /= np.asarray(row_units, dtype=float)[:, None]
    fit = linprog(
        [value * unit / numerator_units for value, unit in zip(objective, variable_units, strict=True)],
        A_ub=scaled_constraint,
        b_ub=[float(value / unit) for value, unit in zip(right, row_units, strict=True)],
        A_eq=mass_constraint[None, :], b_eq=[1.0],
        bounds=[(lo / unit, hi / unit) for (lo, hi), unit in zip(bounds, variable_units, strict=True)],
        method="highs",
    )
    if not fit.success:
        raise RuntimeError(f"The lower-endpoint linear program failed: {fit.message}")

    # The solver proposes multipliers. Evaluate their lower bound over the
    # original box with rationals, independently of its feasibility tolerances.
    dual = [Fraction(min(float(weight), 0.0)) * numerator_units / unit
            for weight, unit in zip(fit.ineqlin.marginals, row_units, strict=True)]
    equality_dual = Fraction(float(fit.eqlin.marginals[0])) * total
    lower_numerator = sum(weight * value for weight, value in zip(dual, right, strict=True))
    lower_numerator += equality_dual * case_total
    for coefficient, column, equality, (lo, hi) in zip(
            objective, constraint.T, mass_constraint, bounds, strict=True):
        residual = coefficient - equality_dual * int(equality)
        residual -= sum(weight * int(entry) for weight, entry in zip(dual, column, strict=True) if entry)
        lower_numerator += residual * Fraction(lo if residual >= 0 else hi)
    ratio = lower_numerator / (2 * case_total * (total - case_total))
    return max(0.0, float(ratio) - ROUNDING_ALLOWANCE)


def check_small_integer_tables():
    """Compare both upper endpoint solvers with explicit feasible assignments."""
    rng = np.random.default_rng(2611260704)
    errors = {"profile_box": 0.0, "vertex_box": 0.0, "profile_stratified": 0.0,
              "profile_with_case_cut": 0.0, "vertex_with_case_cut": 0.0}
    lower_checked = 0
    i, j = np.triu_indices(4, k=1)
    for iteration in range(200):
        counts = rng.integers(1, 4, size=(4, 2))
        anchor = rng.integers(counts + 1)
        anchor[0, 0] = 1
        anchor[1, 0] = 0
        lower = rng.integers(anchor + 1)
        upper = rng.integers(anchor, counts + 1)
        scores = rng.integers(0, 3, size=len(counts))
        ranges = [range(lo, hi + 1) for lo, hi in zip(lower.flat, upper.flat, strict=True)]
        tables = np.asarray(list(product(*ranges))).reshape(-1, *counts.shape)
        population = counts.sum(axis=1)
        cases = tables.sum(axis=(1, 2))
        orientations = comparison_sign(scores[i], scores[j])

        def gains_for(mask):
            positives = tables[mask].sum(axis=2)
            negatives = population - positives
            cross = positives[:, i] * negatives[:, j] - positives[:, j] * negatives[:, i]
            losses = np.abs(cross) - cross * orientations
            return losses.sum(axis=1) / (2 * cases[mask] * (population.sum() - cases[mask]))

        valid = (cases > 0) & (cases < population.sum())
        limits = None
        if iteration >= 100:
            stratum_totals = anchor.sum(axis=0)
            limits = np.column_stack((stratum_totals, stratum_totals))
            valid &= np.all(tables.sum(axis=1) == stratum_totals, axis=1)
        gains = gains_for(valid)
        expected = np.max(gains)
        profiled = projection_certificate(counts, lower, upper, scores, limits)[0]
        key = "profile_box" if limits is None else "profile_stratified"
        errors[key] = max(errors[key], abs(profiled - expected))
        if limits is None:
            vertex = vertex_endpoint(counts, lower, upper, scores)
            errors["vertex_box"] = max(errors["vertex_box"], abs(vertex - expected))
        case_total = int(anchor.sum())
        lower_value = lower_endpoint_fixed_total(counts, lower, upper, scores, case_total, limits)
        minimum_integer = np.min(gains[cases[valid] == case_total])
        if lower_value > minimum_integer + 1e-10:
            raise AssertionError(f"Certified lower endpoint exceeded a compatible table on iteration {iteration}.")
        lower_checked += 1

        case_limits = (case_total - 1, case_total + 1)
        case_cut = (cases > 0) & (cases < population.sum()) & (cases >= case_limits[0]) & (cases <= case_limits[1])
        cut_strata = None
        if limits is not None:
            cut_strata = limits + [-1, 2]
            stratum_cases = tables.sum(axis=1)
            case_cut &= np.all((stratum_cases >= cut_strata[:, 0]) & (stratum_cases <= cut_strata[:, 1]), axis=1)
        expected = gains_for(case_cut).max()
        profiled = projection_certificate(counts, lower, upper, scores, cut_strata, case_limits=case_limits)[0]
        errors["profile_with_case_cut"] = max(errors["profile_with_case_cut"], abs(profiled - expected))
        if cut_strata is None:
            vertex = vertex_endpoint(counts, lower, upper, scores, case_limits=case_limits)
            errors["vertex_with_case_cut"] = max(errors["vertex_with_case_cut"], abs(vertex - expected))
    if max(errors.values()) > 1e-9:
        raise AssertionError(f"Small-table endpoints differ from enumeration: {errors}")
    return {"cell_boxes": 100, "with_stratum_totals": 100, "maximum_absolute_errors": errors,
            "fixed_total_lower_cases_checked": lower_checked, "with_total_case_intervals": 200}


def benchmark_nhanes(config, source, reps):
    timing = []
    for group, panel in enumerate(clinical_panels(config, source), start=1):
        name, cells, positives, scores, dev_count, dev_positive = panel
        rng = np.random.default_rng(config["evaluation_seed"] + group)
        prefixes = verification_orders(cells, positives, config["evaluation_repetitions"], rng)
        allocation_weights = weights_for_allocation(cells, dev_count, dev_positive, scores, config)
        tail = config["alpha"] / (2 * np.count_nonzero(cells))
        maximum_error, n, caps_active = 0.0, 0, 0
        elapsed_vertex, elapsed_profile = [], []
        for fraction in config["budget_fractions"]:
            budget = int(round(cells.sum() * fraction))
            for method in METHODS:
                draws = allocation(cells, allocation_weights[method], budget, method, config["base_fraction_proportional"])
                realized = np.array([prefix[:reps, k] for prefix, k in zip(prefixes, draws.flat, strict=True)])
                observed = realized.T.reshape((reps, *cells.shape))
                lower, upper = hypergeometric_limits(cells, draws, observed, tail)
                for lower_case, upper_case in zip(lower, upper, strict=True):
                    start = perf_counter_ns()
                    vertex = vertex_endpoint(cells, lower_case, upper_case, scores)
                    elapsed_vertex.append(perf_counter_ns() - start)
                    start = perf_counter_ns()
                    profile, _, _ = projection_certificate(cells, lower_case, upper_case, scores)
                    elapsed_profile.append(perf_counter_ns() - start)
                    maximum_error = max(maximum_error, abs(vertex - profile))
                    caps_active += int(lower_case.sum() < 1 or upper_case.sum() > cells.sum() - 1)
                    n += 1
        if maximum_error > 1e-10:
            raise AssertionError(f"Vertex and profile bounds differ for NHANES {name}: {maximum_error}")
        row = {"panel": name, "joint_regions_checked": n, "case_total_cut_regions": caps_active,
               "maximum_absolute_difference": maximum_error,
               "vertex_median_microseconds": float(np.median(elapsed_vertex) / 1000),
               "profile_median_microseconds": float(np.median(elapsed_profile) / 1000)}
        timing.append(row)
        print(json.dumps(row), flush=True)
    return timing


def stratified_examples(config):
    scores_2 = np.array([0, 1])
    easy = np.array([[450, 50], [50, 450]])
    symmetric = np.full((2, 2), 250)
    example_2state = {}
    for name, cells, totals in (
        ("sign_fixed_by_proxy_totals", easy, [10, 490]),
        ("stopping_not_identified", symmetric, [50, 450]),
    ):
        lower = np.zeros_like(cells)
        upper = cells
        margins = np.column_stack((totals, totals))
        cases = sum(totals)
        unstratified = vertex_endpoint(cells, lower, upper, scores_2, case_total=cases)
        low = lower_endpoint_fixed_total(cells, lower, upper, scores_2, cases, margins)
        high = projection_certificate(cells, lower, upper, scores_2, margins)[0]
        example_2state[name] = {"case_total": cases, "cell_counts": cells.tolist(), "cases_given_proxy": totals,
                                "upper_with_overall_total": unstratified, "range_with_stratum_totals": [low, high]}
    assert example_2state["sign_fixed_by_proxy_totals"]["range_with_stratum_totals"][1] < 1e-10
    assert abs(example_2state["stopping_not_identified"]["range_with_stratum_totals"][1] - 0.2) < 1e-10

    cells, truth, dev_count, dev_positive = simulated_panel(config)
    scores = np.arange(len(cells))
    scores[[2, 3]] = scores[[3, 2]]
    totals = truth.sum(axis=0)
    case_total = int(totals.sum())
    margins = np.column_stack((totals, totals))
    budget = int(round(cells.sum() * 0.70))
    weights = weights_for_allocation(cells, dev_count, dev_positive, scores, config)
    draws = allocation(cells, weights["proportional"], budget, "proportional", config["base_fraction_proportional"])
    reps = 64
    prefixes = verification_orders(cells, truth, reps, np.random.default_rng(2611260703))
    realized = np.array([prefix[:, k] for prefix, k in zip(prefixes, draws.flat, strict=True)])
    lower, upper = hypergeometric_limits(
        cells, draws, realized.T.reshape((reps, *cells.shape)), config["alpha"] / (2 * np.count_nonzero(cells))
    )
    normal, aggregated, exact = [], [], []
    for lo, hi in zip(lower, upper, strict=True):
        if np.any(lo.sum(axis=0) > totals) or np.any(hi.sum(axis=0) < totals):
            continue
        normal.append(vertex_endpoint(cells, lo, hi, scores))
        aggregated.append(vertex_endpoint(cells, lo, hi, scores, case_total=case_total))
        exact.append(projection_certificate(cells, lo, hi, scores, margins)[0])
    normal, aggregated, exact = (np.asarray(x) for x in (normal, aggregated, exact))
    if np.any(exact > aggregated + 1e-10) or np.any(aggregated > normal + 1e-10):
        raise AssertionError("Adding an exact aggregate constraint enlarged the confidence region.")
    return {
        "2_state_exact_examples": example_2state,
        "partially_verified_simulation": {
            "nominal_replicates": reps, "feasible_replicates_with_known_margins": len(exact),
            "verification_budget": budget, "upper_median_no_totals": float(np.median(normal)),
            "upper_median_overall_total": float(np.median(aggregated)),
            "upper_median_stratum_totals": float(np.median(exact)),
            "stratum_totals_improve_beyond_known_overall_total": int((exact < aggregated - 1e-10).sum())
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sources" / "nhanes_2017_2018")
    args = parser.parse_args()
    config = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"nhanes_vertex_equivalence": benchmark_nhanes(config, args.source, reps=64),
              "stratum_totals_comparisons": stratified_examples(config),
              "integer_enumeration": check_small_integer_tables()}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["stratum_totals_comparisons"]), flush=True)
