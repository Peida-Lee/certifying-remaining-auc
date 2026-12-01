"""Exact AUC headroom projection with a known ordinary-data table."""

from decimal import ROUND_CEILING, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from math import ceil, comb, floor, isqrt

import numpy as np
from scipy.stats import hypergeom

from clean_bounds import ROUNDING_ALLOWANCE, comparison_sign, score_array, signed_counts, stopping_cutoff


@lru_cache(maxsize=2048)
def number_of_samples(population, draws):
    return comb(population, draws)


def exact_tail_below(population, draws, observed, successes, tail_ratio, upper):
    """Compare an inclusive finite-population tail to its threshold in integers."""
    if draws > population - draws:
        draws = population - draws
        observed = successes - observed
        upper = not upper
    first = max(0, draws - (population - successes))
    last = min(draws, successes)
    split = min(last + 1, max(first, observed + int(not upper)))
    denominator = number_of_samples(population, draws)
    count_low = split - first
    count_high = last + 1 - split
    sum_high = count_high < count_low
    start, end = (split, last + 1) if sum_high else (first, split)
    numerator = 0
    if start < end:
        term = comb(successes, start) * comb(population - successes, draws - start)
        numerator = term
        for x in range(start, end - 1):
            term = term * (successes - x) * (draws - x) // (
                (x + 1) * (population - successes - draws + x + 1))
            numerator += term
    if sum_high != upper:
        numerator = denominator - numerator
    return numerator * tail_ratio[1] < denominator * tail_ratio[0]


@lru_cache(maxsize=65536)
def certified_hypergeometric_limit(population, draws, observed, proposed, tail_ratio, ascending):
    """Check both sides of a proposed integer limit and recover by exact search."""
    lo, hi = observed, population - (draws - observed)

    def rejected(successes):
        return exact_tail_below(population, draws, observed, successes, tail_ratio, upper=ascending)

    if lo <= proposed <= hi:
        neighbor = proposed - 1 if ascending else proposed + 1
        if (neighbor < lo or neighbor > hi or rejected(neighbor)) and not rejected(proposed):
            return proposed
    while lo < hi:
        if ascending:
            middle = lo + (hi - lo) // 2
            if rejected(middle):
                lo = middle + 1
            else:
                hi = middle
        else:
            middle = hi - (hi - lo) // 2
            if rejected(middle):
                hi = middle - 1
            else:
                lo = middle
    return lo


def conservative_count_limits(population, draws, observed, tail_ratio):
    """Invert the sample/complement Hoeffding bound by integer comparisons."""
    numerator, denominator = tail_ratio
    exponent = denominator.bit_length() - numerator.bit_length()
    exponent += int(numerator << exponent < denominator)
    # exp(-exponent) <= 2**(-exponent) <= tail. Accept all counts with a
    # deviation smaller than the resulting integer threshold.
    required = exponent * population**2 * min(draws, population - draws)
    allowed = isqrt((required - 1) // 2)
    count_center = observed * population
    lower = max(observed, -(-(count_center - allowed) // draws))
    upper = min(population - (draws - observed), (count_center + allowed) // draws)
    return lower, upper


def hypergeometric_limits(population, draws, observed, tail):
    """Certify exact tails for bounded sample sizes, with a conservative large-sample interval."""
    population, draws, observed = np.broadcast_arrays(
        signed_counts(population), signed_counts(draws), signed_counts(observed))
    if np.any(observed > draws) or np.any(draws > population):
        raise ValueError("Verification counts must satisfy observed <= draws <= population.")
    feasible_lower = observed.copy()
    feasible_upper = np.asarray(population - (draws - observed))
    if not 0 < tail < 1:
        raise ValueError("The one-sided verification error must lie in (0, 1).")
    tail = float(np.nextafter(tail, 0.0))
    if not tail:
        return feasible_lower, feasible_upper
    tail_ratio = tail.as_integer_ratio()
    partly_verified = (draws > 0) & (draws < population)
    smaller_sample = np.minimum(draws, population - draws)
    suitable = partly_verified & (smaller_sample <= 4096)
    regular = population <= 2**18

    def invert(ascending):
        lo, hi = feasible_lower.copy(), feasible_upper.copy()
        possible = suitable & ((observed > 0) if ascending else (observed < draws))
        active = possible & regular & (lo < hi)
        while np.any(active):
            lo_active, hi_active = lo[active], hi[active]
            count, sample, seen = population[active], draws[active], observed[active]
            if ascending:
                mid = lo_active + (hi_active - lo_active) // 2
                outside = hypergeom.sf(seen - 1, count, mid, sample) < tail
                lo[active] = np.where(outside, mid + 1, lo_active)
                hi[active] = np.where(outside, hi_active, mid)
            else:
                mid = hi_active - (hi_active - lo_active) // 2
                outside = hypergeom.cdf(seen, count, mid, sample) < tail
                lo[active] = np.where(outside, lo_active, mid)
                hi[active] = np.where(outside, mid - 1, hi_active)
            active = possible & regular & (lo < hi)
        result = lo if ascending else hi
        if np.any(possible):
            proposals = np.where(regular, result, -1)
            keys = np.column_stack((population[possible], draws[possible], observed[possible], proposals[possible]))
            unique, inverse = np.unique(keys, axis=0, return_inverse=True)
            exact = np.fromiter((certified_hypergeometric_limit(*map(int, key), tail_ratio, ascending)
                                 for key in unique), dtype=np.int64, count=len(unique))
            result[possible] = exact[inverse]
        return result

    lower, upper = invert(ascending=True), invert(ascending=False)
    large_sample = partly_verified & ~suitable
    if np.any(large_sample):
        keys = np.column_stack((population[large_sample], draws[large_sample], observed[large_sample]))
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        limits = np.asarray([conservative_count_limits(*map(int, row), tail_ratio) for row in unique])
        lower[large_sample], upper[large_sample] = limits[inverse].T
    return lower, upper


def compatible_orders(lower, upper, state_mass):
    """Orders consistent with all pairwise signs fixed by the cell boxes."""
    return orders_for_constraints(rank_prerequisites(lower, upper, state_mass))


def rank_prerequisites(lower, upper, state_mass):
    """States that must precede each state in every compatible order."""
    state_lower, state_upper = lower.sum(axis=1), upper.sum(axis=1)
    if state_mass.dtype.kind in "iuO":
        fixed = state_lower[:, None] * state_mass > state_mass[:, None] * state_upper
    else:
        eta_lower = np.divide(state_lower, state_mass, out=np.zeros_like(state_mass), where=state_mass > 0)
        eta_upper = np.divide(state_upper, state_mass, out=np.ones_like(state_mass), where=state_mass > 0)
        fixed = eta_lower[:, None] > eta_upper[None, :] + ROUNDING_ALLOWANCE
    return tuple(sum(1 << int(low) for low in np.flatnonzero(row)) for row in fixed)


@lru_cache(maxsize=128)
def orders_for_constraints(before):
    """Enumerate linear orders once for each recurring set of posterior restrictions."""
    full = (1 << len(before)) - 1
    ranking = np.empty(len(before), dtype=np.int8)
    ordered = []

    def extend(used, position):
        if used == full:
            ordered.append(ranking.copy())
            return
        for state, requirements in enumerate(before):
            bit = 1 << state
            if not (used & bit) and (used & requirements) == requirements:
                ranking[state] = position
                extend(used | bit, position + 1)

    extend(0, 0)
    result = np.asarray(ordered)
    result.setflags(write=False)
    return result


def doubled_ranking_coefficients(orders, state_sizes):
    """Coefficients before division by two, in the same units as state_sizes."""
    return comparison_sign(orders[:, :, None], orders[:, None, :]) @ state_sizes


def ranking_coefficients(orders, state_mass):
    """AUC minus one half is positive mass dot coefficient over prevalence variance."""
    return 0.5 * doubled_ranking_coefficients(orders, state_mass)


@lru_cache(maxsize=64)
def compatible_count_coefficients(prerequisites, totals):
    """Reuse the integer coefficients when repeats have the same registry and edges."""
    dtype = np.int64 if sum(totals) <= 2**30 else object
    coefficients = doubled_ranking_coefficients(orders_for_constraints(prerequisites),
                                                np.asarray(totals, dtype=dtype))
    coefficients.setflags(write=False)
    return coefficients


def greedy_profile(coefficients, lower, upper, group_limits=None):
    """At each possible case total, maximize the count numerator by greedy filling."""
    order = np.argsort(-coefficients, axis=1, kind="stable")
    descending = np.take_along_axis(coefficients, order, axis=1)
    numerator_start = coefficients @ lower.sum(axis=1)
    minimum_cases = 0
    optional = np.zeros_like(descending)
    for group in range(lower.shape[1]):
        floor = lower[:, group].sum()
        capacity = (upper[:, group] - lower[:, group])[order]
        used_before = np.cumsum(capacity, axis=1) - capacity
        minimum = floor
        maximum = upper[:, group].sum()
        if group_limits is not None:
            minimum = max(minimum, group_limits[group, 0])
            maximum = min(maximum, group_limits[group, 1])
        if maximum < minimum:
            raise ValueError("The group limits and cell limits have no common allocation.")
        forced = np.clip(minimum - floor - used_before, 0, capacity)
        allowed = np.clip(maximum - floor - used_before, 0, capacity)
        optional += allowed - forced
        numerator_start += (descending * forced).sum(axis=1)
        minimum_cases += minimum
    cumulative = np.cumsum(optional, axis=1)
    numerator = np.cumsum(optional * descending, axis=1)
    zero = np.zeros(len(order), dtype=coefficients.dtype)
    points = np.column_stack([zero, cumulative]) + minimum_cases
    values = np.column_stack([zero, numerator]) + numerator_start[:, None]
    return points, values, descending


def integer_ratio_upper(numerator, denominator, total):
    """Round a count ratio outward after exact integer reductions."""
    if total > 2**26:
        # Python integer division rounds the ratio itself to binary64.
        # Converting its two integer operands separately could lose bits.
        numerator = numerator.astype(object)
        denominator = denominator.astype(object)
    quotient = np.asarray(numerator / denominator, dtype=float)
    return np.nextafter(quotient, np.inf)


def exact_threshold(values, denominators, limit, total):
    """Compare integer ratios with a nonnegative rational decision limit."""
    if 2 * total**2 * limit.denominator > np.iinfo(np.int64).max:
        values = values.astype(object)
        denominators = denominators.astype(object)
    return np.all(values * limit.denominator <= denominators * limit.numerator)


def decision_threshold(stop_at):
    if stop_at is None:
        return None
    limit = Fraction(str(stop_at))
    if not 0 <= limit <= 1:
        raise ValueError("The headroom tolerance must be between zero and one.")
    return limit


def count_profile_maximum(coefficients, lower, upper, total, group_limits=None, signed=False, *,
                          case_range=None, stop_at=None):
    """Maximize rank contrasts over integer completions containing both classes."""
    case_minimum, case_maximum = (1, total - 1) if case_range is None else case_range
    if case_minimum > case_maximum:
        empty = np.full(len(coefficients), -np.inf)
        return empty if stop_at is None else (empty, False)
    points, numerators, slopes = greedy_profile(coefficients, lower, upper, group_limits)
    left = np.maximum(case_minimum, points[:, :-1])
    right = np.minimum(case_maximum, points[:, 1:])
    allowable = right >= left
    left_numerator = numerators[:, :-1] + slopes * (left - points[:, :-1])
    right_numerator = numerators[:, 1:] + slopes * (right - points[:, 1:])

    left_denominator = np.where(allowable, 2 * left * (total - left), 1)
    right_denominator = np.where(allowable, 2 * right * (total - right), 1)
    best = np.maximum(integer_ratio_upper(left_numerator, left_denominator, total),
                      integer_ratio_upper(right_numerator, right_denominator, total))
    best = np.where(allowable, best, -np.inf)
    if signed:
        interior = (left < right) & (left_numerator < 0) & (right_numerator < 0)
        for row, piece in zip(*np.nonzero(interior), strict=True):
            lo, hi = int(left[row, piece]), int(right[row, piece])
            slope = int(slopes[row, piece])
            intercept = int(left_numerator[row, piece]) - slope * lo
            # For negative numerators the sign test for successive ratios decreases.
            while lo < hi:
                trial = (lo + hi) // 2
                difference = slope * trial * (trial + 1) + intercept * (2 * trial + 1 - total)
                if difference > 0:
                    lo = trial + 1
                else:
                    hi = trial
            extremum = (intercept + slope * lo) / (2 * lo * (total - lo))
            best[row, piece] = max(best[row, piece], np.nextafter(extremum, np.inf))
    upper = np.max(best, axis=1)
    if stop_at is None:
        return upper
    top = upper.max()
    if not np.isfinite(top):
        return upper, False
    cutoff = stopping_cutoff(stop_at)
    if top <= cutoff:
        return upper, True
    # The raw top is one float above the nearest-rounded ratio, so its
    # second predecessor is a lower enclosure. Only ambiguous cases need
    # cross multiplication, including equality at the cutoff.
    if np.nextafter(np.nextafter(top, -np.inf), -np.inf) > cutoff:
        return upper, False
    # Nonnegative tolerances reduce to the endpoint tests even for signed
    # profiles, since each segment has an affine numerator and a concave denominator.
    passes = exact_threshold(
        left_numerator[allowable], left_denominator[allowable], stop_at, total
    ) and exact_threshold(right_numerator[allowable], right_denominator[allowable], stop_at, total)
    return upper, bool(passes)


def count_inputs(cell_counts, lower_counts, upper_counts, group_limits=None):
    """Convert registry intervals to counts and keep their products representable."""
    ordinary_counts = np.asarray(cell_counts)
    if ordinary_counts.dtype.kind != "O":
        ordinary_counts = signed_counts(ordinary_counts)
    total = sum(map(int, ordinary_counts.flat))
    dtype = np.int64 if total <= 2**30 else object

    def integers(array):
        if dtype is object:
            return np.fromiter(map(int, array.flat), object, count=array.size).reshape(array.shape)
        return array.astype(dtype)

    def integer_limit(value, rounding):
        array = np.asarray(value)
        if array.dtype.kind == "f":
            array = rounding(array)
        return integers(array)

    cells = integers(ordinary_counts)
    lower = integer_limit(lower_counts, np.ceil)
    upper = integer_limit(upper_counts, np.floor)
    limits = None
    if group_limits is not None:
        minimum, maximum = np.asarray(group_limits).T
        limits = np.column_stack((integer_limit(minimum, np.ceil), integer_limit(maximum, np.floor)))
    return total, cells, lower, upper, limits


def feasible_case_range(lower, upper, total, group_limits=None, case_limits=None):
    """Intersect the cell box, optional totals, and the two-class count range."""
    if total < 2 or np.any(lower > upper):
        return 1, 0
    if group_limits is None:
        minimum, maximum = int(lower.sum()), int(upper.sum())
    else:
        floor_by_group = np.maximum(lower.sum(axis=0), group_limits[:, 0])
        cap_by_group = np.minimum(upper.sum(axis=0), group_limits[:, 1])
        if np.any(floor_by_group > cap_by_group):
            return 1, 0
        minimum, maximum = int(floor_by_group.sum()), int(cap_by_group.sum())
    minimum, maximum = max(1, minimum), min(total - 1, maximum)
    if case_limits is not None:
        case_minimum, case_maximum = case_limits
        minimum = max(minimum, ceil(case_minimum))
        maximum = min(maximum, floor(case_maximum))
    return minimum, maximum


def projection_certificate(cell_counts, lower_counts, upper_counts, scores, group_limits=None, split=False, *,
                           case_limits=None, stop_at=None):
    """Project the shared region and append an exact decision if stop_at is supplied."""
    limit = decision_threshold(stop_at)
    total, cells, lower, upper, limits = count_inputs(cell_counts, lower_counts, upper_counts, group_limits)
    case_range = feasible_case_range(lower, upper, total, limits, case_limits)
    empty = (1.0, 1.0, 0)
    if case_range[0] > case_range[1]:
        return empty if limit is None else (*empty, False)
    state_sizes = cells.sum(axis=1)
    oracle = compatible_count_coefficients(rank_prerequisites(lower, upper, state_sizes),
                                           tuple(map(int, state_sizes)))
    frozen = doubled_ranking_coefficients(score_array(scores)[None, :], state_sizes)[0]
    profile = count_profile_maximum(oracle - frozen, lower, upper, total, limits, case_range=case_range, stop_at=limit)
    endpoints, can_stop = (profile, False) if limit is None else profile
    endpoint = endpoints.max()
    if not np.isfinite(endpoint):
        return empty if limit is None else (*empty, False)

    separated = np.nan
    if split:
        oracle_upper = count_profile_maximum(oracle, lower, upper, total, limits, case_range=case_range).max()
        negative_model = count_profile_maximum(
            -frozen[None, :], lower, upper, total, limits, signed=True, case_range=case_range)[0]
        separated = float(np.clip(oracle_upper + negative_model + ROUNDING_ALLOWANCE, 0, 1))
    result = (float(np.clip(endpoint + ROUNDING_ALLOWANCE, 0, 1)), separated, len(oracle))
    return result if limit is None else (*result, can_stop)


def registry_contrast_bounds(cell_counts, lower_counts, upper_counts, scores, challengers, *,
                             group_limits=None, case_limits=None):
    """Project the same reference region onto each fixed challenger-minus-model contrast."""
    total, cells, lower, upper, limits = count_inputs(cell_counts, lower_counts, upper_counts, group_limits)
    case_range = feasible_case_range(lower, upper, total, limits, case_limits)
    if case_range[0] > case_range[1]:
        return np.full(len(challengers), -1.0), np.ones(len(challengers))
    if len(challengers) == 0:
        return np.empty(0), np.empty(0)
    state_sizes = cells.sum(axis=1)
    coefficients = np.concatenate([
        doubled_ranking_coefficients(score_array(score)[None, :], state_sizes)
        for score in (scores, *challengers)
    ])
    contrasts = coefficients[1:] - coefficients[0]
    above, below = np.split(count_profile_maximum(
        np.vstack((contrasts, -contrasts)), lower, upper, total, limits, signed=True, case_range=case_range), 2)
    upper_gain = np.where(np.isfinite(above), np.minimum(1, above + ROUNDING_ALLOWANCE), 1)
    lower_gain = np.where(np.isfinite(below), np.maximum(-1, -below - ROUNDING_ALLOWANCE), -1)
    return lower_gain, upper_gain


@lru_cache(maxsize=64)
def half_log_inverse_upper(tail):
    """A binary64 upper enclosure of one half the negative log error level."""
    if not 0 < tail < 1:
        raise ValueError("The contrast error level must lie in (0, 1).")
    audited_tail = np.nextafter(float(tail), 0.0)
    if audited_tail == 0:
        return np.inf
    with localcontext() as context:
        context.prec = 72
        # Decimal.ln is correctly rounded to nearest. Enlarge its negation
        # by one decimal unit and round the following division upward.
        full = context.next_plus(-Decimal.from_float(float(audited_tail)).ln())
        context.rounding = ROUND_CEILING
        half = full / 2
    return np.nextafter(float(half), np.inf)


def sum_cells_upper(terms):
    """Enclose the sum of signed binary64 cell values from above."""
    total = np.zeros(len(terms))
    for cell in terms.reshape(len(terms), -1).T:
        total = np.nextafter(total + cell, np.inf)
    return total


def hybrid_certificate(cell_counts, lower_counts, upper_counts, draws, verified, scores, tail, *,
                       group_limits=None, case_limits=None, stop_at=None):
    """Intersect the two upper bounds, optionally returning the closed-threshold decision."""
    limit = decision_threshold(stop_at)
    total, cells, lower, upper, limits = count_inputs(cell_counts, lower_counts, upper_counts, group_limits)
    min_cases, max_cases = feasible_case_range(lower, upper, total, limits, case_limits)
    if min_cases > max_cases:
        return 1.0 if limit is None else (1.0, False)
    state_sizes = cells.sum(axis=1)
    oracle = compatible_count_coefficients(rank_prerequisites(lower, upper, state_sizes),
                                           tuple(map(int, state_sizes)))
    frozen = doubled_ranking_coefficients(score_array(scores)[None, :], state_sizes)[0]
    contrasts = oracle - frozen
    profile = count_profile_maximum(
        contrasts, lower, upper, total, limits, case_range=(min_cases, max_cases), stop_at=limit)
    endpoints, can_stop = (profile, False) if limit is None else profile
    projected = endpoints.max()
    if not np.isfinite(projected):
        return 1.0 if limit is None else (1.0, False)
    draws = signed_counts(draws).astype(cells.dtype, copy=False)
    verified = signed_counts(verified).astype(cells.dtype, copy=False)
    if np.any(verified > draws) or np.any(draws > cells):
        raise ValueError("Verification counts must satisfy observed <= draws <= population.")
    log_scale = half_log_inverse_upper(tail)
    if np.array_equal(lower, upper) or total > 2**26 or not np.isfinite(log_scale):
        upper_bound = float(np.clip(projected + ROUNDING_ALLOWANCE, 0, 1))
        return upper_bound if limit is None else (upper_bound, can_stop)

    # Count products up to 2*N**2 are exactly representable on this branch.
    weights = (contrasts[:, :, None] * cells).astype(float)
    # Both class representations give the same center. The smaller class
    # representation avoids cancellation of nearly equal large terms.
    if min_cases + max_cases > total:
        verified = draws - verified
        weights = -weights
    scale = np.maximum(draws, 1)
    rate = verified / scale
    low_rate = np.maximum(0, np.nextafter(rate, -np.inf))
    high_rate = np.minimum(1, np.nextafter(rate, np.inf))
    observed = np.nextafter(weights * np.where(weights < 0, low_rate, high_rate), np.inf)
    center = sum_cells_upper(np.where(draws > 0, observed, np.maximum(weights, 0)))
    correction = np.nextafter(np.minimum(1 / scale, (cells - draws) / scale**2), np.inf)
    correction[(draws == 0) | (draws == cells)] = 0
    proxy_terms = np.nextafter(np.nextafter(weights * weights, np.inf) * correction, np.inf)
    proxy = sum_cells_upper(proxy_terms)
    margin = np.nextafter(np.sqrt(np.nextafter(log_scale * proxy, np.inf)), np.inf)
    numerator = max(0, np.nextafter(center + margin, np.inf).max())
    denominator = 2 * min(m * (total - m) for m in (min_cases, max_cases))
    contrast_bound = np.nextafter(numerator / denominator, np.inf)
    upper_bound = float(np.clip(min(projected, contrast_bound) + ROUNDING_ALLOWANCE, 0, 1))
    return upper_bound if limit is None else (upper_bound, can_stop or upper_bound <= stopping_cutoff(limit))


def validate_small_cases():
    """Check exact limits, integer sharpness, and tie handling by exhaustive enumeration."""
    from itertools import product
    from clean_bounds import auc_gap

    maximum_error = 0.0
    lower_coverage = 1.0
    for population in range(2, 14):
        for draws in range(population + 1):
            x = np.arange(draws + 1)
            lower, upper = hypergeometric_limits(population, draws, x, 0.025)
            for successes in range(population + 1):
                covered = (lower <= successes) & (successes <= upper)
                chance = hypergeom.pmf(x, population, successes, draws)
                lower_coverage = min(lower_coverage, chance[covered].sum())
    if lower_coverage < 0.95 - ROUNDING_ALLOWANCE:
        raise AssertionError(f"Hypergeometric tail inversion undercovered: {lower_coverage}")

    generator = np.random.default_rng(261121412)
    for iteration in range(75):
        counts = generator.integers(0, 5, size=(3, 2))
        lower = generator.integers(0, counts + 1)
        upper = generator.integers(lower, counts + 1)
        scores = generator.integers(0, 3, size=3)
        group_limits = np.column_stack((lower.sum(axis=0), upper.sum(axis=0)))
        if iteration % 2:
            allowed_at = generator.integers(group_limits[:, 0], group_limits[:, 1] + 1)
            group_limits = np.column_stack((allowed_at, allowed_at))
        values = []
        optimum = []
        frozen = []
        fixed_gains = []
        challengers = np.stack((np.arange(len(scores)), np.arange(len(scores))[::-1]))
        ranges = [range(a, b + 1) for a, b in zip(lower.ravel(), upper.ravel())]
        for grid in product(*ranges):
            table = np.array(grid).reshape(counts.shape)
            margins = table.sum(axis=0)
            if np.any(margins < group_limits[:, 0]) or np.any(margins > group_limits[:, 1]):
                continue
            cases = table.sum(axis=1)
            controls = counts.sum(axis=1) - cases
            if not cases.sum() or not controls.sum():
                continue
            a, f, delta = auc_gap(cases / cases.sum(), controls / controls.sum(), scores)
            values.append(delta)
            optimum.append(a)
            frozen.append(f)
            fixed_gains.append([auc_gap(cases / cases.sum(), controls / controls.sum(), g)[1] - f
                                for g in challengers])
        if not values:
            continue
        bound, split, _ = projection_certificate(counts, lower, upper, scores, group_limits, split=True)
        error = abs(bound - max(values))
        maximum_error = max(maximum_error, error)
        if error > 1e-9 or abs(split - (max(optimum) - min(frozen))) > 1e-9:
            raise AssertionError(f"Integer enumeration disagreement on iteration {iteration}")
        if not iteration % 2:
            lo_gain, hi_gain = registry_contrast_bounds(counts, lower, upper, scores, challengers)
            if (np.max(np.abs(lo_gain - np.min(fixed_gains, axis=0))) > 1e-9
                    or np.max(np.abs(hi_gain - np.max(fixed_gains, axis=0))) > 1e-9):
                raise AssertionError(f"Signed integer projection disagreement on iteration {iteration}")
    return {"minimum_exact_coverage_in_small_checks": lower_coverage,
            "maximum_projection_error": maximum_error}


def validate_rare_class():
    """Check a one-person minority and a gain just above the stopping threshold."""
    from fractions import Fraction

    rows = []
    for majority in (9_999, 1_000_044_599, 1_000_000_000_099):
        crossed = majority // 100 + 1
        exact = Fraction(crossed, majority)
        counts = np.array([[crossed], [majority + 1 - crossed]], dtype=np.int64)
        majority_counts = counts.copy()
        majority_counts[1, 0] -= 1
        for positive_minority in (False, True):
            cases = counts - majority_counts if positive_minority else majority_counts
            scores = np.array([1, 0] if positive_minority else [0, 1], dtype=np.uint8)
            challenger = scores[::-1][None, :]
            direct, divided, _ = projection_certificate(counts, cases, cases, scores, split=True)
            hybrid = hybrid_certificate(counts, cases, cases, counts, cases, scores, 0.025)
            lower_gain, upper_gain = registry_contrast_bounds(counts, cases, cases, scores, challenger)
            if (min(direct, divided, hybrid, upper_gain[0]) < exact or lower_gain[0] > exact
                    or max(direct, divided, hybrid, upper_gain[0]) - float(exact) > 1e-11):
                raise AssertionError(f"Rare-class projection failed at N={majority + 1}: {positive_minority}")
            draws = counts - 1
            # The unverified record in the larger state can be the unique minority.
            partial_hybrids = []
            for unseen_minority in (False, True):
                unrevealed = np.array([[1], [int(not unseen_minority)]])
                measured = cases - (1 - unrevealed if positive_minority else unrevealed)
                high = measured + counts - draws
                partial = hybrid_certificate(counts, measured, high, draws, measured, scores, 0.025)
                if partial < exact:
                    raise AssertionError(f"Rare-class hybrid failed after masking: N={majority + 1}")
                partial_hybrids.append(partial)
            rows.append({
                "registry_size": majority + 1,
                "minority_class": "case" if positive_minority else "control",
                "true_gap_fraction": str(exact),
                "direct_upper": direct,
                "split_upper": divided,
                "hybrid_upper": hybrid,
                "challenger_interval": [float(lower_gain[0]), float(upper_gain[0])],
                "partial_mask_hybrid_upper": partial_hybrids,
            })
    return rows


if __name__ == "__main__":
    import json

    print(json.dumps({**validate_small_cases(), "rare_class_projection": validate_rare_class()}, indent=2))
