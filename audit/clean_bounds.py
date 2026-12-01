"""Finite-state AUC headroom bounds for independent case and control samples."""

from itertools import permutations, product
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.stats import beta, hypergeom


ROUNDING_ALLOWANCE = 2e-12
MAX_NUMERIC_SAMPLE_SIZE = 2**53


def stopping_cutoff(tolerance):
    """Largest floating value at or below the specified decimal tolerance."""
    exact = Fraction(str(tolerance))
    nearest = float(exact)
    if Fraction(nearest) > exact:
        return np.nextafter(nearest, -np.inf)
    return nearest


def signed_counts(values):
    """Validate count inputs before additions, subtractions, or SciPy tail calls."""
    counts = np.asarray(values)
    if counts.dtype.kind == "f":
        if np.any(~np.isfinite(counts)) or np.any(counts >= 2**63) or np.any(counts != np.floor(counts)):
            raise ValueError("Counts must be finite integers in the signed 64-bit range.")
    elif counts.dtype.kind not in "biu" or (counts.dtype.kind == "u" and np.any(counts >= 2**63)):
        raise ValueError("Counts must be integers in the signed 64-bit range.")
    if counts.dtype.kind in "if" and np.any(counts < 0):
        raise ValueError("Counts must be nonnegative.")
    return counts.astype(np.int64, copy=False)


def score_array(values):
    """Keep score values distinct when a sequence mixes numeric dtypes."""
    if isinstance(values, np.ndarray) and values.dtype.kind != "O":
        return values
    array = np.asarray(values, dtype=object)

    def exact_scalar(value):
        value = value.item() if isinstance(value, np.generic) else value
        if isinstance(value, np.floating):
            # Extended Floats can remain NumPy scalars after item(). Their
            # mixed comparisons can round the other operand before comparing.
            return Fraction(*value.as_integer_ratio()) if np.isfinite(value) else float(value)
        return value

    items = map(exact_scalar, array.flat)
    return np.fromiter(items, dtype=object, count=array.size).reshape(array.shape)


def comparison_sign(left, right):
    """Compare scores without subtraction or a lossy common numeric dtype."""
    left, right = score_array(left), score_array(right)
    if left.dtype != right.dtype:
        left, right = score_array(left.astype(object)), score_array(right.astype(object))
    if left.dtype.kind in "Of" and (np.any(left != left) or np.any(right != right)):
        raise ValueError("Frozen scores must have a defined order.")
    return np.greater(left, right).astype(np.int8) - np.less(left, right).astype(np.int8)


def auc_gap(positive, negative, scores):
    """Population oracle and frozen AUC, with half credit for ties."""
    left, right = np.triu_indices(len(scores), 1)
    determinant = positive[left] * negative[right] - positive[right] * negative[left]
    scores = score_array(scores)
    signs = comparison_sign(scores[left], scores[right])
    oracle = 0.5 + 0.5 * np.abs(determinant).sum()
    frozen = 0.5 + 0.5 * (signs @ determinant)
    return float(oracle), float(frozen), float(max(0.0, oracle - frozen))


def binomial_limits(count, size, tail):
    """Two Clopper–Pearson limits, each using the specified tail budget."""
    count, size = np.broadcast_arrays(signed_counts(count), signed_counts(size))
    if np.any(count > size):
        raise ValueError("A binomial count cannot exceed its sample size.")
    lower = np.zeros_like(count, dtype=float)
    upper = np.ones_like(count, dtype=float)
    feasible = size <= MAX_NUMERIC_SAMPLE_SIZE
    have_lower = (count > 0) & feasible
    have_upper = (count < size) & feasible
    lower[have_lower] = beta.ppf(tail, count[have_lower], size[have_lower] - count[have_lower] + 1)
    upper[have_upper] = beta.isf(tail, count[have_upper] + 1, size[have_upper] - count[have_upper])
    return np.maximum(0, lower - ROUNDING_ALLOWANCE), np.minimum(1, upper + ROUNDING_ALLOWANCE)


def simplex_vertices(lower, upper):
    """Vertices of a box intersected with the probability simplex."""
    size = len(lower)
    corners = np.array(list(product((False, True), repeat=size - 1)))
    rows = []
    for free in range(size):
        fixed = np.delete(np.arange(size), free)
        fixed_value = np.where(corners, upper[fixed], lower[fixed])
        free_value = 1.0 - fixed_value.sum(axis=1)
        feasible = (free_value >= lower[free] - ROUNDING_ALLOWANCE) & (
            free_value <= upper[free] + ROUNDING_ALLOWANCE
        )
        block = np.empty((feasible.sum(), size))
        block[:, fixed] = fixed_value[feasible]
        block[:, free] = free_value[feasible]
        rows.append(block)
    return np.concatenate(rows)


def box_comparators(case, control, score_matrix, alpha=0.05):
    """Sharp projection onto a shared product of simultaneous cell intervals."""
    case, control = signed_counts(case), signed_counts(control)
    if len(score_matrix) == 0:
        return {name: np.empty(0) for name in ("split", "direct", "unit")}
    size = len(case)
    tail = alpha / (4 * size)
    p = simplex_vertices(*binomial_limits(case, sum(map(int, case)), tail))
    q = simplex_vertices(*binomial_limits(control, sum(map(int, control)), tail))
    if not len(p) or not len(q):
        return {name: np.ones(len(score_matrix)) for name in ("split", "direct", "unit")}

    left, right = np.triu_indices(size, 1)
    score_signs = np.stack([comparison_sign(scores[left], scores[right])
                            for scores in map(score_array, score_matrix)])
    oracle_part = np.zeros((len(p), len(q)))
    observed_part = np.zeros((len(score_matrix), len(p), len(q)))
    for i, j, signs in zip(left, right, score_signs.T):
        determinant = np.outer(p[:, i], q[:, j]) - np.outer(p[:, j], q[:, i])
        oracle_part += 0.5 * np.abs(determinant)
        for model_index, sign in enumerate(signs):
            observed_part[model_index] += 0.5 * sign * determinant

    minimum_frozen = 0.5 + observed_part.min(axis=(1, 2))
    result = {
        "split": 0.5 + oracle_part.max() - minimum_frozen,
        "direct": (oracle_part - observed_part).max(axis=(1, 2)),
        "unit": 1.0 - minimum_frozen,
    }
    return {name: np.clip(value + ROUNDING_ALLOWANCE, 0, 1) for name, value in result.items()}


@dataclass
class RankingFamily:
    """Strict orders, packed as decisions for the unordered state pairs."""

    size: int

    def __post_init__(self):
        if not 2 <= self.size <= 8:
            raise ValueError("This exhaustive implementation supports 2 to 8 states.")
        self.left, self.right = np.triu_indices(self.size, 1)
        rank_vectors = np.array(list(permutations(range(self.size))), dtype=np.int8)
        self.sign = comparison_sign(rank_vectors[:, self.left], rank_vectors[:, self.right])
        self.bits = 1 << np.arange(len(self.left), dtype=np.uint32)
        self.codes = (self.sign > 0) @ self.bits

    def candidates(self, case, control, order_alpha):
        case, control = signed_counts(case), signed_counts(control)
        if sum(map(int, case)) + sum(map(int, control)) > MAX_NUMERIC_SAMPLE_SIZE:
            return np.arange(len(self.sign))
        both_at_left = case[self.left] + control[self.left]
        case_in_pair = case[self.left] + case[self.right]
        pair_size = case_in_pair + control[self.left] + control[self.right]
        nonempty = pair_size > 0
        selected_count = case[self.left][nonempty]
        upper_tail = np.ones(len(pair_size))
        lower_tail = np.ones(len(pair_size))
        parameters = (pair_size[nonempty], both_at_left[nonempty], case_in_pair[nonempty])
        upper_tail[nonempty] = hypergeom.sf(selected_count - 1, *parameters)
        lower_tail[nonempty] = hypergeom.cdf(selected_count, *parameters)
        tail = order_alpha / (2 * len(self.left))
        positive = self.bits[upper_tail <= tail].sum(dtype=np.uint32)
        negative = self.bits[lower_tail <= tail].sum(dtype=np.uint32)
        compatible = ((self.codes & positive) == positive) & ((self.codes & negative) == 0)
        return np.flatnonzero(compatible)

    def kernels(self, candidates, scores):
        scores = score_array(scores)
        f_sign = comparison_sign(scores[self.left], scores[self.right])
        contrasts = 0.5 * (self.sign[candidates] - f_sign)
        kernels = np.zeros((len(candidates), self.size, self.size))
        kernels[:, self.left, self.right] = contrasts
        kernels[:, self.right, self.left] = -contrasts
        return kernels


def tv_radius(states, n, alpha):
    """All 2^K subsets with a one-sided Hoeffding bound."""
    return min(1.0, np.sqrt((states * np.log(2) - np.log(alpha)) / (2 * n)))


def empirical_bernstein(variance, value_range, n, alpha):
    log_factor = np.log(2 / alpha)
    return np.sqrt(2 * variance * log_factor / n) + 7 * value_range * log_factor / (3 * (n - 1))


def directional_bounds(kernels, p, q, size_p, size_q, radius_q, tail):
    """Bound each comparator using the two independent class samples."""
    row_mean = kernels @ q
    col_mean = np.einsum("i,rij->rj", p, kernels)
    estimate = col_mean @ q
    row_variance = ((row_mean - estimate[:, None]) ** 2) @ p
    col_variance = ((col_mean - estimate[:, None]) ** 2) @ q
    shift = np.ptp(kernels, axis=2).max(axis=1) * radius_q
    p_scale = size_p / (size_p - 1)
    q_scale = size_q / (size_q - 1)
    case_sd_upper = np.sqrt(p_scale) * (np.sqrt(row_variance) + shift)
    max_column_range = np.ptp(kernels, axis=1).max(axis=1)
    case_range_upper = np.minimum(max_column_range, np.ptp(row_mean, axis=1) + 2 * shift)
    margin_p = empirical_bernstein(case_sd_upper**2, case_range_upper, size_p, tail)
    margin_q = empirical_bernstein(q_scale * col_variance, np.ptp(col_mean, axis=1), size_q, tail)
    return estimate + margin_p + margin_q


def rank_comparators(case, control, score_matrix, family, alpha=0.05, order_cap=4096):
    """Order-filtered empirical Bernstein and unscreened paired Hoeffding bounds."""
    case, control = signed_counts(case), signed_counts(control)
    count_p, count_q = sum(map(int, case)), sum(map(int, control))
    if min(count_p, count_q) < 2:
        return {
            "rank": np.ones(len(score_matrix)),
            "hoeffding": np.ones(len(score_matrix)),
            "extensions": len(family.sign),
        }
    p, q = case / count_p, control / count_q
    candidates = family.candidates(case, control, alpha / 5)
    radius_p = tv_radius(family.size, count_p, alpha / 10)
    radius_q = tv_radius(family.size, count_q, alpha / 10)
    tail = 3 * alpha / 10
    rank = []
    hoeffding = []
    for scores in score_matrix:
        _, _, gap = auc_gap(p, q, scores)
        tv_upper = gap + 2 * (radius_p + radius_q - radius_p * radius_q)
        upper = tv_upper
        if 0 < len(candidates) <= order_cap:
            kernels = family.kernels(candidates, scores)
            if count_q >= count_p:
                per_rank = directional_bounds(kernels, p, q, count_p, count_q, radius_q, tail)
            else:
                per_rank = directional_bounds(
                    kernels.transpose(0, 2, 1), q, p, count_q, count_p, radius_p, tail
                )
            upper = min(upper, per_rank.max())
        rank.append(upper)
        hoeffding.append(gap + np.sqrt(2 * np.log(1 / alpha) / min(count_p, count_q)))

    return {
        "rank": np.clip(np.asarray(rank) + ROUNDING_ALLOWANCE, 0, 1),
        "hoeffding": np.clip(np.asarray(hoeffding) + ROUNDING_ALLOWANCE, 0, 1),
        "extensions": len(candidates),
    }
