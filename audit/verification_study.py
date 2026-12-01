"""Design-based verification experiments with a fixed finite registry."""

import argparse
import csv
import json
import os
from fractions import Fraction
from math import lcm
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from clean_bounds import (
    ROUNDING_ALLOWANCE, auc_gap, binomial_limits, comparison_sign, score_array, signed_counts, stopping_cutoff,
)
from registry import (
    compatible_orders,
    hypergeometric_limits,
    hybrid_certificate,
    projection_certificate,
    ranking_coefficients,
)


ROOT = Path(__file__).resolve().parent
METHODS = ("proportional", "equal", "neyman", "contrast")


def tabulate(state, proxy, reference, size):
    frame = np.zeros((size, 2), dtype=np.int64)
    confirmed = np.zeros((size, 2), dtype=np.int64)
    np.add.at(frame, (state, proxy), 1)
    np.add.at(confirmed, (state, proxy), reference)
    return frame, confirmed


def clinical_measurements(config, input_directory):
    def read(filename, columns):
        path = input_directory / (filename + ".xpt")
        data = pd.read_sas(path, format="xport", encoding="ISO-8859-1")
        return data[columns]

    ausc_systolic = ["BPXSY1", "BPXSY2", "BPXSY3"]
    ausc_diastolic = ["BPXDI1", "BPXDI2", "BPXDI3"]
    osci_systolic = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
    osci_diastolic = ["BPXODI1", "BPXODI2", "BPXODI3"]
    columns = [
        ("BPX_J", ["SEQN", *ausc_systolic, *ausc_diastolic]),
        ("BPXO_J", ["SEQN", *osci_systolic, *osci_diastolic]),
        ("DEMO_J", ["SEQN", "RIDAGEYR"]),
        ("DIQ_J", ["SEQN", "DIQ010"]),
        ("GHB_J", ["SEQN", "LBXGH"]),
    ]
    data = read(*columns[0])
    for specification in columns[1:]:
        data = data.merge(read(*specification), on="SEQN", validate="one_to_one")
    data = data.dropna()
    eligible = ((data["RIDAGEYR"] >= config["clinical_minimum_age"]) &
                data["DIQ010"].isin(config["clinical_retained_diq010_codes"]))
    data = data.loc[eligible].sort_values("SEQN")
    sets = np.random.default_rng(config["clinical_development_split_seed"]).permutation(len(data))
    training = sets[:int(config["clinical_development_fraction"] * len(data))]
    frame = sets[len(training):]
    proxy = data["DIQ010"].isin(config["clinical_positive_diq010_codes"]).to_numpy(dtype=np.int64)
    reference = (data["LBXGH"] >= config["clinical_reference_hba1c"]).to_numpy(dtype=np.int64)
    pressure = {
        "first_auscultatory": data[ausc_systolic[0]].to_numpy(),
        "mean_auscultatory": data[ausc_systolic].mean(axis=1).to_numpy(),
        "first_oscillometric": data[osci_systolic[0]].to_numpy(),
        "mean_oscillometric": data[osci_systolic].mean(axis=1).to_numpy(),
    }
    age_group = (data["RIDAGEYR"] >= config["clinical_age_threshold"]).to_numpy(dtype=np.int64)
    pressure_group = {
        name: np.searchsorted(config["clinical_systolic_thresholds"], reading, side="right")
        for name, reading in pressure.items()
    }
    return training, frame, proxy, reference, age_group, pressure_group


def clinical_panels(config, input_directory):
    training, frame, proxy, reference, age_group, pressure_group = clinical_measurements(config, input_directory)
    for name in config["clinical_panels"]:
        state = 3 * age_group + pressure_group[name]
        dev_count, dev_positive = tabulate(state[training], proxy[training], reference[training], 6)
        count, positive = tabulate(state[frame], proxy[frame], reference[frame], 6)
        scores = (dev_positive.sum(axis=1) + 0.5) / (dev_count.sum(axis=1) + 1)
        yield name, count, positive, scores, dev_count, dev_positive


def simulated_panel(config):
    risk = np.asarray(config["simulated_state_probabilities"])
    persons = config["simulated_persons_per_state"]
    sensitivity = config["simulated_proxy_sensitivity"]
    specificity = config["simulated_proxy_specificity"]
    true_positives = np.rint(persons * risk).astype(int)
    proxy_true_positives = np.rint(sensitivity * true_positives).astype(int)
    proxy_false_positives = np.rint((1 - specificity) * (persons - true_positives)).astype(int)
    positive = np.column_stack((true_positives - proxy_true_positives, proxy_true_positives))
    negative = np.column_stack((
        persons - true_positives - proxy_false_positives, proxy_false_positives
    ))
    count = positive + negative
    rng = np.random.default_rng(config["simulated_development_seed"])
    dev_per_state = config["simulated_development_per_state"]
    records = []
    for probability in risk:
        probs = [
            probability * (1 - sensitivity), probability * sensitivity,
            (1 - probability) * specificity, (1 - probability) * (1 - specificity),
        ]
        records.append(rng.multinomial(dev_per_state, probs))
    records = np.array(records)
    return count, positive, records[:, :2] + records[:, 2:], records[:, :2]


def proxy_target_mask(count, scores):
    """Target reversals or ties between the frozen order and registry proxy rates."""
    count = signed_counts(count)
    if sum(map(int, count.flat)) > 2**30:
        count = count.astype(object)
    sizes, proxy_positive = count.sum(axis=1), count[:, 1]
    first, second = np.triu_indices(len(sizes), k=1)
    proxy_order = proxy_positive[first] * sizes[second] - proxy_positive[second] * sizes[first]
    scores = score_array(scores)
    frozen_order = comparison_sign(scores[first], scores[second])
    selected = (sizes[first] > 0) & (sizes[second] > 0) & (proxy_order * frozen_order <= 0)
    target = np.zeros(len(sizes), dtype=bool)
    target[first[selected]] = True
    target[second[selected]] = True
    return np.broadcast_to(target[:, None], count.shape)


def weights_for_allocation(count, dev_count, dev_positive, scores, config):
    pilot_rate = (dev_positive + 0.5) / (dev_count + 1)
    neyman = count * np.sqrt(pilot_rate * (1 - pilot_rate))
    mass = count / count.sum()
    state_mass = mass.sum(axis=1)
    lower, upper = binomial_limits(dev_positive, dev_count, config["pilot_interval_tail"])
    candidates = compatible_orders(mass * lower, mass * upper, state_mass)
    frozen = ranking_coefficients(scores[None, :], state_mass)[0]
    differences = ranking_coefficients(candidates, state_mass) - frozen
    influence = np.max(np.abs(differences), axis=0)[:, None]
    contrast = influence * mass
    return {
        "proportional": count,
        "equal": np.ones_like(count),
        "broad_equal": np.ones_like(count),
        "neyman": neyman,
        "contrast": contrast,
        "targeted_equal": np.broadcast_to(influence > ROUNDING_ALLOWANCE, count.shape),
        "proxy_targeted_equal": proxy_target_mask(count, scores),
    }


def proportional_apportion(capacity, weight, budget):
    """Cap the continuous quotas and distribute fractional remainders once."""
    capacity = signed_counts(capacity)
    weight = np.asarray(weight)
    if weight.shape != capacity.shape:
        raise ValueError("Each verification cell needs one allocation weight.")
    caps = list(map(int, capacity.flat))
    remaining = int(signed_counts(budget).item())
    if remaining > sum(caps):
        raise ValueError("The verification budget exceeds total capacity.")
    weights = [Fraction(value) for value in weight.ravel().tolist()]
    if any(value < 0 for value in weights):
        raise ValueError("Verification weights must be nonnegative.")
    unit = lcm(*(value.denominator for value in weights))
    shares = [value.numerator * (unit // value.denominator) for value in weights]
    slots = [0] * len(caps)
    active = [i for i, cells in enumerate(caps) if cells]
    while remaining:
        prioritized = [i for i in active if shares[i] > 0]
        if not prioritized:
            prioritized = active
            for i in active:
                shares[i] = 1
        total = sum(shares[i] for i in prioritized)
        saturated = {i for i in prioritized if remaining * shares[i] >= caps[i] * total}
        if saturated:
            for i in saturated:
                slots[i] = caps[i]
                remaining -= caps[i]
            active = [i for i in active if i not in saturated]
            continue
        remainders = {}
        for i in prioritized:
            slots[i], remainders[i] = divmod(remaining * shares[i], total)
        extra = remaining - sum(slots[i] for i in prioritized)
        for i in sorted(prioritized, key=remainders.__getitem__, reverse=True)[:extra]:
            slots[i] += 1
        break
    return np.asarray(slots, dtype=np.int64).reshape(capacity.shape)


def allocation(capacity, weight, budget, comparison, base_fraction):
    if comparison not in ("contrast", "targeted_equal", "broad_equal", "proxy_targeted_equal"):
        return proportional_apportion(capacity, weight, budget)
    base = proportional_apportion(capacity, capacity, int(Fraction(str(base_fraction)) * int(budget)))
    # Continuous width minimization allocates in proportion to influence^(2/3).
    if not weight.sum():
        return proportional_apportion(capacity, capacity, budget)
    target_weight = weight ** (2 / 3) if comparison == "contrast" else weight
    return base + proportional_apportion(capacity - base, target_weight, budget - int(base.sum()))


def verification_orders(cell_totals, true_positives, repeats, rng):
    """Random order within each registry cell, giving common draws for budget comparisons."""
    prefix = []
    for total, positives in zip(cell_totals.flat, true_positives.flat):
        if total:
            ordering = np.argsort(rng.random((repeats, total)), axis=1)
            labels = np.cumsum(ordering < positives, axis=1, dtype=np.int64)
            prefix.append(np.pad(labels, ((0, 0), (1, 0))))
        else:
            prefix.append(np.zeros((repeats, 1), dtype=np.int64))
    return prefix


def summarize(config, stage, name, count, positive, scores, dev_count, dev_positive, coupled_group, methods=METHODS):
    case = positive.sum(axis=1)
    control = count.sum(axis=1) - case
    oracle, actual, gain = auc_gap(case / case.sum(), control / control.sum(), scores)
    oracle_truth = {
        "population_size": int(count.sum()), "true_positive": int(case.sum()),
        "development_size": int(dev_count.sum()), "frozen_auc": actual, "bayes_auc": oracle,
        "headroom": gain, "ordinary_cells": count.tolist(), "frozen_scores": scores.tolist(),
        "latent_cell_counts": positive.tolist()
    }
    rng = np.random.default_rng(config[stage + "_seed"] + coupled_group)
    repeats = config[stage + "_repetitions"]
    prefixes = verification_orders(count, positive, repeats, rng)
    weights = weights_for_allocation(count, dev_count, dev_positive, scores, config)
    tail = config["alpha"] / (2 * np.count_nonzero(count))
    tolerance = config["minimum_useful_gain"]
    metrics = []
    detail = {}
    for fraction in config["budget_fractions"]:
        budget = int(round(count.sum() * fraction))
        for method in methods:
            sample_size = allocation(count, weights[method], budget, method, config["base_fraction_proportional"])
            if sample_size.sum() != budget or np.any(sample_size > count):
                raise AssertionError("Verification allocation does not match its budget and capacities.")
            success = np.array([prefix[:, n] for prefix, n in zip(prefixes, sample_size.flat)])
            success = success.T.reshape((repeats, *count.shape))
            lower, upper = hypergeometric_limits(count, sample_size, success, tail)
            wider_lower, wider_upper = hypergeometric_limits(count, sample_size, success, tail / 2)
            projection_values = np.array([
                projection_certificate(count, lo, hi, scores, split=True, stop_at=tolerance)
                for lo, hi in zip(lower, upper)
            ])
            hybrid = np.asarray([
                hybrid_certificate(count, lo, hi, sample_size, measured, scores, config["alpha"] / 2,
                                   stop_at=tolerance)
                for lo, hi, measured in zip(wider_lower, wider_upper, success)
            ])
            values = np.column_stack((projection_values[:, :2], hybrid[:, 0], projection_values[:, 2]))
            decisions = (projection_values[:, 3].astype(bool),
                         values[:, 1] <= stopping_cutoff(tolerance), hybrid[:, 1].astype(bool))
            detail[f"{method}_{budget}"] = values
            detail[f"{method}_{budget}_stop"] = np.column_stack(decisions)
            for column, projection in enumerate(("direct", "split", "hybrid")):
                limit = values[:, column]
                stops = decisions[column]
                metrics.append({
                    "panel": name, "allocation": method, "projection": projection, "budget": budget,
                    "budget_fraction": fraction, "repeats": repeats,
                    "covered": int(np.count_nonzero(limit >= gain - 1e-10)),
                    "stop": int(stops.sum()), "false_stop": int(stops.sum()) if gain > config["minimum_useful_gain"] else 0,
                    "median": float(np.median(limit)), "mean": float(np.mean(limit)),
                    "q90": float(np.quantile(limit, 0.9)),
                    "median_orders": float(np.median(values[:, 3])),
                    "allocation_cells": sample_size.tolist()
                })
    return oracle_truth, metrics, detail


def main(arguments):
    config = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    location = arguments.location
    location.mkdir(parents=True, exist_ok=True)
    count, positive, development, dev_positive = simulated_panel(config)
    correct = np.arange(len(count))
    changed = correct.copy()
    changed[[2, 3]] = changed[[3, 2]]
    panels = [
        ("synthetic_frozen_order", count, positive, correct, development, dev_positive, 0),
        ("synthetic_swapped_order", count, positive, changed, development, dev_positive, 0),
    ]
    panels += [(*record, group) for group, record in enumerate(clinical_panels(config, arguments.source), 1)]
    truth = {}
    metrics = []
    for name, cells, labels, scores, dev_cells, dev_labels, group in panels:
        start = perf_counter()
        answer, rows, detail = summarize(
            config, arguments.stage, name, cells, labels, scores, dev_cells, dev_labels, group,
            methods=(*METHODS, "proxy_targeted_equal")
        )
        truth[name] = answer
        metrics.extend(rows)
        np.savez_compressed(location / (name + "_replicates.npz"), **detail)
        print(f"{name}: N={answer['population_size']}, gap={answer['headroom']:.6f}, "
              f"time={perf_counter() - start:.2f}s", flush=True)
    summary = {"truth": truth, "results": metrics}
    (location / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (location / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualification", "evaluation"))
    parser.add_argument("location", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sources" / "nhanes_2017_2018")
    main(parser.parse_args())
