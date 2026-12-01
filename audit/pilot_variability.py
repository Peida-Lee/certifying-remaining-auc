"""Evaluate variation across independent pilots in the frozen threshold registry."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from exact_stop_audit import exact_headroom
from registry import hybrid_certificate, hypergeometric_limits
from verification_study import ROOT, allocation, simulated_panel, verification_orders, weights_for_allocation


PROTOCOL = Path(__file__).with_name("pilot_variability_protocol.json")


def evaluate_quota(cells, draws, prefixes, scores, alpha, gain, tolerance):
    verified = np.array([prefix[:, n] for prefix, n in zip(prefixes, draws.flat, strict=True)])
    verified = verified.T.reshape((-1, *cells.shape))
    tail = alpha / (4 * np.count_nonzero(cells))
    lower, upper = hypergeometric_limits(cells, draws, verified, tail)
    results = [hybrid_certificate(cells, lo, hi, draws, observed, scores, alpha / 2, stop_at=tolerance)
               for lo, hi, observed in zip(lower, upper, verified, strict=True)]
    bounds, stops = zip(*results, strict=True)
    covered = sum(Fraction(bound) >= gain for bound in bounds)
    return np.asarray(stops), covered


def summarize_method(stops, pilot_weights, path_weights, covered, focuses):
    rate = stops.mean(axis=1)
    bootstrapped = ((pilot_weights @ stops) * path_weights).sum(axis=1) / stops.size
    groups = {}
    for focus in dict.fromkeys(focuses):
        selected = np.array([target == focus for target in focuses], dtype=bool)
        groups[str(focus)] = {"target_states": list(focus), "pilots": int(selected.sum()),
                              "mean_stop_rate": float(rate[selected].mean())}
    percentiles = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
    return {
        "mean_stop_rate": float(rate.mean()),
        "pilot_percentiles": dict(zip(map(str, percentiles), np.quantile(rate, percentiles).tolist(), strict=True)),
        "pilots_with_all_paths_stopping": int((rate == 1).sum()),
        "pilots_with_no_paths_stopping": int((rate == 0).sum()),
        "minimum_paths_covering_truth_by_pilot": int(min(covered)),
        "bootstrap_mean_95_percent": np.quantile(bootstrapped, [0.025, 0.975]).tolist(),
        "by_target_states": list(groups.values()),
        "stops_by_pilot": stops.sum(axis=1).tolist(),
    }


def study(reference, config, design):
    worlds = reference["truth"]
    recorded = worlds["above_threshold"]
    cells = np.asarray(recorded["ordinary_cells"])
    scores = np.asarray(recorded["frozen_scores"])
    repeats = config["paths_per_pilot"]
    assert repeats == reference["protocol"]["evaluation_repetitions"]
    verify_seed = reference["protocol"]["evaluation_seed"]
    tolerance = Fraction(str(reference["protocol"]["minimum_useful_gain"]))
    alpha = reference["protocol"]["confidence_error"]
    budget = round(cells.sum() * config["fixed_verification_budget_fraction"])
    total_pilots = config["independent_pilots"]
    seeds = np.random.SeedSequence(config["pilot_seed"]).spawn(total_pilots)
    quota_keys = {method: [] for method in config["methods"]}
    all_quotas = {}
    focus = []
    labels_per_pilot = recorded["development_size"]
    for seed in seeds:
        pilot_design = {**design, "simulated_development_seed": seed}
        population, _, pilot_cells, pilot_cases = simulated_panel(pilot_design)
        np.testing.assert_array_equal(population, cells)
        assert pilot_cells.sum() == labels_per_pilot
        weights = weights_for_allocation(cells, pilot_cells, pilot_cases, scores, design)
        focus.append(tuple((np.flatnonzero(weights["targeted_equal"].any(axis=1)) + 1).tolist()))
        for method in config["methods"]:
            draws = allocation(cells, weights[method], budget, method, design["base_fraction_proportional"])
            assert draws.sum() == budget
            key = tuple(draws.ravel().tolist())
            quota_keys[method].append(key)
            all_quotas.setdefault(key, draws)

    rng = np.random.default_rng(config["bootstrap_seed"])
    n_bootstrap = config["bootstrap_repetitions"]
    pilot_weights = rng.multinomial(total_pilots, np.full(total_pilots, 1 / total_pilots), n_bootstrap)
    path_weights = rng.multinomial(repeats, np.full(repeats, 1 / repeats), n_bootstrap)
    results = {}
    for name, world in worlds.items():
        np.testing.assert_array_equal(world["ordinary_cells"], cells)
        truth = np.asarray(world["latent_cell_counts"])
        gain = exact_headroom(cells, truth, scores.tolist())
        prefixes = verification_orders(cells, truth, repeats, np.random.default_rng(verify_seed))
        evaluated = {key: evaluate_quota(cells, draws, prefixes, scores, alpha, gain, tolerance)
                     for key, draws in all_quotas.items()}
        summaries = {}
        for method, keys in quota_keys.items():
            stops = np.array([evaluated[key][0] for key in keys], dtype=np.int64)
            covered = [evaluated[key][1] for key in keys]
            targets = focus if method != "proportional" else [()] * total_pilots
            summaries[method] = summarize_method(stops, pilot_weights, path_weights, covered, targets)
        results[name] = {"headroom": str(gain), "methods": summaries}
        print(f"{name}: {total_pilots} pilots, {len(all_quotas)} distinct quota vectors", flush=True)
    return {"protocol": config, "verification_labels": int(budget), "pilot_labels": int(labels_per_pilot),
            "unique_quota_counts": {method: len(set(keys)) for method, keys in quota_keys.items()},
            "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("threshold", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    design = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    result = study(json.loads(args.threshold.read_text(encoding="utf-8")), config, design)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
