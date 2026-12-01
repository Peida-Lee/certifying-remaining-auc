"""Compare verification policies at the same total reference-label budget."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from registry import hybrid_certificate, hypergeometric_limits
from verification_study import ROOT, allocation, proxy_target_mask, verification_orders, weights_for_allocation


def exact_reversed_gain(state_size, case):
    """Count only the pairs where posterior ordering reverses increasing scores."""
    n = list(map(int, state_size))
    c = list(map(int, case.sum(axis=1)))
    numerator = sum(max(0, c[i] * n[j] - c[j] * n[i])
                    for i in range(len(n)) for j in range(i + 1, len(n)))
    return Fraction(numerator, sum(c) * (sum(n) - sum(c)))


def fixed_worlds(panel, protocol):
    size = np.asarray(panel["state_size"], dtype=np.int64)
    cases = np.asarray(panel["base_cases"], dtype=np.int64)
    positive_proxy = np.rint(cases * protocol["proxy_sensitivity"]).astype(np.int64)
    negative_proxy = np.rint((size - cases) * (1 - protocol["proxy_specificity"])).astype(np.int64)
    positive = np.column_stack((cases - positive_proxy, positive_proxy))
    ordinary = positive + np.column_stack((size - cases - negative_proxy, negative_proxy))
    if "label_shifts" in panel:
        shifts = panel["label_shifts"]
    else:
        direction = np.asarray(panel["direction"])
        shifts = [step * direction for step in range(panel["max_step"] + 1)]
    candidate_worlds = []
    for step, shift in enumerate(shifts):
        labels = positive.copy()
        labels[:, panel["proxy_stratum"]] += shift
        if not np.array_equal(labels.sum(axis=0), positive.sum(axis=0)):
            raise ValueError("A label shift must preserve the proxy-stratum case totals.")
        if np.all(labels >= 0) and np.all(labels <= ordinary):
            candidate_worlds.append((step, exact_reversed_gain(size, labels), labels))

    worlds = {"null": candidate_worlds[0]}
    if worlds["null"][1] != 0:
        raise ValueError("The null audit score must have zero headroom.")
    cutoff = Fraction(protocol["tolerance"])
    for side in ("below", "above"):
        target = Fraction(protocol["target_gaps"][side])
        eligible = (w for w in candidate_worlds if (0 < w[1] < cutoff if side == "below" else w[1] > cutoff))
        worlds[side] = min(eligible, key=lambda w: (abs(w[1] - target), w[0]))
    return ordinary, positive, worlds


def generate_pilots(counts, positive, protocol, panel_index):
    step = protocol["pilot_per_state"]
    proxy_counts = np.rint(step * counts[:, 1] / counts.sum(axis=1)).astype(np.int64)
    dev_size = np.column_stack((step - proxy_counts, proxy_counts))
    rng = np.random.default_rng(protocol["pilot_seed"] + 100 * panel_index)
    probabilities = np.divide(positive, counts, out=np.zeros_like(counts, dtype=float), where=counts > 0)
    return dev_size, [rng.binomial(dev_size, probabilities) for _ in range(protocol["independent_pilots"])]


def evaluate_one_panel(name, panel, index, protocol, design):
    counts, baseline, worlds = fixed_worlds(panel, protocol)
    size = int(counts.sum())
    scores = np.arange(len(counts))
    dev_size, pilots = generate_pilots(counts, baseline, protocol, index)
    pilot_cost = int(dev_size.sum())
    planning_weights = [weights_for_allocation(counts, dev_size, pilot, scores, design) for pilot in pilots]
    alpha = protocol["alpha"]
    cell_tail = alpha / (4 * np.count_nonzero(counts))
    repeats = protocol["verification_paths_per_pilot"]
    tolerance = Fraction(protocol["tolerance"])
    ordinary_focus = proxy_target_mask(counts, scores)
    output_worlds = {}
    for world_name, (step, truth, labels) in worlds.items():
        all_rows = []
        prefixes = [
            verification_orders(counts, labels, repeats,
                                np.random.default_rng(protocol["verification_seed"] + 100 * index + j))
            for j in range(len(pilots))
        ]
        for fraction in protocol["total_budget_fractions"]:
            budget = round(size * fraction)
            bound_by_method = {}
            stop_by_method = {}
            methods = protocol["methods"]
            for method in methods:
                uses_pilot = not method.endswith("_full_budget")
                rule = method.removesuffix("_full_budget")
                if rule == "proportional_shared_pilot":
                    rule = "proportional"
                verification_cost = budget - pilot_cost if uses_pilot else budget
                all_draws, all_bounds, all_stops = [], [], []
                all_target_saturated = []
                for paths, weights in zip(prefixes, planning_weights, strict=True):
                    focus = weights["targeted_equal"] if uses_pilot else ordinary_focus
                    weight = weights[rule] if uses_pilot else (counts if rule == "proportional" else ordinary_focus)
                    draws = allocation(counts, weight, verification_cost, rule,
                                       design["base_fraction_proportional"])
                    if draws.sum() != verification_cost:
                        raise ValueError("The method did not exhaust the assigned verification budget.")
                    seen = np.array([prefix[:, need] for prefix, need in zip(paths, draws.flat, strict=True)])
                    seen = seen.T.reshape((repeats, *counts.shape))
                    lower, upper = hypergeometric_limits(counts, draws, seen, cell_tail)
                    values = [hybrid_certificate(counts, lo, hi, draws, x, scores, alpha / 2, stop_at=tolerance)
                              for lo, hi, x in zip(lower, upper, seen, strict=True)]
                    all_target_saturated.append(bool(np.any(focus) and np.all(draws[focus] == counts[focus])))
                    uppers, stops = zip(*values, strict=True)
                    all_bounds.extend(uppers)
                    all_stops.extend(stops)
                    all_draws.append(draws.tolist())
                bound_by_method[method] = np.asarray(all_bounds)
                stop = stop_by_method[method] = np.asarray(all_stops, dtype=bool)
                reference_stops = stop_by_method["proportional_full_budget"]
                all_rows.append({
                    "total_fraction": fraction, "total_labels": budget, "verification_labels": verification_cost,
                    "method": method, "trials": len(stop),
                    "covered": int(np.count_nonzero(bound_by_method[method] >= float(truth) - 1e-12)),
                    "stops": int(stop.sum()), "false_stops": int(stop.sum()) if truth > tolerance else 0,
                    "median_upper": float(np.median(bound_by_method[method])),
                    "mean_upper_minus_truth": float(np.mean(bound_by_method[method]) - float(truth)),
                    "paired_stops_only_this_method": int(np.count_nonzero(stop & ~reference_stops)),
                    "paired_stops_only_full_proportional": int(np.count_nonzero(reference_stops & ~stop)),
                    "verification_blocks_fully_verifying_target_cells": sum(all_target_saturated),
                    "verification_by_pilot": all_draws,
                })
        output_worlds[world_name] = {"step": step, "exact_gain": str(truth), "gain": float(truth),
                                     "label_shift": (labels - baseline).sum(axis=1).tolist(),
                                     "true_positive_cells": labels.tolist(), "results": all_rows}
        print(f"{name} {world_name}: gain={float(truth):.8f}", flush=True)
    return {"panel": name, "size": size, "pilot_labels": pilot_cost, "ordinary_cells": counts.tolist(),
            "pilots": [cases.tolist() for cases in pilots], "worlds": output_worlds}


def main(output, selected):
    protocol = json.loads((ROOT / "cost_confirmation_protocol.json").read_text(encoding="utf-8"))
    design = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    panels = {name: evaluate_one_panel(name, panel, i, protocol, design)
              for i, (name, panel) in enumerate(protocol["panels"].items())
              if selected is None or selected == name}
    if not panels:
        raise ValueError(f"Unknown study panel: {selected}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"protocol": protocol, "panels": panels}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel")
    args = parser.parse_args()
    main(args.output, args.panel)
