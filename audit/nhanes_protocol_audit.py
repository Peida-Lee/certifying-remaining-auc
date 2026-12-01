"""Four matched measurement protocols and fixed-budget reference certificates."""

import argparse
import json
from pathlib import Path

from verification_study import ROOT, allocation, clinical_panels, summarize, verification_orders, weights_for_allocation

import numpy as np

from clean_bounds import auc_gap, stopping_cutoff
from registry import hypergeometric_limits, projection_certificate, registry_contrast_bounds


PANELS = ("first_auscultatory", "mean_auscultatory", "first_oscillometric", "mean_oscillometric")
METHODS = ("proportional", "broad_equal", "proxy_targeted_equal", "targeted_equal", "contrast")


def single_certificate(config, cells, positive, scores, development, dev_positive, seed):
    size = int(cells.sum())
    budget = round(size * 0.70)
    weights = weights_for_allocation(cells, development, dev_positive, scores, config)
    draws = allocation(cells, weights["targeted_equal"], budget, "targeted_equal", config["base_fraction_proportional"])
    orders = verification_orders(cells, positive, 1, np.random.default_rng(seed))
    verified = np.array([prefix[0, n] for prefix, n in zip(orders, draws.flat, strict=True)]).reshape(cells.shape)
    low, high = hypergeometric_limits(cells, draws, verified, config["alpha"] / (2 * np.count_nonzero(cells)))
    bound, _, _, can_stop = projection_certificate(cells, low, high, scores,
                                                   stop_at=config["minimum_useful_gain"])

    # Both challenges use subsets of the same recorded states and the development labels only.
    dev_size = development.sum(axis=1).reshape(2, 3)
    dev_case = dev_positive.sum(axis=1).reshape(2, 3)
    age = (dev_case.sum(axis=1) + 0.5) / (dev_size.sum(axis=1) + 1)
    systolic = (dev_case.sum(axis=0) + 0.5) / (dev_size.sum(axis=0) + 1)
    candidates = (np.repeat(age, 3), np.tile(systolic, 2))
    low_gain, high_gain = registry_contrast_bounds(cells, low, high, scores, candidates)

    cases = positive.sum(axis=1)
    controls = cells.sum(axis=1) - cases
    p, q = cases / cases.sum(), controls / controls.sum()
    oracle, frozen, truth = auc_gap(p, q, scores)
    candidate_auc = [auc_gap(p, q, g)[1] for g in candidates]
    decision = "undetermined"
    cutoff = stopping_cutoff(config["minimum_useful_gain"])
    if can_stop:
        decision = "stop"
    elif low_gain.max() > cutoff:
        decision = "frozen_challenger_exceeds_tolerance"
    return {
        "verification_seed": seed, "frame_n": size, "development_n": int(development.sum()),
        "verification_n": budget, "verified_positive": int(verified.sum()), "verified_cells": draws.tolist(),
        "frozen_scores": scores.tolist(), "upper": bound,
        "frozen_challengers": [
            {"name": name, "scores": score.tolist(), "lower": float(lo), "upper": float(hi),
             "full_frame_gain": auc - frozen}
            for name, score, lo, hi, auc in zip(("age_only", "systolic_only"), candidates,
                                               low_gain, high_gain, candidate_auc, strict=True)
        ],
        "shortlist_upper": float(high_gain.max()), "decision": decision,
        "full_frame": {"cases": int(cases.sum()), "frozen_auc": frozen, "oracle_auc": oracle, "gap": truth,
                       "headroom_covered": bool(bound >= truth - 1e-12)},
    }


def main(output, source):
    config = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    config["clinical_panels"] = PANELS
    config["budget_fractions"] = [0.70]
    results = {}
    for group, (name, cells, positives, scores, dev_count, dev_positives) in enumerate(clinical_panels(config, source), 1):
        _, rows, _ = summarize(config, "evaluation", name, cells, positives, scores, dev_count, dev_positives,
                               group, methods=METHODS)
        results[name] = {
            "certificate": single_certificate(config, cells, positives, scores, dev_count, dev_positives, 2611260329 + group),
            "repeated_masks": rows,
        }
        print(f"{name}: {results[name]['certificate']['decision']}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"confidence": 1 - config["alpha"], "tolerance": config["minimum_useful_gain"],
              "target": "Fixed NHANES 2017–2018 complete-case audit frame with held-out people.",
              "age_threshold": config["clinical_age_threshold"], "systolic_thresholds": config["clinical_systolic_thresholds"],
              "reference_threshold": config["clinical_reference_hba1c"], "panels": results}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sources" / "nhanes_2017_2018")
    args = parser.parse_args()
    main(args.output, args.source)
