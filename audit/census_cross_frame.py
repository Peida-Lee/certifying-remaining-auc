"""Retrospective cross-frame evaluation of one frozen Census challenger."""

import argparse
import json
from fractions import Fraction
from math import fsum
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from replay_v749_frames import frozen_features, read_rows
from v749_masked_reveal import (
    Headroom,
    doubled_pair_counts,
    doubled_ranks,
    exact_linear_bounds,
    full_headroom,
    outward_interval,
)


MODEL = "sparse_relative_direction_pair_odds"
PRIOR_COUNT = 16
REVEAL_SEED = 2611261645


def fixed_features(source, rows, dictionary, weights):
    records = read_rows(source, set(rows))
    selected = np.flatnonzero(weights)
    features = frozen_features([records[row][:-1] for row in rows], dictionary)[:, selected]
    scores = np.array([fsum(weights[selected][person != 0]) for person in features])
    return np.packbits(features, axis=1), scores, records


def freeze_challenger(patterns, scores, labels):
    design = np.column_stack((np.ones(len(scores)), scores))

    def objective(parameters):
        logits = design @ parameters
        loss = np.logaddexp(0, logits).sum() - labels @ logits + 1e-6 * (parameters @ parameters)
        gradient = design.T @ (expit(logits) - labels) + 2e-6 * parameters
        return loss, gradient

    fitted = minimize(objective, np.array([0.0, 1.0]), jac=True, method="L-BFGS-B",
                      bounds=[(None, None), (0, None)])
    if not fitted.success:
        raise RuntimeError(f"Frozen baseline calibration failed: {fitted.message}")
    _, index, inverse = np.unique(patterns, axis=0, return_inverse=True, return_index=True)
    size = np.bincount(inverse)
    positive = np.bincount(inverse, weights=labels)
    prior = expit(fitted.x[0] + fitted.x[1] * scores[index])
    shrunk = (positive + PRIOR_COUNT * prior) / (size + PRIOR_COUNT)
    return fitted.x, {patterns[i].tobytes(): value for i, value in zip(index, shrunk, strict=True)}


def main(source, frozen, output):
    dictionary = json.loads((frozen / "frozen_dictionary.json").read_text(encoding="utf-8"))
    with np.load(frozen / "frozen_v749_weights_and_rows.npz") as archive:
        selected = archive["methods"].tolist().index(MODEL)
        weights = archive["coefficients"][selected, 0]
        train = archive["registered_controls"].tolist() + archive["registered_cases"].tolist()
        test = archive["disjoint_controls"].tolist() + archive["disjoint_cases"].tolist()
        positives = len(archive["disjoint_cases"])
    assert set(train).isdisjoint(test)
    train_patterns, train_scores, train_records = fixed_features(source, train, dictionary, weights)
    train_labels = np.array([train_records[row][-1] == "50000+." for row in train], dtype=np.int64)
    calibration, lookup = freeze_challenger(train_patterns, train_scores, train_labels)
    test_patterns, test_scores, test_records = fixed_features(source, test, dictionary, weights)
    prior = expit(calibration[0] + calibration[1] * test_scores)
    key = [row.tobytes() for row in test_patterns]
    challenged = np.array([lookup.get(k, fallback) for k, fallback in zip(key, prior, strict=True)])
    test_labels = np.array([test_records[row][-1] == "50000+." for row in test], dtype=np.int64)
    assert int(test_labels.sum()) == positives
    incumbent, improved = map(int, doubled_pair_counts(np.column_stack((test_scores, challenged)), test_labels))
    difference = doubled_ranks(challenged) - doubled_ranks(test_scores)
    denominator = 2 * positives * (len(test) - positives)
    exact_gain = Fraction(improved - incumbent, denominator)
    _, states = np.unique(test_patterns, axis=0, return_inverse=True)
    finite_oracle = full_headroom(Headroom(states, test_scores, positives), test_labels)
    order = np.random.default_rng(REVEAL_SEED).permutation(len(test))
    trajectory = {}
    for fraction in (0.50, 0.75, 0.90, 1.0):
        seen = order[:round(len(test) * fraction)]
        counts = exact_linear_bounds(difference, seen, test_labels[seen], positives)
        limits = outward_interval(counts, denominator)
        assert Fraction(limits[0]) <= exact_gain <= Fraction(limits[1])
        trajectory[str(fraction)] = {"verified": len(seen), "gain_interval": limits.tolist()}
    data = {"design": "Retrospective disjoint-frame evaluation within the public Census release.",
            "incumbent_model": MODEL, "fit": 0, "training_people": len(train), "audit_people": len(test),
            "prior_count": PRIOR_COUNT, "calibration": calibration.tolist(),
            "audit_people_with_seen_patterns": sum(k in lookup for k in key),
            "incumbent_auc": incumbent / denominator, "challenger_auc": improved / denominator,
            "challenger_gain": float(exact_gain), "challenger_gain_fraction": str(exact_gain),
            "finite_oracle": finite_oracle,
            "reveal_seed": REVEAL_SEED, "reveals": trajectory}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("census_archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frozen", type=Path, default=Path(__file__).with_name("v749_masked_reveal"))
    args = parser.parse_args()
    main(args.census_archive, args.frozen, args.output)
