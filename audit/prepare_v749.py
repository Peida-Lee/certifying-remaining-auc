"""Recover V749's frozen scorers and prepare two masked Census audit frames."""

import argparse
import hashlib
import json
import os
import sys
from math import fsum
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np


PROTOCOL = Path(__file__).with_name("v749_mask_protocol.json")
ROLE_TAG = "uncertainty_adjusted_sparse_pair_auc_v710_20261124"


def select_disjoint(registered, seed):
    from calibrate_census_case_mixture_v703 import training_member
    from register_census_unseen_rows_v707 import OLD_PREDICTOR_PREFIX, make_roles, old_row_ids

    calibration, evaluation, allocations, _ = make_roles()
    excluded = old_row_ids()[0]
    excluded.update(row for role in (calibration, evaluation, *allocations, registered)
                    for class_group in role for row in class_group)
    adult = 0
    eligible = [[], []]
    class_by_code = {b"- 50000.": 0, b"50000+.": 1}
    with training_member() as source:
        for index, row in enumerate(source):
            if not row.strip() or int(row.split(b",", 1)[0]) < 18:
                continue
            adult += 1
            if adult > OLD_PREDICTOR_PREFIX and index not in excluded:
                target = row.rsplit(b",", 1)[1].strip()
                eligible[class_by_code[target]].append(index)
    if len(eligible[0]) < 400 or len(eligible[1]) < 50:
        raise ValueError("The registered disjoint roles do not leave the specified class counts.")
    result = tuple(
        sorted(group, key=lambda i: hashlib.sha256((seed + str(i)).encode("ascii")).digest())[:size]
        for group, size in zip(eligible, (400, 50), strict=True)
    )
    assert not excluded.intersection(result[0] + result[1])
    return result, list(map(len, eligible)), len(excluded), OLD_PREDICTOR_PREFIX


def encode_disjoint(groups):
    from calibrate_census_case_mixture_v703 import encode, read_predictor_rows
    from run_finite_binary_magnitude_direction_v707 import read

    dictionary = read("reports/census_income_case_mixture_dictionary_v702_20261124.json")["candidates"]
    columns = sorted({entry[component]["source_index"] for entry in dictionary
                      for component in ("first_component", "second_component")})
    combined = groups[0] + groups[1]
    raw = read_predictor_rows(set(combined), columns)
    return (encode(np.array([raw[i] for i in combined]), columns, dictionary) > 0).astype(np.int8)


def save_frame(output, name, features, rows, models, protocol, seed):
    panel = output / name
    panel.mkdir(parents=True, exist_ok=True)
    patterns, inverse = np.unique(features, axis=0, return_inverse=True)
    patterns = patterns.astype(float)
    # Use the exact V712/V714 unique-pattern scoring path.
    score_cube = np.array([(patterns @ beta.T)[inverse] for beta in models.values()])
    supports = [np.flatnonzero(models[method][0]) for method in protocol["oracle_methods"]]
    states = []
    canonical_scores = []
    for method, support in zip(protocol["oracle_methods"], supports, strict=True):
        bits, state = np.unique(features[:, support], axis=0, return_inverse=True)
        weights = models[method][0, support]
        profile = np.array([fsum(weights[pattern != 0]) for pattern in bits])
        states.append(state)
        canonical_scores.append(profile[state])

    row_order = np.random.default_rng(seed).permutation(len(features))
    labels = np.r_[np.zeros(len(rows[0]), dtype=np.int8), np.ones(len(rows[1]), dtype=np.int8)]
    np.savez_compressed(
        panel / "frozen_frame.npz", scores=score_cube[:, row_order, :], methods=np.asarray(list(models)),
        states=np.asarray(states)[:, row_order], oracle_methods=np.asarray(protocol["oracle_methods"]),
        oracle_frozen_scores=np.asarray(canonical_scores)[:, row_order],
        positive_count=len(rows[1]),
    )
    np.savez_compressed(panel / "held_reference.npz", labels=labels[row_order])
    return {
        "cases": len(rows[1]), "controls": len(rows[0]), "fits": score_cube.shape[2],
        "row_role_sha256": hashlib.sha256(np.array(rows[0] + rows[1], dtype="<i8").tobytes()).hexdigest(),
        "support_columns_for_first_fit": dict(zip(protocol["oracle_methods"], [s.tolist() for s in supports])),
        "state_counts_for_first_fit": dict(zip(protocol["oracle_methods"], [int(s.max() + 1) for s in states])),
        "maximum_rounding_shift_for_headroom": {
            name: float(np.max(np.abs(canonical - score_cube[list(models).index(name), :, 0])))
            for name, canonical in zip(protocol["oracle_methods"], canonical_scores, strict=True)
        },
    }


def main(source, output):
    sys.path.insert(0, str((source / "code").resolve()))
    from audit_calibration_relative_signs_v714 import TAG as SIGN_TAG, reconstruct_signs
    from finite_binary_magnitude_direction_v707 import CountRules
    from reserve_local_performance_cores_v252 import reservation
    from register_census_final_unused_v710 import evaluation_roles
    from run_budgeted_auc_astra_followup_v712 import (
        EQUAL_RIDGE, PRIMARY as SCHUR, calibration_magnitudes, calibration_moments, top_pair_odds, weights,
    )
    from run_calibration_relative_direction_v714 import MARGINAL, PRIMARY as GRAPH, relative_score
    from run_finite_binary_magnitude_direction_v707 import load_census, read

    reservation(apply=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    registered, receipt = evaluation_roles()
    archived_role = read(f"reports/{ROLE_TAG}_roles.json")
    assert receipt == {key: val for key, val in archived_role.items() if key != "time_beijing"}
    centers, covariance, scale, counts, evaluation = load_census(evaluation_override=registered)
    fitted = weights(centers, CountRules(centers, covariance, scale), counts)
    calibration_check = read(f"reports/{SIGN_TAG}.json")
    n = calibration_check["calibration_rows_per_class"]
    signed_count, components, edges, _ = reconstruct_signs(centers, covariance, n)
    assert len(components) == 1 and edges == calibration_check["identified_relative_sign_pairs"]
    np.testing.assert_array_equal(np.abs(signed_count), calibration_magnitudes(centers, covariance, n))
    effect = signed_count / (2 * n)
    graph, _ = relative_score(centers, effect, counts[:2])
    marginal_mean, marginal_second, _ = calibration_moments(centers, counts[:2], np.abs(effect))
    models = {SCHUR: fitted[SCHUR], EQUAL_RIDGE: fitted[EQUAL_RIDGE], GRAPH: graph,
              MARGINAL: top_pair_odds(centers, marginal_mean, marginal_second)}
    assert all(np.max(np.count_nonzero(beta, axis=1)) <= 16 for beta in models.values())
    disjoint, remaining, excluded, prefix = select_disjoint(registered, protocol["disjoint_salt"])
    actual = encode_disjoint(disjoint)
    primary = save_frame(output, "registered", np.concatenate(evaluation), registered, models,
                         protocol, protocol["row_shuffle_seed"])
    fresh = save_frame(output, "disjoint", actual, disjoint, models,
                       protocol, protocol["row_shuffle_seed"] + 1)
    primary_original = read("reports/budgeted_auc_astra_followup_v712_20261124_census.json")["results"]
    graph_original = read("reports/calibration_relative_direction_v714_20261124.json")["results"]
    expected = {name: primary_original["auc_by_allocation"][name] for name in (SCHUR, EQUAL_RIDGE)}
    expected.update({name: graph_original["auc_by_allocation"][name] for name in (GRAPH, MARGINAL)})
    (output / "registered_original_auc.json").write_text(json.dumps(expected), encoding="utf-8")
    dictionary = read("reports/census_income_case_mixture_dictionary_v702_20261124.json")["candidates"]
    (output / "frozen_dictionary.json").write_text(json.dumps(dictionary), encoding="utf-8")
    np.savez_compressed(
        output / "frozen_v749_weights_and_rows.npz",
        coefficients=np.stack(list(models.values())), methods=np.array(list(models)),
        registered_controls=registered[0], registered_cases=registered[1],
        disjoint_controls=disjoint[0], disjoint_cases=disjoint[1],
    )
    manifest = {
        "upstream_artifact": "ICML V749, Census comparison and calibration relative-sign method",
        "v749_code_paths": ["code/run_budgeted_auc_astra_followup_v712.py", "code/run_calibration_relative_direction_v714.py"],
        "panels": {"registered": primary, "disjoint": fresh},
        "disjoint_training_rows_available_controls_and_cases": remaining,
        "excluded_prior_rows_before_coding_prefix": excluded,
        "excluded_adult_release_prefix": prefix,
        "assessed_source_member": "census-income.data",
        "class_balance_known_from_frame_design": True,
    }
    (output / "frozen_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source.resolve(), args.output.resolve())
