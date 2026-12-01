"""Regression checks for bounds when score subtraction would overflow."""

import argparse
import json
from pathlib import Path

import numpy as np

from affine_headroom import affine_upper
from clean_bounds import RankingFamily, auc_gap, box_comparators, rank_comparators
from registry import hybrid_certificate, projection_certificate
from v749_masked_reveal import Headroom, direct_pair_auc
from vertex_and_threshold import lower_endpoint_fixed_total, vertex_endpoint


def evaluate():
    counts = np.array([[10], [10]], dtype=np.int64)
    positives = np.array([[10], [0]], dtype=np.int64)
    states = np.repeat([0, 1], 10)
    seen = np.arange(len(states))
    labels = (states == 0).astype(np.int64)
    oracle_auc = direct_pair_auc(labels[:, None], labels)[0]
    case, control = np.array([10000, 0]), np.array([0, 10000])
    family = RankingFamily(2)
    inputs = (
        np.array([0, 1], dtype=np.uint8),
        np.array([0, 65535], dtype=np.uint16),
        np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64),
        np.array([-128, 127], dtype=np.int8),
        np.array([-2**63, 2**63 - 1], dtype=np.int64),
        np.array([-1e308, 1e308], dtype=np.float64),
    )
    output = []
    for template in inputs:
        for relation, score in (
            ("reversed", template), ("ordered", template[::-1]), ("tied", template[[1, 1]]),
        ):
            values = score[states]
            reference = float(oracle_auc - direct_pair_auc(values[:, None], labels)[0])
            auditor = Headroom(states, values, int(labels.sum()))
            _, lower, upper = auditor.count_bounds(seen, labels)
            observed = {
                "population_gap": auc_gap(case / case.sum(), control / control.sum(), score)[-1],
                "joint_upper": projection_certificate(counts, positives, positives, score)[0],
                "hybrid_upper": hybrid_certificate(counts, positives, positives, counts, positives, score, 0.025),
                "vertex_upper": vertex_endpoint(counts, positives, positives, score),
                "linear_lower": lower_endpoint_fixed_total(counts, positives, positives, score, int(labels.sum())),
                "pair_lower": auditor.bound(seen, labels)[0],
                "pair_upper": auditor.bound(seen, labels)[1],
                "affine_upper": affine_upper(auditor, lower, upper),
            }
            np.testing.assert_allclose(list(observed.values()), reference, atol=4e-12, rtol=0)
            observed["clean_box_upper"] = float(box_comparators(case, control, score[None, :])["direct"][0])
            observed["clean_directional_upper"] = float(
                rank_comparators(case, control, score[None, :], family, 0.05, 4096)["rank"][0]
            )
            assert min(observed.values()) >= reference - 4e-12
            output.append({"dtype": str(score.dtype), "order": relation,
                           "point_gap_by_direct_pairs": reference, **observed})
    try:
        auc_gap(case / case.sum(), control / control.sum(), np.array([np.nan, 1.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("A missing score was accepted as an orderable value.")
    return {"cases": output, "result": "pass"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Passed {len(result['cases'])} score ordering cases.", flush=True)
