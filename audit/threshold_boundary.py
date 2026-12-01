"""Paired verification power just above and below the decision threshold."""

import argparse
import csv
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from verification_study import ROOT, simulated_panel, summarize


def main(location):
    protocol = json.loads((ROOT / "threshold_boundary_protocol.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "verification_protocol.json").read_text(encoding="utf-8"))
    assert config["minimum_useful_gain"] == protocol["minimum_useful_gain"]
    assert config["alpha"] == protocol["confidence_error"]
    for setting in ("evaluation_repetitions", "evaluation_seed", "budget_fractions"):
        config[setting] = protocol[setting]

    counts, original, development, dev_positive = simulated_panel(config)
    exchange = protocol["exchange"]
    proxy = exchange["proxy_value"]
    changed = original.copy()
    changed[exchange["recipient_state"] - 1, proxy] += exchange["pairs"]
    changed[exchange["source_state"] - 1, proxy] -= exchange["pairs"]
    if np.any(changed < 0) or np.any(changed > counts):
        raise ValueError("The label exchange is incompatible with the ordinary registry.")
    np.testing.assert_array_equal(changed.sum(axis=0), original.sum(axis=0))
    scores = np.arange(len(counts))
    scores[[2, 3]] = scores[[3, 2]]
    location.mkdir(parents=True, exist_ok=True)

    truth, all_metrics = {}, []
    for name, outcomes in (("above_threshold", original), ("below_threshold", changed)):
        scenario, metrics, draws = summarize(
            config, "evaluation", name, counts, outcomes, scores, development, dev_positive,
            coupled_group=0, methods=tuple(protocol["allocations"])
        )
        truth[name] = scenario
        all_metrics.extend(metrics)
        np.savez_compressed(location / f"{name}_paired_replicates.npz", **draws)
        print(f"{name}: headroom={scenario['headroom']:.9f}", flush=True)
    assert truth["below_threshold"]["headroom"] < protocol["minimum_useful_gain"] < truth["above_threshold"]["headroom"]

    with (location / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_metrics[0].keys())
        writer.writeheader()
        writer.writerows(all_metrics)
    result = {"truth": truth, "protocol": protocol, "results": all_metrics}
    (location / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
