"""Generate, certify, and score a reproducible blind finite-state experiment."""

import argparse
import csv
import json
import os
from itertools import product
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy.special import expit

from clean_bounds import RankingFamily, auc_gap, box_comparators, rank_comparators, stopping_cutoff


ROOT = Path(__file__).resolve().parent
CONTROL_COEFFICIENTS = np.array(
    [[989515821179, 804337103045, 914664596422],
     [721277671119, 641173373278, 693534760362]], dtype=np.int64
)


def make_scenario():
    states = np.array(list(product((-1, 1), repeat=3)), dtype=np.int64)
    score_a, score_b = (states @ CONTROL_COEFFICIENTS.T).T
    omitted = states @ np.r_[0, CONTROL_COEFFICIENTS[0, 1:]]
    tied = score_a.copy()
    ranked = np.argsort(tied)
    score_middle = (tied[ranked[3]] + tied[ranked[4]]) // 2
    tied[ranked[3:5]] = score_middle
    scores = np.array([score_a, score_b, omitted, tied])
    posterior = expit(1.5 / np.sqrt(3) * states.sum(axis=1))
    positive = posterior / posterior.sum()
    negative = (1 - posterior) / (1 - posterior).sum()
    return positive, negative, scores


def generate(config, stage, location):
    positive, negative, scores = make_scenario()
    rng = np.random.default_rng(config[stage + "_seed"])
    repeats = config[stage + "_repetitions"]
    sizes = np.asarray(config["case_and_control_sizes"])
    cases = np.array([rng.multinomial(size, positive, size=repeats) for size in sizes])
    controls = np.array([rng.multinomial(size, negative, size=repeats) for size in sizes])
    np.savez_compressed(location / "blinded_counts.npz", sizes=sizes, cases=cases, controls=controls, scores=scores)
    print(f"Generated {len(sizes) * repeats:,} independent count pairs for the shared scores.", flush=True)


def certify(config, stage, location):
    input_data = np.load(location / "blinded_counts.npz")
    sizes = input_data["sizes"]
    cases, controls, scores = input_data["cases"], input_data["controls"], input_data["scores"]
    family = RankingFamily(scores.shape[1])
    num_box = min(cases.shape[1], config["box_projection_evaluation_repetitions"])
    result = {name: np.full(cases.shape[:2] + (len(scores),), np.nan)
              for name in ("split", "direct", "unit", "rank", "hoeffding")}
    extensions = np.empty(cases.shape[:2], dtype=int)
    timings = []
    for index, size in enumerate(sizes):
        rank_time = 0.0
        box_time = 0.0
        for rep, (case, control) in enumerate(zip(cases[index], controls[index])):
            start = perf_counter()
            ranks = rank_comparators(case, control, scores, family, config["alpha"], config["rank_enumeration_cap"])
            rank_time += perf_counter() - start
            extensions[index, rep] = ranks.pop("extensions")
            for name, value in ranks.items():
                result[name][index, rep] = value
            if rep < num_box:
                start = perf_counter()
                boxes = box_comparators(case, control, scores, config["alpha"])
                box_time += perf_counter() - start
                for name, value in boxes.items():
                    result[name][index, rep] = value
        timings.append({"size_per_class": int(size), "rank_seconds": rank_time, "box_seconds": box_time})
        print(f"{stage}, n={size}: rank {rank_time:.2f}s, exact region {box_time:.2f}s", flush=True)
    np.savez_compressed(location / "certificates.npz", **result, extensions=extensions, sizes=sizes)
    (location / "timings.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")


def evaluate(config, _stage, location):
    positive, negative, scores = make_scenario()
    sources = ("frozen_uniform", "frozen_degree_weighted", "omitted_interaction", "cross_tier_tie")
    data = np.load(location / "certificates.npz")
    sizes = data["sizes"]
    truth = {}
    records = []
    for model, (source, score) in enumerate(zip(sources, scores)):
        oracle, attained, improvement = auc_gap(positive, negative, score)
        truth[source] = dict(bayes_auc=oracle, frozen_auc=attained, headroom=improvement)
        for method in ("rank", "hoeffding", "direct", "split", "unit"):
            for index, size in enumerate(sizes):
                sample = data[method][index, :, model]
                limit = sample[np.isfinite(sample)]
                stop = limit <= stopping_cutoff(config["minimum_useful_gain"])
                coverage = np.mean(limit >= improvement - 1e-12)
                # Record common-replicate results separately when comparing to exact projection.
                num_shared = np.isfinite(data["direct"][index, :, model]).sum()
                records.append(dict(
                    model=source, method=method, size_per_class=int(size), repeats=len(limit),
                    covered=int(round(coverage * len(limit))), stop=int(stop.sum()),
                    false_stop=int(stop.sum()) if improvement > config["minimum_useful_gain"] else 0,
                    mean_upper=float(limit.mean()), median_upper=float(np.median(limit)),
                    q90_upper=float(np.quantile(limit, 0.90)),
                    shared_repeats=int(num_shared),
                    shared_stops=int(stop[:num_shared].sum()),
                    shared_mean_upper=float(limit[:num_shared].mean()),
                    median_extensions=float(np.median(data["extensions"][index])),
                    fallback_rate=float(np.mean(data["extensions"][index] > config["rank_enumeration_cap"]))
                ))
    output = {"truth": truth, "results": records}
    (location / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    with (location / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(truth, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "certify", "evaluate"))
    parser.add_argument("stage", choices=("qualification", "evaluation"))
    parser.add_argument("location", type=Path)
    arguments = parser.parse_args()
    arguments.location.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ROOT / "blind_protocol.json").read_text(encoding="utf-8"))
    actions = {"generate": generate, "certify": certify, "evaluate": evaluate}
    actions[arguments.action](protocol, arguments.stage, arguments.location)
