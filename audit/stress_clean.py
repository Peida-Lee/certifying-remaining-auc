"""Stress confirmed-label certificates on sparse, tied, and imbalanced samples."""

import argparse
import csv
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from clean_bounds import RankingFamily, auc_gap, box_comparators, rank_comparators


def problems():
    yield "binary_just_above_threshold", np.array([0.5051, 0.4949]), np.array([0.4949, 0.5051]), [0, 1]
    yield "tied_null", np.full(8, 0.125), np.full(8, 0.125), [0, 1, 2, 1, 1, 2, 0, 1]
    mass = np.array([0.01, 0.04, 0.22, 0.73])
    positive = mass * [0.90, 0.30, 0.31, 0.67]
    negative = mass - positive
    yield "rare_state", positive / positive.sum(), negative / negative.sum(), [0, 0, 1, 2]
    yield "class_absences", np.array([0.45, 0, 0, 0.3, 0.05, 0, 0.1, 0.1]), np.array(
        [0, 0.5, 0, 0.2, 0.1, 0.15, 0.05, 0]
    ), [5, 0, 0, 3, 1, 1, 2, 4]


def main(output):
    rng = np.random.default_rng(261121430)
    rows = []
    for name, positive, negative, f in problems():
        scores = np.asarray(f)[None, :]
        family = RankingFamily(len(f))
        _, _, truth = auc_gap(positive, negative, scores[0])
        for n1, n0 in ((32, 128), (128, 512), (512, 128)):
            values = {method: [] for method in ("rank", "hoeffding", "direct", "split")}
            fallback = 0
            for replicate in range(512):
                cases = rng.multinomial(n1, positive)
                controls = rng.multinomial(n0, negative)
                result = rank_comparators(cases, controls, scores, family)
                fallback += int(result["extensions"] > 4096)
                for method in ("rank", "hoeffding"):
                    values[method].append(result[method][0])
                if replicate < 64:
                    box = box_comparators(cases, controls, scores)
                    for method in ("direct", "split"):
                        values[method].append(box[method][0])
            for method, estimates in values.items():
                limit = np.asarray(estimates)
                rows.append({
                    "scenario": name, "n_cases": n1, "n_controls": n0, "true_gain": truth, "method": method,
                    "repetitions": len(limit), "covered": int((limit >= truth - 1e-10).sum()),
                    "false_stop": int((limit <= 0.01).sum()) if truth > 0.01 else 0,
                    "median": float(np.median(limit)), "enumeration_fallbacks_per_512": fallback,
                })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
