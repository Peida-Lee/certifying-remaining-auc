"""Freeze the cohort, draw an audit sample, certify from sampled HbA1c, then unblind."""

import argparse
import hashlib
import json
import secrets
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from realized_measurement import exact_gaps, lifted_coarse_orders, realized_interval
from registry import hypergeometric_limits
from verification_study import proportional_apportion


ROSTER_COLUMNS = {"id", "age", "osc_sbp1", "ausc_sbp1", "diq010"}
LABEL_COLUMNS = {"id", "hba1c"}
PARENT = np.repeat(np.arange(6), 3)
CELL_SHAPE = (len(PARENT), 2)
DRAW_FIELDS = {"roster_sha256", "audit_seed_hex", "selected_ids"}


def seal(document):
    contents = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(contents.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path, columns):
    frame = pd.read_csv(path, dtype={"id": "string"}, encoding="utf-8-sig", keep_default_na=False)
    if set(frame.columns) != columns or frame.empty:
        raise ValueError(f"Expected nonempty input with exactly these columns: {', '.join(sorted(columns))}.")
    frame["id"] = frame["id"].str.strip()
    if frame["id"].duplicated().any() or frame["id"].eq("").any():
        raise ValueError("Every row must have a distinct, nonempty ID.")
    for name in columns - {"id"}:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"{name} must be finite.")
    return frame


def freeze_roster(frame, config, frozen, cohort):
    if not (frame["age"].ge(config["clinical_minimum_age"]).all()
            and frame["diq010"].isin(config["clinical_retained_diq010_codes"]).all()):
        raise ValueError("The roster must already satisfy the frozen age and questionnaire eligibility rules.")
    score = np.asarray(frozen["frozen_scores"]["development_selected"], dtype=float)
    if score.shape != (len(PARENT),) or not np.isfinite(score).all():
        raise ValueError("The frozen score must contain all 18 finite state values.")
    frame = frame.sort_values("id")
    thresholds = config["clinical_systolic_thresholds"]
    age = frame["age"].ge(config["clinical_age_threshold"]).to_numpy(dtype=int)
    coarse = 3 * age + np.searchsorted(thresholds, frame["osc_sbp1"], side="right")
    fine = 3 * coarse + np.searchsorted(thresholds, frame["ausc_sbp1"], side="right")
    proxy = frame["diq010"].isin(config["clinical_positive_diq010_codes"]).to_numpy(dtype=int)
    indices = 2 * fine + proxy
    cells = np.bincount(indices, minlength=np.prod(CELL_SHAPE)).reshape(CELL_SHAPE)
    protocol = frozen["protocol"]
    budget = round(len(frame) * Fraction(protocol["verification_share"]))
    quotas = proportional_apportion(cells, np.ones_like(cells), budget)
    ids = frame["id"].to_list()
    return {"cohort": cohort, "frozen_score_sha256": seal(score.tolist()), "frozen_scores": score.tolist(),
            "protocol_sha256": seal({"eligibility": config, "audit": protocol}),
            "threshold": protocol["threshold"], "alpha": protocol["alpha"],
            "verification_share": protocol["verification_share"],
            "hba1c_threshold": config["clinical_reference_hba1c"], "person_to_cell": dict(zip(ids, indices.tolist(), strict=True)),
            "cells": cells.tolist(), "quotas": quotas.tolist()}


def draw_plan(roster, seed_hex):
    """Record the sample and seed after the roster and quotas have been committed."""
    if DRAW_FIELDS & roster.keys():
        raise ValueError("Start with the saved roster from freeze-roster.")
    people = roster["person_to_cell"]
    ids = np.asarray(sorted(people))
    indices = np.asarray([people[person] for person in ids])
    rng = np.random.default_rng(int(seed_hex, 16))
    quotas = np.asarray(roster["quotas"])
    selected = [person for cell, quota in enumerate(quotas.flat) if quota
                for person in rng.choice(ids[indices == cell], size=quota, replace=False).tolist()]
    return {**roster, "roster_sha256": seal(roster), "audit_seed_hex": seed_hex,
            "selected_ids": sorted(selected)}


def verify_plan(plan):
    if not DRAW_FIELDS <= plan.keys():
        raise ValueError("Use a plan produced by lock after freezing the roster.")
    roster = {name: value for name, value in plan.items() if name not in DRAW_FIELDS}
    if draw_plan(roster, plan["audit_seed_hex"]) != plan:
        raise ValueError("The audited IDs do not match the committed roster, quotas and recorded draw.")


def label_counts(plan, labs, ids):
    outcomes = dict(zip(labs["id"], labs["hba1c"].ge(plan["hba1c_threshold"]).astype(int), strict=True))
    if len(labs) != len(outcomes) or outcomes.keys() != set(ids):
        raise ValueError("Outcome IDs must match the roster required at this stage.")
    counts = np.zeros(CELL_SHAPE, dtype=int)
    np.add.at(counts.ravel(), [plan["person_to_cell"][person] for person in outcomes], list(outcomes.values()))
    return counts, outcomes


def certify(plan, labs):
    verify_plan(plan)
    cases, outcomes = label_counts(plan, labs, plan["selected_ids"])
    cells, quotas = np.asarray(plan["cells"]), np.asarray(plan["quotas"])
    tail = float(Fraction(plan["alpha"]) / (2 * np.count_nonzero(cells)))
    lower, upper = hypergeometric_limits(cells, quotas, cases, tail)
    lifted = lifted_coarse_orders(cells, lower, upper, PARENT)
    bounds = realized_interval(cells, lower, upper, np.asarray(plan["frozen_scores"]), lifted)
    threshold = Fraction(plan["threshold"])
    return {"cohort": plan["cohort"], "plan_sha256": seal(plan), "sample_outcomes_sha256": seal(outcomes),
            "people": int(cells.sum()), "audited": int(quotas.sum()), "gain_interval": list(bounds),
            "lower_above_threshold": Fraction(bounds[0]) > threshold,
            "upper_at_most_threshold": Fraction(bounds[1]) <= threshold}


def unblind(plan, certificate, labs):
    if certificate["plan_sha256"] != seal(plan):
        raise ValueError("The certificate does not match this audit plan.")
    cases, outcomes = label_counts(plan, labs, plan["person_to_cell"])
    if certificate["sample_outcomes_sha256"] != seal({person: outcomes[person] for person in plan["selected_ids"]}):
        raise ValueError("Previously audited outcomes changed after certification.")
    if certificate != certify(plan, labs[labs["id"].isin(plan["selected_ids"])]):
        raise ValueError("The saved certificate differs from the result on the locked sample.")
    cells = np.asarray(plan["cells"])
    if not 0 < cases.sum() < cells.sum():
        raise ValueError("AUC requires at least one case and one control in the full roster.")
    exact = exact_gaps(cells, cases, PARENT, {"frozen": np.asarray(plan["frozen_scores"])})["frozen"]
    lo, hi = map(Fraction, certificate["gain_interval"])
    return {"cohort": plan["cohort"], "plan_sha256": seal(plan), "full_frame_gain": str(exact),
            "covered_at_audit": lo <= exact <= hi,
            "confirmed_above_threshold": certificate["lower_above_threshold"] and exact > Fraction(plan["threshold"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    freeze = commands.add_parser("freeze-roster")
    freeze.add_argument("roster", type=Path)
    freeze.add_argument("eligibility", type=Path)
    freeze.add_argument("frozen", type=Path)
    freeze.add_argument("cohort")
    lock = commands.add_parser("lock")
    lock.add_argument("locked_roster", type=Path)
    report = commands.add_parser("certify")
    report.add_argument("plan", type=Path)
    report.add_argument("sample_labs", type=Path)
    full = commands.add_parser("unblind")
    full.add_argument("plan", type=Path)
    full.add_argument("certificate", type=Path)
    full.add_argument("all_labs", type=Path)
    for command in (freeze, lock, report, full):
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze-roster":
        result = freeze_roster(read_csv(args.roster, ROSTER_COLUMNS), read_json(args.eligibility), read_json(args.frozen), args.cohort)
    elif args.stage == "lock":
        roster = read_json(args.locked_roster)
        result = draw_plan(roster, secrets.token_hex(16))
    elif args.stage == "certify":
        result = certify(read_json(args.plan), read_csv(args.sample_labs, LABEL_COLUMNS))
    else:
        result = unblind(read_json(args.plan), read_json(args.certificate), read_csv(args.all_labs, LABEL_COLUMNS))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
