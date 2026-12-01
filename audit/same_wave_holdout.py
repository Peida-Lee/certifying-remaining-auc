"""Apply the archived R16 scoring rules to unused, same-cycle first-reading records."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from external_realized_gain import ROSTER_COLUMNS, certify, draw_plan, freeze_roster, unblind
from realized_measurement import exact_gaps, fixed_budget
from verification_study import tabulate


COHORT = "NHANES 2017-2018, unused first-reading roster"


def unused_first_readings(source, eligibility):
    auscultatory = [f"{prefix}{i}" for prefix in ("BPXSY", "BPXDI") for i in (1, 2, 3)]
    oscillometric = [f"{prefix}{i}" for prefix in ("BPXOSY", "BPXODI") for i in (1, 2, 3)]
    sets = {"DEMO_J": ["RIDAGEYR"], "DIQ_J": ["DIQ010"], "GHB_J": ["LBXGH"],
            "BPX_J": auscultatory, "BPXO_J": oscillometric}
    data = None
    for filename, columns in sets.items():
        component = pd.read_sas(source / f"{filename}.xpt", format="xport", encoding="ISO-8859-1")[["SEQN", *columns]]
        data = component if data is None else data.merge(component, on="SEQN", validate="one_to_one")
    eligible = ((data["RIDAGEYR"] >= eligibility["clinical_minimum_age"])
                & data["DIQ010"].isin(eligibility["clinical_retained_diq010_codes"])
                & data["LBXGH"].notna())
    first = eligible & data[["BPXSY1", "BPXOSY1"]].notna().all(axis=1)
    previous = eligible & data[auscultatory + oscillometric].notna().all(axis=1)
    subset = data.loc[first & ~previous]
    counts = {"first_reading_eligible": int(first.sum()), "previous_roster": int(previous.sum()), "unused": len(subset)}
    return subset, counts


def staged_rows(frame):
    names = {"RIDAGEYR": "age", "BPXOSY1": "osc_sbp1", "BPXSY1": "ausc_sbp1", "DIQ010": "diq010", "LBXGH": "hba1c"}
    ids = [f"record-{i:03d}" for i in range(len(frame))]
    return frame.sort_values("SEQN").rename(columns=names).assign(id=ids)


def main(args):
    eligibility = json.loads(args.eligibility.read_text(encoding="utf-8"))
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    frame, frame_counts = unused_first_readings(args.source, eligibility)
    thresholds = eligibility["clinical_systolic_thresholds"]
    parent = np.repeat(np.arange(6), 3)
    age = (frame["RIDAGEYR"] >= eligibility["clinical_age_threshold"]).to_numpy(dtype=np.int64)
    coarse = 3 * age + np.searchsorted(thresholds, frame["BPXOSY1"], side="right")
    fine = 3 * coarse + np.searchsorted(thresholds, frame["BPXSY1"], side="right")
    proxy = frame["DIQ010"].isin(eligibility["clinical_positive_diq010_codes"]).to_numpy(dtype=np.int64)
    observed = (frame["LBXGH"] >= eligibility["clinical_reference_hba1c"]).to_numpy(dtype=np.int64)
    cells, cases = tabulate(fine, proxy, observed, len(parent))
    scores = {name: np.asarray(value) for name, value in frozen["frozen_scores"].items()}
    exact = exact_gaps(cells, cases, parent, scores)
    rows = staged_rows(frame)
    locked = freeze_roster(rows[sorted(ROSTER_COLUMNS)], eligibility, frozen, COHORT)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan != draw_plan(locked, plan["audit_seed_hex"]):
        raise ValueError("The archived sample does not match its roster, quotas and recorded seed.")
    labs = rows[["id", "hba1c"]]
    certificate = certify(plan, labs[labs["id"].isin(plan["selected_ids"])])
    final = unblind(plan, certificate, labs)
    assert final["full_frame_gain"] == str(exact["development_selected"])
    result = {"frame_counts": frame_counts, "case_count": int(observed.sum()),
              "selection": "Adults with both first systolic readings, HbA1c and the proxy questionnaire. Exclude everyone in the development or audit roster, which required all three readings for both systolic and diastolic protocols.",
              "scope": "Unused participants from the same wave and with an incomplete original blood pressure protocol.",
              "full_gain": {name: str(value) for name, value in exact.items()},
              "fixed_budget": fixed_budget(cells, cases, parent, scores, frozen["protocol"], exact),
              "locked_path": {"certificate": certificate, "unblinded": final}}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{frame_counts}; {exact}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
