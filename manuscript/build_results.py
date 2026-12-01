"""Generate every manuscript table, result macro, and plot from audit outputs."""

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
NAME = {
    "rank": "Screened directional",
    "hoeffding": "Paired Hoeffding",
    "direct": "Joint projection",
    "split": "Separated",
    "synthetic_frozen_order": "Synthetic optimal order",
    "synthetic_swapped_order": "Synthetic swapped order",
    "first_auscultatory": "NHANES auscultatory",
    "mean_oscillometric": "NHANES oscillometric",
    "proportional": "Proportional",
    "equal": "Equal cells",
    "broad_equal": "All cells",
    "proxy_targeted_equal": "Proxy targets",
    "neyman": "Neyman",
    "targeted_equal": "Target cells",
    "contrast": "Rank contrast",
}
ALLOCATION = ("proportional", "equal", "neyman", "contrast")


def save_lines(folder, filename, lines):
    (folder / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def table(rows, heading, align, caption, label=None, wide=False, group_header=None, padding=2.5):
    env = "table*" if wide else "table"
    source = [
        rf"\begin{{{env}}}[t]", r"\centering", r"\footnotesize", rf"\caption{{{caption}}}",
        rf"\setlength{{\tabcolsep}}{{{padding}pt}}",
        rf"\begin{{tabular}}{{{align}}}", r"\toprule",
    ]
    if label:
        source.insert(4, rf"\label{{{label}}}")
    if group_header:
        source.append(group_header)
    source.extend([" & ".join(heading) + r" \\", r"\midrule"])
    source += [" & ".join(row) + r" \\" for row in rows]
    return source + [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]


def make_figure(clean_arrays, registry, figure_folder):
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 2.5), layout="constrained")
    colors = ["#006c68", "#874785", "#ad531d", "#3d5f9c"]
    lines = ["-", "-.", "--", ":"]
    sizes = clean_arrays["sizes"]
    for method, color, line in zip(("rank", "direct", "split", "hoeffding"), colors, lines):
        median = np.nanmedian(clean_arrays[method][:, :192, 0], axis=1)
        axes[0].plot(sizes, median, color=color, linestyle=line, marker="o", markersize=3.0, label=NAME[method])
    axes[0].set_xscale("log", base=4)
    axes[0].set_xticks(sizes, [f"{n // 1024}k" if n >= 1024 else str(n) for n in sizes])
    axes[0].set_xlabel("Observations per class")
    axes[0].set_ylabel("Median upper bound")
    axes[0].set_title("Clean labels")
    for axis, panel in zip(axes[1:], ("synthetic_frozen_order", "first_auscultatory")):
        for allocation, color, line in zip(ALLOCATION, colors, lines):
            selected = sorted(
                [row for row in registry if row["panel"] == panel and row["allocation"] == allocation
                 and row["projection"] == "direct"], key=lambda row: row["budget_fraction"]
            )
            axis.plot(
                [100 * row["budget_fraction"] for row in selected], [row["median"] for row in selected],
                color=color, linestyle=line, marker="o", markersize=3.0, label=NAME[allocation]
            )
        axis.set_title(NAME[panel].replace(" optimal order", " registry"))
        axis.set_xlabel("Reference labels revealed (%)")
    for axis in axes:
        axis.axhline(0.01, linewidth=0.7, color="0.3", linestyle="--")
        axis.tick_params(labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    axes[1].legend(fontsize=7, frameon=False, loc="upper right")
    figure_folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_folder / "decision_curves.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def v749_table(input_path, output):
    with (input_path / "trajectories.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    specs = (
        ("simultaneous_95", "signed_graph_auc"),
        ("completion", "signed_graph_minus_marginal"),
        ("completion_oracle", "sparse_relative_direction_pair_odds"),
    )
    data = {(row["verified_percentage"], row["bounds"], row["target"]): row
            for row in rows if row["panel"] == "registered"}
    shown = []
    for percentage in ("25", "50", "75", "90", "100"):
        intervals = []
        for bounds, target in specs:
            row = data[(percentage, bounds, target)]
            intervals.append(f"$[{float(row['first_path_lower']):.4f},{float(row['first_path_upper']):.4f}]$")
        shown.append([percentage + r"\%", *intervals])
    save_lines(output, "v749_table.tex", table(
        shown, ["Revealed", "Graph AUC", "Graph gain", "First-fit gap"], "rrrr",
        r"One fixed random reveal trajectory on the 1,400-person Census frame. Graph AUC uses the joint $95\%$ procedure. Graph gain (against marginal directions) and the first-fit gap use completion bounds.",
        "tab:v749", padding=1.35
    ))


def plan_tables(source, output):
    measurement = json.loads((source / "measurement_evaluation.json").read_text(encoding="utf-8"))
    channels = []
    names = {"separated_null": "Zero gap", "below_threshold": "Below tolerance",
             "above_threshold": "Above tolerance", "shifted_validation_channel": "Shifted channel"}
    for row in measurement["and_channel"]:
        if row["reference_pairs"] == 2000:
            channels.append([names[row["scenario"]], f"{row['true_gap']:.4f}",
                             f"{row['coverage']:.3f}", f"{row['stop_probability']:.3f}"])
    save_lines(output, "channel_table.tex", table(
        channels, ["Scenario", "Gain", "Coverage", "Stops"], "lrrr",
        "Exact rates for 2,000 paired input-reference records in the AND model. The shifted row "
        "uses the source channel's reference pairs to certify a different target.",
        "tab:channel"
    ))

    panels = json.loads((source / "nhanes_protocol_evaluation.json").read_text(encoding="utf-8"))["panels"]
    nhanes = []
    for name, data in panels.items():
        reading, instrument = name.split("_")
        cert = data["certificate"]
        row = [instrument.title(), reading.title(), f"{cert['upper']:.5f}",
               "Stop" if cert["decision"] == "stop" else "Open"]
        hybrid = {trial["allocation"]: trial["stop"] for trial in data["repeated_masks"]
                  if trial["projection"] == "hybrid"}
        row.extend(str(hybrid[method]) for method in
                   ("proportional", "broad_equal", "proxy_targeted_equal", "targeted_equal", "contrast"))
        nhanes.append(row)
    save_lines(output, "protocol_table.tex", table(
        nhanes, ["Instrument", "Reading", "$U$", "Decision", "Prop.", "All", "Proxy", "Targets", "Weight"],
        "llrlrrrrr",
        r"NHANES four-protocol comparison on the same 2,315 people. At a budget of 1,620 labels, $U$ "
        "and the decision use the direct bound on one prespecified path. The last columns are hybrid "
        "stops in 512 masks by allocation. Proxy targets require no extra reference-label pilot.",
        "tab:protocols", wide=True
    ))

    baselines = json.loads((source / "prior_method_evaluation.json").read_text(encoding="utf-8"))
    rows = []
    model_name = {
        "crossfit_paired_wald": "Cross-fit paired Wald", "screened_directional": "Screened directional",
        "direct_with_risk_orders": "Direct with risk orders", "interval_auc_split_tie_aware": "Interval AUC split",
        "paired_soft_moment": "Direct soft-label gap", "ushio_theorem_2_6_split": "Soft-label oracle split",
    }
    for label, entries in baselines.items():
        for row in entries:
            if row["n"] != 4096 or row.get("risk_halfwidth", 0.012) != 0.012:
                continue
            rows.append([label.replace("_", " ").title(), model_name[row["method"]], f"{row['truth']:.5f}",
                         f"{row['median_upper']:.5f}", str(row["covered"]), str(row["stopped"])])
    save_lines(output, "prior_method_table.tex", table(
        rows, ["Information", "Method", "Gain", "Median $U$", "Covered", "Stops"], "llrrrr",
        "Selected results for 4,096 observations at each confidence input. Hard-label and interval "
        "runs use 4,096 per class, and soft-label runs use 4,096 unlabeled subjects. Counts are out of 512.",
        "tab:prior-methods", wide=True
    ))


def decision_test_tables(composite_path, two_cell_path, output):
    small = json.loads(composite_path.read_text(encoding="utf-8"))
    rows = []
    names = ("Two unequal states", "Three diffuse states", "Rare state, known total")
    for name, study in zip(names, small["studies"], strict=True):
        selected = study["budgets"][-2:-1]
        if study["design"]["known_case_total"] is not None:
            selected = [study["budgets"][1], *selected]
        for row in selected:
            values = [float(Fraction(method["minimum_power"])) for method in row["methods"].values()]
            minimax = float(Fraction(row["minimax_power_upper"]))
            rows.append([name, str(row["labels"]), *(f"{p:.3f}" for p in (*values, minimax))])
    save_lines(output, "composite_stop_table.tex", table(
        rows, ["Design", "Labels", "Direct", "Hybrid", "LR", "Minimax"], "lrrrrr",
        "Worst-case stopping power across tables with headroom at or below the tolerance in each registry. "
        "LR is the deterministic profile likelihood ratio test. The minimax column permits randomized decisions.",
        "tab:composite-stop", wide=True
    ))

    large = json.loads(two_cell_path.read_text(encoding="utf-8"))
    rows = []
    for row in large["results"]:
        if row["fraction_of_two_cells"] not in {"0.60", "0.80", "0.81", "0.89", "0.95"}:
            continue
        below = row["stop_probabilities"]["below"]
        rows.append([f"{100 * float(row['fraction_of_two_cells']):.0f}\\%",
                     f"{row['total_labels']:,}", f"{below['projection']:.3f}",
                     f"{below['tail_test']:.3f}", f"{row['maximum_null_tail_upper']:.3f}"])
    save_lines(output, "two_cell_stop_table.tex", table(
        rows, ["Share", "Total labels", "Direct", "Pooled tail", "Max. false stop"], "rrrrr",
        "Exact stopping probabilities for the below-threshold table after all other cells have been verified. "
        "The share applies to the two remaining cells. All 6,587 prior labels count toward the total.",
        "tab:two-cell-stop", wide=True
    ))


def sequential_table(input_path, output):
    study = json.loads(input_path.read_text(encoding="utf-8"))
    frames = {panel["name"]: panel for panel in study["panels"]}
    looks = study["protocol"]["budget_fractions"]
    specs = (
        ("above_threshold", "Above tolerance", "0.99"),
        ("below_threshold", "Below tolerance", "0.70"),
        ("below_threshold", "Below tolerance", "0.80"),
        ("first_auscultatory", "Auscultatory first", "0.80"),
        ("mean_oscillometric", "Oscillometric mean", "0.80"),
    )
    rows = []
    for name, label, share in specs:
        panel = frames[name]
        look = looks.index(share)
        methods = panel["methods"]
        rows.append([
            label, f"{100 * float(share):.0f}\\%",
            str(methods["mixture"]["cumulative_stops"][look]),
            str(methods["conditional_bonferroni"]["cumulative_stops"][look]),
        ])
    save_lines(output, "sequential_table.tex", table(
        rows, ["Panel", "Verified", "Mixture", "Batch rule"], "lrrr",
        "Cumulative first stops out of 192 sequential audits sharing outcome-adaptive quotas. "
        "Both rules use a joint error budget of $0.05$.",
        "tab:sequential", padding=2.0
    ))


def pilot_table(input_path, output):
    study = json.loads(input_path.read_text(encoding="utf-8"))
    methods = study["results"]["below_threshold"]["methods"]
    rows = []
    for method, label in (("proportional", "Proportional"), ("targeted_equal", "Target-equal"),
                          ("contrast", "Contrast")):
        result = methods[method]
        values = (result["mean_stop_rate"], result["pilot_percentiles"]["0.1"],
                  result["pilot_percentiles"]["0.5"])
        rows.append([label, *(f"{100 * x:.1f}\\%" for x in values),
                     str(result["pilots_with_all_paths_stopping"])])
    save_lines(output, "pilot_variability_table.tex", table(
        rows, ["Allocation", "Mean", "10th pct.", "Median", "All stop"], "lrrrr",
        "Below-threshold stopping at $70\\%$ verification across 128 independent pilot redraws. "
        "Rates summarize the 512 paired verification paths per pilot. All stop counts pilots with 512 stops.",
        "tab:pilot-variability", padding=1.5
    ))
    save_lines(output, "pilot_values.tex", [
        r"\newcommand{\PilotEqualMean}{" + f"{100 * methods['targeted_equal']['mean_stop_rate']:.1f}\\%" + "}",
        r"\newcommand{\PilotContrastMean}{" + f"{100 * methods['contrast']['mean_stop_rate']:.1f}\\%" + "}",
    ])


def purchased_pilot_table(input_path, output):
    study = json.loads(input_path.read_text(encoding="utf-8"))
    rows = []
    labels = {"first_auscultatory": "Auscultatory first", "mean_oscillometric": "Oscillometric mean"}
    policies = [("proportional", 0), ("equal", 0), ("proxy_targeted_equal", 0), ("training_targeted_equal", 0),
                ("targeted_equal", 192), ("targeted_equal", 384),
                ("training_targeted_equal", 192), ("training_targeted_equal", 384)]
    for name, panel in study["panels"].items():
        for share in ("0.70", "0.85"):
            same_budget = [row for row in panel["results"] if row["total_fraction"] == share]
            stops = {(row["method"], row["pilot_labels"]): str(row["stops"]) for row in same_budget}
            rows.append([labels[name], f"{same_budget[0]['total_labels']:,}",
                         *(stops[policy] for policy in policies)])
    save_lines(output, "nhanes_pilot_cost_table.tex", table(
        rows, ["Panel", "Total labels", "Prop.", "Equal", "Proxy", "Train", "192", "384", "192", "384"], "lrrrrrrrrr",
        "Stops out of 512. The total budget covers the optional pilot and the audit. "
        "All methods share the same 1,000 model-training labels, which they can use for targeting without additional cost.",
        "tab:nhanes-pilot-cost", wide=True, padding=3,
        group_header=r" & & \multicolumn{4}{c}{No purchased labels} & \multicolumn{2}{c}{Pilot only} & "
                     r"\multicolumn{2}{c}{Training plus pilot} \\"
    ))
    contrasts = {"training_minus_proportional": "Training vs. proportional",
                 "equal_minus_training": "Equal vs. training",
                 "training_plus_192_minus_training": "Training + 192 vs. training",
                 "training_plus_384_minus_training": "Training + 384 vs. training"}
    paired_rows = [
        [labels[name], f"{row['total_labels']:,}", label, ", ".join(f"{n:+d}" if n else "0" for n in row["contrasts"][key])]
        for name, panel in study["panels"].items() for row in panel["paired_block_differences"]
        if row["total_fraction"] in {"0.70", "0.85"} for key, label in contrasts.items()
    ]
    save_lines(output, "nhanes_pilot_paired_table.tex", table(
        paired_rows, ["Panel", "Total labels", "Contrast (first minus second)", "Stop differences by block"],
        "lrll", "Matched differences in the number of stops on the same 64 verification paths per block. "
        "Columns in the last entry follow blocks 1 through 8.", "tab:nhanes-pilot-paired", wide=True
    ))


def nested_measurement_table(input_path, output):
    study = json.loads(input_path.read_text(encoding="utf-8"))
    labels = {"first_auscultatory": "Ausc. first", "mean_auscultatory": "Ausc. mean",
              "first_oscillometric": "Osc. first", "mean_oscillometric": "Osc. mean"}
    rows = []
    for panel in study["panels"]:
        truth = panel["truth"]
        high_budget = next(look for look in panel["looks"] if look["reveal_fraction"] == "0.99")
        band = high_budget["confidence"]["measurement_headroom"]
        rows.append([labels[panel["baseline"]], labels[panel["additional_measurement"]],
                     *(f"{float(Fraction(truth[name])):.5f}" for name in
                       ("same_input_headroom", "measurement_headroom", "frozen_challenger_gain")),
                     f"[{band['median_lower']:.5f}, {band['median_upper']:.5f}]"])
    save_lines(output, "nested_measurement_table.tex", table(
        rows, ["Baseline", "Added", "Same-input gap", "Measurement gain", "Fitted gain", "Measurement limits"],
        "llrrrr", "Nested NHANES input sets. The first three numeric columns give exact full-frame gains. "
        "The last column gives median confidence limits for the added-information gain at 2,292 verified labels. "
        "The same people and reference outcomes enter the baseline and expanded information sets.",
        "tab:nested-measurement", padding=4, wide=True
    ))


def nested_allocation_table(input_path, output):
    study = json.loads(input_path.read_text(encoding="utf-8"))
    rows = []
    paired_budgets = zip(*(run["budgets"] for run in study["results"]), strict=True)
    for looks in paired_budgets:
        if looks[0]["budget_share"] not in {"0.70", "0.90", "0.95", "0.99"}:
            continue
        outcomes = [
            str(sum(look["results"][index][target] for look in looks))
            for target in ("same_input_stop", "added_input_gain_above_threshold", "both_decisions")
            for index in (0, 1)
        ]
        discordant = [str(row["discordant_people_verified"]) for row in looks[0]["results"]]
        rows.append([f"{looks[0]['budget']:,}", *outcomes, *discordant])
    save_lines(output, "nested_allocation_table.tex", table(
        rows, ["Labels", "Prop.", "Equal", "Prop.", "Equal", "Prop.", "Equal", "Prop.", "Equal"],
        "rrrrrrrrr", "Verification allocations for adding the first auscultatory reading to age and the first "
        "oscillometric reading. Decision counts pool two batches of 512 paired paths on the same frame. "
        "The last two columns count people with discordant pressure bins verified on each path.",
        "tab:nested-allocation", padding=4, wide=True,
        group_header=r" & \multicolumn{2}{c}{Same-input stop} & \multicolumn{2}{c}{Added gain above 0.01} & "
                     r"\multicolumn{2}{c}{Both decisions} & \multicolumn{2}{c}{Discordant verified} \\"
    ))


def realized_measurement_table(input_path, unused_path, output):
    study = json.loads(input_path.read_text(encoding="utf-8"))
    unused = json.loads(unused_path.read_text(encoding="utf-8"))
    frames = (("Original holdout", study["audit_people"], study["retrospective_fixed_budget"], study["retrospective_exact_gain"]),
              ("Unused same-wave", unused["frame_counts"]["unused"], unused["fixed_budget"], unused["full_gain"]))
    rows = []
    for frame, size, audit, gains in frames:
        for method, label in (("no_pooling", "Unpooled"), ("development_selected", "Pooled")):
            row = audit["scores"][method]
            rows.append([frame, f"{size:,}", f"{audit['verified_people']:,}", label,
                         f"${float(Fraction(gains[method])):.6f}$",
                         f"${row['lower_median']:.6f}$", f"${row['upper_median']:.6f}$",
                         str(row["lower_exceeds_threshold"]), str(row["upper_at_most_threshold"]), str(row["covered"])])
    save_lines(output, "realized_measurement_table.tex", table(
        rows, ["Frame", "$N$", "Audited", "Score", "Full gain", "Med. $L$", "Med. $U$", "$L>0.01$", "$U\\leq0.01$", "Covered"],
        "lrrlrrrrrr", "Realized AUC gains over the best ranking of the six original states. "
        "The last three columns count paths out of 512. Both designed verification budgets round 90 percent of the frame size.",
        "tab:realized-measurement", padding=3, wide=True
    ))


def main(clean_path, registry_path, stress_path, output, v749_path, threshold_path, affine_path, plan_results,
         confirmation, composite_path, two_cell_path, sequential_path, pilot_path, purchased_pilot_path,
         nested_measurement_path, nested_allocation_path, realized_measurement_path, same_wave_path):
    output.mkdir(parents=True, exist_ok=True)
    clean = json.loads((clean_path / "summary.json").read_text(encoding="utf-8"))
    clean_arrays = np.load(clean_path / "certificates.npz")
    registry = json.loads((registry_path / "summary.json").read_text(encoding="utf-8"))
    first = registry["truth"]["first_auscultatory"]
    second = registry["truth"]["mean_oscillometric"]
    ranks = {
        (row["size_per_class"], row["method"]): row for row in clean["results"]
        if row["model"] == "frozen_uniform"
    }
    entries = {
        (row["panel"], row["budget_fraction"], row["allocation"], row["projection"]): row
        for row in registry["results"]
    }
    macros = {
        "CleanPower": f"{100 * ranks[(16384, 'rank')]['stop'] / ranks[(16384, 'rank')]['repeats']:.2f}\\%",
        "CleanDirectMed": f"{ranks[(16384, 'direct')]['median_upper']:.5f}",
        "RegistryPopulation": f"{first['population_size']:,}",
        "RegistryHeadA": f"{first['headroom']:.5f}",
        "RegistryHeadB": f"{second['headroom']:.5f}",
        "RegistryContrastMed": f"{entries[('first_auscultatory', 0.7, 'contrast', 'direct')]['median']:.5f}",
        "RegistryEqualMed": f"{entries[('first_auscultatory', 0.7, 'equal', 'direct')]['median']:.5f}",
        "RegistryHybridStops": str(entries[("first_auscultatory", 0.7, "contrast", "hybrid")]["stop"]),
        "RegistryEqualStops": str(entries[("first_auscultatory", 0.7, "equal", "hybrid")]["stop"]),
    }
    save_lines(output, "results_values.tex", [rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items()])

    clean_rows = []
    for i, n in enumerate(clean_arrays["sizes"]):
        for method in ("rank", "hoeffding", "direct", "split"):
            estimates = clean_arrays[method][i, :192, 0]
            clean_rows.append([
                f"{n:,}", NAME[method], f"{np.median(estimates):.4f}", str(np.count_nonzero(estimates <= 0.01))
            ])
    save_lines(output, "clean_table.tex", table(
        clean_rows, ["Per class", "Certificate", "Median", "Stops"], "rlrr",
        r"Clean-label certificate comparison in 192 common trials per size. Stops count upper bounds at most $0.01$ for the first frozen score. The second score has the same order.",
        "tab:clean"
    ))

    main_rows = []
    for panel in ("first_auscultatory", "mean_oscillometric"):
        for allocation in (*ALLOCATION, "proxy_targeted_equal"):
            compared = [entries[(panel, 0.7, allocation, projection)] for projection in ("direct", "hybrid")]
            main_rows.append([
                NAME[panel].split()[-1].title(), NAME[allocation],
                *(f"{row['median']:.4f} ({row['stop']})" for row in compared),
            ])
    save_lines(output, "registry_table.tex", table(
        main_rows, ["Protocol", "Allocation", "Joint", "Hybrid"], "llrr",
        r"NHANES at $70\%$ verification. Entries show the median upper bound on remaining AUC and count of stops in 512 trials.",
        "tab:registry"
    ))

    threshold = json.loads((threshold_path / "summary.json").read_text(encoding="utf-8"))
    fractions = threshold["protocol"]["budget_fractions"]
    trials = threshold["protocol"]["evaluation_repetitions"]
    outcomes = {
        (row["panel"], row["allocation"], row["budget_fraction"]): row
        for row in threshold["results"] if row["projection"] == "hybrid"
    }
    threshold_rows = []
    for panel, target in sorted(threshold["truth"].items(), key=lambda entry: entry[1]["headroom"]):
        for allocation in threshold["protocol"]["allocations"]:
            stops = [str(outcomes[panel, allocation, fraction]["stop"]) for fraction in fractions]
            threshold_rows.append([f"{target['headroom']:.6f}", NAME[allocation], *stops])
    heading = ["True gain", "Allocation", *(f"{fraction:.0%}".replace("%", r"\%") for fraction in fractions)]
    save_lines(output, "threshold_table.tex", table(
        threshold_rows, heading, "rl" + "r" * len(fractions),
        f"Stops out of {trials} paired trials near a tolerance of $0.01$. The lower-gain block measures power "
        "and the higher-gain block counts false stops. Proxy targets use the ordinary registry alone. "
        "The table uses the hybrid certificate at each fixed budget.",
        "tab:threshold", padding=2
    ))

    appendix = []
    for panel, target in registry["truth"].items():
        records = []
        for fraction in (0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0):
            data = [
                entries[(panel, fraction, allocation, projection)]
                for projection in ("direct", "hybrid") for allocation in ALLOCATION
            ]
            records.append([
                f"{100 * fraction:.0f}", f"{data[0]['budget']:,}",
                *(f"{row['median']:.4f} ({row['stop']})" for row in data),
            ])
        appendix.extend(table(
            records, ["Percent", "Labels", "Prop.", "Equal", "Neyman", "Contrast",
                      "Prop.", "Equal", "Neyman", "Contrast"],
            "rrrrrrrrrr",
            f"{NAME[panel]}. Median upper bound and count of stops in 512 trials, with census headroom {target['headroom']:.5f}.",
            wide=True,
            group_header=r" & & \multicolumn{4}{c}{Joint projection} & \multicolumn{4}{c}{Hybrid} \\"
        ))

    with stress_path.open(encoding="utf-8", newline="") as stream:
        stress = list(csv.DictReader(stream))
    stress_rows = [
        [row["scenario"].replace("_", " "), row["n_cases"], row["n_controls"],
         f"{float(row['true_gain']):.4f}", f"{float(row['median']):.4f}", row["false_stop"],
         row["enumeration_fallbacks_per_512"]]
        for row in stress if row["method"] == "rank"
    ]
    appendix.extend(table(
        stress_rows, ["Scenario", "Cases", "Controls", "Gain", "Median", "False stops", "Fallbacks"],
        "lrrrrrr", r"Directional-bound stress test under ties, missing support, and sample imbalance. Each row has 512 repetitions.",
        wide=True
    ))
    save_lines(output, "appendix_tables.tex", appendix)
    make_figure(clean_arrays, registry["results"], output / "figures")
    v749_table(v749_path, output)
    affine = json.loads(affine_path.read_text(encoding="utf-8"))
    affine_rows = []
    for row in affine["frozen_path_results"]:
        if row["strategy"] != "random" or row["percent_verified"] not in (75, 90):
            continue
        frame = {"registered": "1,400", "disjoint": "450"}[row["panel"]]
        method = "Uncertainty" if row["method"] == "sparse_uncertainty" else "Shared sign"
        affine_rows.append([
            frame, method, f"{row['percent_verified']}\\%",
            f"{row['previous_median']:.5f}", f"{row['combined_median']:.5f}", str(row["improved"]),
        ])
    save_lines(output, "affine_table.tex", table(
        affine_rows, ["Frame", "Score", "Revealed", "Prior", "Combined", "Tighter"], "rlrrrr",
        "Median upper bounds in 64 common random reveal paths at each budget. "
        "The combined bound intersects the prior bound with the affine bound. Tighter counts strict reductions.",
        "tab:affine", padding=1.7
    ))
    plan_tables(plan_results, output)
    experiment = json.loads((confirmation / "cost_confirmation.json").read_text(encoding="utf-8"))
    names = ("Adjacent", "Diffuse", "Rare state")
    confirm_rows = []
    for panel, name in zip(experiment["panels"].values(), names, strict=True):
        below = panel["worlds"]["below"]
        counts = [str(row["stops"]) for row in below["results"] if row["total_fraction"] == 0.95]
        confirm_rows.append([name, f"{below['gain']:.5f}", *counts])
    save_lines(output, "confirmation_table.tex", table(
        confirm_rows, ["Panel", "Gain", "Prop.", "Proxy", "Prop.", "All", "Target", "Weight"],
        "lrrrrrrr", r"Stops out of 256 at a total budget of $95\%$ of frame size, with the true gain below "
        r"$0.01$. Total budget includes 384 external pilot labels for the last four columns. "
        r"The ordinary-table columns spend the full budget on verification.",
        "tab:cost-confirmation", padding=1.5, wide=True,
        group_header=r" & & \multicolumn{2}{c}{Ordinary table} & \multicolumn{4}{c}{Reference-label pilot} \\"
    ))
    decision_test_tables(composite_path, two_cell_path, output)
    sequential_table(sequential_path, output)
    pilot_table(pilot_path, output)
    purchased_pilot_table(purchased_pilot_path, output)
    nested_measurement_table(nested_measurement_path, output)
    nested_allocation_table(nested_allocation_path, output)
    realized_measurement_table(realized_measurement_path, same_wave_path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=HERE.parent / "audit" / "evaluation")
    reference = HERE.parent / "audit" / "review12"
    parser.add_argument("--registry", type=Path, default=reference / "verification")
    parser.add_argument("--stress", type=Path, default=HERE.parent / "audit" / "stress.csv")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--v749", type=Path, default=reference / "v749_masked_reveal")
    parser.add_argument("--threshold", type=Path, default=reference / "threshold")
    parser.add_argument("--affine", type=Path, default=reference.with_name("review08") / "affine_headroom.json")
    parser.add_argument("--plan-results", type=Path, default=reference / "plan")
    parser.add_argument("--confirmation", type=Path, default=reference / "confirmation")
    tests = reference / "confirmation"
    parser.add_argument("--composite", type=Path, default=tests / "composite_stop.json")
    parser.add_argument("--two-cell", type=Path, default=tests / "two_cell_stop.json")
    parser.add_argument("--sequential", type=Path, default=tests / "sequential_verification.json")
    parser.add_argument("--pilot-study", type=Path, default=tests / "pilot_variability.json")
    parser.add_argument("--nhanes-pilot-cost", type=Path,
                        default=reference.with_name("review14") / "nhanes_pilot_cost.json")
    parser.add_argument("--nested-measurement", type=Path,
                        default=reference.with_name("review14") / "nested_measurement.json")
    parser.add_argument("--nested-allocation", type=Path,
                        default=reference.with_name("review15") / "nested_allocation.json")
    parser.add_argument("--realized-measurement", type=Path,
                        default=reference.with_name("review17") / "realized_measurement.json")
    parser.add_argument("--same-wave-holdout", type=Path,
                        default=reference.with_name("review18") / "same_wave_holdout.json")
    options = parser.parse_args()
    main(options.clean, options.registry, options.stress, options.output, options.v749, options.threshold,
         options.affine, options.plan_results, options.confirmation, options.composite, options.two_cell,
         options.sequential, options.pilot_study, options.nhanes_pilot_cost, options.nested_measurement,
         options.nested_allocation, options.realized_measurement, options.same_wave_holdout)
