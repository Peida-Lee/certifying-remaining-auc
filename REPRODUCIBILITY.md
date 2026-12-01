# Reproduce the AUC certificate study

The manuscript reports upper confidence bounds on the available AUC gain above a frozen score. This package includes the estimators, fixed simulation and verification protocols, figure and table generator, and summary results. Experiments run on one local CPU process at a time. The evaluation run took several minutes, principally for the registry simulations.

## One-command evaluation

The standalone evaluation was checked with Python 3.14.3 and the versions listed in `requirements.txt`. Install them in a virtual environment and run the evaluation below. Add `--fetch` to download just the missing public NHANES files, or point `--source` at the directory holding them.

```console
python -m pip install -r requirements.txt
python reproduce.py --fetch --output reproduced
```

A qualification run uses fewer replicates for the main clean-label and registry experiments. The sparse and imbalanced stress panel uses the same replicate count in both modes. The threshold experiment, solver comparison, and manuscript exhibit build run in evaluation mode.

```console
python reproduce.py --stage qualification --output qualification
```

### Outputs

| Path within the output directory | Contents |
|---|---|
| `clean/blinded_counts.npz` | Counts and frozen input scores passed to the confirmed-label estimators |
| `clean/certificates.npz` | All simulated upper bounds, including the designated common subset of 192 exact projection comparisons per size |
| `clean/metrics.csv` and `clean/summary.json` | Gain, empirical coverage, stop counts, and bounds after scoring the blinded outputs |
| `verification/metrics.csv` and `verification/summary.json` | Allocation, coverage, stopping and bound widths for each fixed registry, protocol, and budget |
| `verification/*_replicates.npz` | Paired verification-replicate results. The columns are direct bound, separated bound, hybrid bound, and number of eligible orders. Keys ending in `_stop` record the three corresponding stopping decisions |
| `stress.csv` | Results for ties, zero cells, sample imbalance, and gain just above the threshold |
| `numeric_checks.json` | Exhaustive hypergeometric inversion, integer projection and signed contrast checks, plus a one-person minority stress test |
| `score_dtype_checks.json` | Score comparison regressions against independent case–control pair counts |
| `count_regression.json` | Integer-representation checks and exact false-stop probability across all feasible verification results of a fixed registry |
| `threshold_boundary/` | Complete cell tables, verified-record allocations, coverage, and stops for the paired designs around the 0.01 cutoff. Replicate arrays follow the same column convention as the other registry results |
| `vertex_and_threshold/summary.json` | Small-table enumeration, NHANES endpoint comparisons and timings, and fixed-prevalence threshold examples |
| `affine_headroom.json` | Common-total upper bounds and enumeration checks. Regenerated in evaluation mode with `--census` |
| `plan_checks/` | Input-channel audits, exact small-design comparators, information-matched baselines, and the four measurement protocols |
| `confirmation/` | Fixed total-cost comparisons, the disjoint NHANES pilot-cost and nested measurement experiments, exact two-world and composite-null power, the two-cell test and its inverted upper bound, sequential verification, independent pilot redraws, exhaustive small-audit coverage, and the Census challenger with `--census` |
| `manuscript_exhibits/` | Generated LaTeX and the PDF figure for the manuscript |

To regenerate the manuscript tables and figure from a completed run, pass the result paths and an output directory to `manuscript/build_results.py`. The evaluation command already writes these files to `manuscript_exhibits/`. Evaluation mode certifies and scores the archived clean-label counts from the reported experiment. These synthetic counts preserve the original draws across multinomial implementations. The other simulations use the recorded seeds and pinned dependencies. Timings reflect the machine used for each run.

## How the data are used

- `audit/blind_protocol.json` fixes the case/control sample sizes, seeds, thresholds, and comparison subset. `audit/blind_audit.py` exposes separate `generate`, `certify`, and `evaluate` commands. The evaluation pipeline copies the original synthetic `blinded_counts.npz` and only then runs certification and scoring. For a new set of simulated counts run `python audit/blind_audit.py generate evaluation new_clean_run`. The manuscript gives both original frozen coefficient vectors.
- `audit/verification_protocol.json` fixes the simulated finite table, the person-level public survey split, repeated-reading rules, strata, verification budgets, and allocation algorithm. The estimator receives the ordinary counts and the number of verified positive reference labels in each cell. It runs without a file of individual labels.
- `audit/threshold_boundary_protocol.json` fixes the label exchange within one proxy stratum, the shared random reveal orders, the budgets, and the primary stopping rule. Its coverage targets apply to each fixed audit budget.
- All five NHANES files are public 2017–2018 CDC materials in XPORT format. Join by unique `SEQN`. The analysis uses fixed eligible records from the held-out frame and reports design-based inference conditional on them. The laboratory indicator is the reference outcome for this experiment.

[Demographics](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm) · [Diabetes questionnaire](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DIQ_J.htm) · [Auscultatory blood pressure](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPX_J.htm) · [Oscillometric blood pressure](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPXO_J.htm) · [Glycohemoglobin](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/GHB_J.htm)

## Rebuild the threshold experiment and solver comparison

~~~console
python audit/threshold_boundary.py reproduced/threshold_boundary
python audit/vertex_and_threshold.py reproduced/vertex_and_threshold --source sources/nhanes_2017_2018
~~~

The threshold script uses the simulated protocol alone. The vertex comparison uses the same public NHANES inputs as the main verification experiment. Reference summaries are in `audit/review12/threshold/` and `audit/review09/vertex/`. The direct and hybrid entry points accept optional `case_limits=(minimum, maximum)` in units of total cases alongside stratum-specific limits. Pass `stop_at="0.01"` to receive a separate stopping flag. Direct projection appends it to its usual three fields and the hybrid returns a pair of reported bound and flag. Exact projections include equality at the rational threshold. The reported interval endpoints are rounded outward.

## Additional experiments

These commands can run independently of the main simulations. The input-channel panel enumerates the binomial sampling law. The exact-design comparisons use small registry allocations and a declared multinomial lattice. The published-method adaptations share the same observations, support, and error budget within each information regime. Four NHANES protocols share one frozen participant split.

~~~console
python audit/score_dtype_check.py reproduced/score_dtype_checks.json
python audit/count_regression.py reproduced/count_regression.json
python audit/measurement_study.py reproduced/plan_checks/measurement_evaluation.json
python audit/exact_benchmarks.py reproduced/plan_checks/exact_benchmarks_evaluation.json
python audit/prior_method_comparisons.py reproduced/plan_checks/prior_method_evaluation.json
python audit/nhanes_protocol_audit.py reproduced/plan_checks/nhanes_protocol_evaluation.json --source sources/nhanes_2017_2018
python audit/cost_confirmation.py reproduced/confirmation/cost_confirmation.json
python audit/threshold_power_ceiling.py reproduced/threshold_boundary/summary.json reproduced/confirmation/two_world_power_ceiling.json
python audit/exact_stop_audit.py reproduced/confirmation/exact_small_registry_risk.json
python audit/composite_stop_audit.py reproduced/confirmation/composite_stop.json
python audit/two_cell_stop.py reproduced/threshold_boundary/summary.json reproduced/confirmation/two_cell_stop.json
python audit/sequential_verification.py reproduced/threshold_boundary/summary.json reproduced/confirmation/sequential_verification.json --source sources/nhanes_2017_2018
python audit/pilot_variability.py reproduced/threshold_boundary/summary.json reproduced/confirmation/pilot_variability.json
python audit/nhanes_pilot_cost.py reproduced/confirmation/nhanes_pilot_cost.json --source sources/nhanes_2017_2018
python audit/nested_measurement.py reproduced/confirmation/nested_measurement.json --source sources/nhanes_2017_2018
python audit/nested_allocation.py reproduced/confirmation/nested_allocation.json --source sources/nhanes_2017_2018
python audit/realized_measurement.py reproduced/confirmation/realized_measurement.json --source sources/nhanes_2017_2018
python audit/same_wave_holdout.py reproduced/confirmation/same_wave_holdout.json --source sources/nhanes_2017_2018 --eligibility audit/verification_protocol.json --frozen reproduced/confirmation/realized_measurement.json --plan audit/review18/same_wave_plan.json
~~~

The composite-null study uses the quotas and tolerances in `audit/composite_stop_protocol.json`. Its randomized minimax results are checked with rational primal and dual bounds. The two-cell study assumes that all other cells have already been fully verified and that the remaining case subtotal is known. The reported total includes the fully verified cells.

The sequential study fixes the rule for choosing batches before evaluation in `audit/sequential_verification_protocol.json`. At each stage it chooses quotas using verified outcomes and draws uniformly without replacement within each chosen cell. The reported first-stop counts and joint coverage refer to an entire reveal path. The same protocol also reproduces an exact counterexample for repeated use of a fixed-look test.

The pilot study uses the 128 independent pilot redraws in `audit/pilot_variability_protocol.json`. Every pilot shares the original mask paths. The summary reports stop distributions across pilots and a descriptive bootstrap that resamples pilots and mask paths separately. The no-pilot proxy rule uses only the ordinary cell counts and frozen ranks. It allocates the same proportional base as the pilot-targeted rules and uses the remaining labels for states involved in proxy-rate reversals or ties.

The NHANES pilot-cost experiment trains each frozen score with 1,000 records from the original development roster. The other 543 development records supply separate pilot draws. The original 2,315-person audit roster is held fixed. Each policy spends the same total on new reference labels, and a purchased pilot reduces its verification allocation by the number of labels purchased. Targeting can use common training labels, purchased labels, or both. Each of eight pilot draws is paired with 64 verification paths. The protocol fixes the budgets and seeds in `audit/nhanes_pilot_cost_protocol.json`.

The nested NHANES experiment keeps the first blood pressure group and appends a paired measurement group. It reports full-frame gains and paired interval summaries for the current-input gap, the change in Bayes AUC, and the observed gain of a frozen expanded scorer. Six preassigned looks use a $0.05$ total error budget per protocol. The reference file contains coverage counts for the confidence and deterministic completion ranges, plus exhaustive checks on small tables. `audit/nested_measurement_protocol.json` specifies the comparison pairs and reveal schedule.

The nested allocation experiment compares equal and proportional quotas at the same budgets for the oscillometric baseline with the paired auscultatory measurement. Both rules and every look share the reported joint error budget. Two sets of 512 masks compare quota effects on the same retained frame. The output also includes an integer label completion that achieves the sharp original-input endpoint in the first proportional mask at 90 percent verification, and the equal-allocation observations that exclude it.

The realized-gain experiment selects a pooling weight in five development-only folds, freezes 18 risk scores, and compares their AUC with the best ordering of the six original-input states. It checks both endpoints at 90 percent label verification and the exact gain after full reveal. The same-wave replay uses the frozen scores on 151 previously unused people who were excluded for incomplete repeat readings. It uses the saved randomization in `audit/review18/same_wave_plan.json`, which identifies participants by aliases in sorted public roster order.

## Apply the frozen measurement comparison in an independent cohort

Use a disjoint cohort with the same paired protocols. The unlabelled `roster.csv` has exactly `id,age,osc_sbp1,ausc_sbp1,diq010`. Systolic readings are in mmHg, and the original questionnaire codes are 1, 2 and 3. Use a unique stable ID per person. The two outcome files have exactly `id,hba1c`, with HbA1c in percent units. Keep the complete reference outcomes from the analyst who calculates the sampled certificate. Save the roster and quotas first. Then run `lock` once to generate an independent seed from operating-system entropy and draw the within-cell sample. Save that plan and use its IDs for verification. Each plan contains the roster digest, seed and selected IDs.

```console
python audit/external_realized_gain.py freeze-roster roster.csv audit/verification_protocol.json audit/review17/realized_measurement.json external_cohort locked_roster.json
python audit/external_realized_gain.py lock locked_roster.json locked_plan.json
python audit/external_realized_gain.py certify locked_plan.json selected_labs.csv sampled_certificate.json
python audit/external_realized_gain.py unblind locked_plan.json sampled_certificate.json all_labs.csv full_result.json
```

Save the plan before verifying the selected people and save the certificate before full outcome access. To replay an audit, use the saved plan with `certify` and `unblind`. The last command checks the sampled outcomes against the earlier certificate and reports the exact added-measurement gain over the best coarse ranking. Confirmation requires the lower endpoint and the full gain to exceed 0.01. The repository contains scripts for public-data analyses, aggregate results, the alias-based replay plan, and the code for a new cohort.

## Rebuild the masked Census audit

Both frozen 16-term scorers, paired controls, the binary interaction dictionary, and the evaluation row assignments are included. The raw training-release records come from UCI Census-Income (KDD). The archive used for the experiment is `census-income-kdd.zip` with SHA-256 `54fd206becffcfaf099544c3938c681d64a65709800c94c00a4fba0a00df10c9`. With an already downloaded copy, run the four commands below. These regenerate only the Census masking results and require no NHANES files.

```console
python audit/replay_v749_frames.py census-income-kdd.zip v749_replay
python audit/v749_masked_reveal.py release v749_replay
python audit/v749_masked_reveal.py certify v749_replay
python audit/v749_masked_reveal.py evaluate v749_replay
python audit/affine_headroom.py affine_headroom.json --data v749_replay
```

The evaluation stage writes `summary.json` and `trajectories.csv` for comparison with the included references. The certified stage consumes frozen scores, case totals, and each stage's disclosed label file. The full labels enter the separate evaluation stage. The joint statistical intervals target uniform random verification. Deterministic completion bounds also accommodate the two score-ordered reveal paths. The last command recomputes the affine bound on the same masks and checks it by exhaustive enumeration on small tables. Append `--census census-income-kdd.zip` to `reproduce.py` to include both Census analyses in the complete workflow.

[UCI data and documentation](https://archive.ics.uci.edu/dataset/117/census+income+kdd) · [Public download](https://archive.ics.uci.edu/static/public/117/census+income+kdd.zip)

## Apply a bound to another small discrete audit

For independent confirmed case and control samples, call the functions in `audit/clean_bounds.py` with the two count vectors and a frozen value for each declared input state. For a known registry, pass the state-by-proxy counts and sampled reference counts to `hypergeometric_limits` in `audit/registry.py`. The direct projection combines the resulting simultaneous limits with any known proxy-stratum totals. Both entry points give half credit to tied scores. The registry profile uses exact count products before converting the upper endpoint to a conservatively rounded float. Use `stopping_cutoff` to compare that upper endpoint with a decimal tolerance. The supplied implementation enumerates strict orders for up to eight states in the clean-label analysis and uses compatible-order enumeration in the registry analysis.

The registry verifies both sides of each hypergeometric limit by counting combinations in integer arithmetic when the smaller of the verified and unverified groups has at most 4,096 records. With larger sampled groups it returns conservative integer limits from the sample or complement Hoeffding bound.
