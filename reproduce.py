"""Reproduce the experiments, numerical checks, and manuscript exhibits."""

import argparse
import json
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "audit" / "review08"
FILES = ("DEMO_J", "DIQ_J", "BPX_J", "BPXO_J", "GHB_J")
CDC_ROOT = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"


def fetch_public_files(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for stem in FILES:
        file = directory / (stem + ".xpt")
        if file.exists():
            continue
        url = CDC_ROOT + file.name
        with NamedTemporaryFile(dir=directory, prefix=stem + "-", suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            try:
                with urlopen(url, timeout=60) as response:
                    size_header = response.headers.get("Content-Length")
                    shutil.copyfileobj(response, output)
                output.close()
                if size_header and temporary.stat().st_size != int(size_header):
                    raise IOError(f"Downloaded byte count differs from Content-Length for {url}")
                temporary.replace(file)
            finally:
                output.close()
                temporary.unlink(missing_ok=True)


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def reproduce_clean(stage, output):
    if stage == "evaluation":
        output.mkdir(parents=True, exist_ok=True)
        frozen_counts = ROOT / "audit" / "evaluation" / "blinded_counts.npz"
        shutil.copyfile(frozen_counts, output / frozen_counts.name)
    else:
        run("audit/blind_audit.py", "generate", stage, output)
    for phase in ("certify", "evaluate"):
        run("audit/blind_audit.py", phase, stage, output)


def main(options):
    source = options.source.resolve()
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if options.fetch:
        fetch_public_files(source)
    missing = [stem for stem in FILES if not (source / (stem + ".xpt")).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing NHANES files in {source}: {', '.join(missing)}")
    clean = output / "clean"
    registry = output / "verification"
    stress = output / "stress.csv"
    check = subprocess.run(
        [sys.executable, str(ROOT / "audit" / "registry.py")],
        cwd=ROOT, check=True, text=True, capture_output=True,
    )
    check_data = json.loads(check.stdout)
    (output / "numeric_checks.json").write_text(json.dumps(check_data, indent=2) + "\n", encoding="utf-8")
    run("audit/score_dtype_check.py", output / "score_dtype_checks.json")
    run("audit/count_regression.py", output / "count_regression.json")
    reproduce_clean(options.stage, clean)
    run("audit/verification_study.py", options.stage, registry, "--source", source)
    run("audit/stress_clean.py", stress)
    masked = REFERENCE.with_name("review12") / "v749_masked_reveal"
    if options.census is not None:
        masked = output / "v749_masked_reveal"
        run("audit/replay_v749_frames.py", options.census.resolve(), masked)
        for phase in ("release", "certify", "evaluate"):
            run("audit/v749_masked_reveal.py", phase, masked)
    if options.stage == "evaluation":
        threshold = output / "threshold_boundary"
        run("audit/threshold_boundary.py", threshold)
        run("audit/vertex_and_threshold.py", output / "vertex_and_threshold", "--source", source)
        plan = output / "plan_checks"
        run("audit/measurement_study.py", plan / "measurement_evaluation.json")
        run("audit/exact_benchmarks.py", plan / "exact_benchmarks_evaluation.json")
        run("audit/prior_method_comparisons.py", plan / "prior_method_evaluation.json")
        run("audit/nhanes_protocol_audit.py", plan / "nhanes_protocol_evaluation.json", "--source", source)
        confirmation = output / "confirmation"
        run("audit/cost_confirmation.py", confirmation / "cost_confirmation.json")
        run("audit/threshold_power_ceiling.py", threshold / "summary.json", confirmation / "two_world_power_ceiling.json")
        run("audit/exact_stop_audit.py", confirmation / "exact_small_registry_risk.json")
        composite = confirmation / "composite_stop.json"
        two_cell = confirmation / "two_cell_stop.json"
        run("audit/composite_stop_audit.py", composite)
        run("audit/two_cell_stop.py", threshold / "summary.json", two_cell)
        sequential = confirmation / "sequential_verification.json"
        run("audit/sequential_verification.py", threshold / "summary.json", sequential, "--source", source)
        pilot = confirmation / "pilot_variability.json"
        run("audit/pilot_variability.py", threshold / "summary.json", pilot)
        nhanes_pilot = confirmation / "nhanes_pilot_cost.json"
        run("audit/nhanes_pilot_cost.py", nhanes_pilot, "--source", source)
        nested = confirmation / "nested_measurement.json"
        run("audit/nested_measurement.py", nested, "--source", source)
        nested_allocations = confirmation / "nested_allocation.json"
        run("audit/nested_allocation.py", nested_allocations, "--source", source)
        realized = confirmation / "realized_measurement.json"
        run("audit/realized_measurement.py", realized, "--source", source)
        same_wave = confirmation / "same_wave_holdout.json"
        run("audit/same_wave_holdout.py", same_wave, "--source", source,
            "--eligibility", ROOT / "audit" / "verification_protocol.json", "--frozen", realized,
            "--plan", ROOT / "audit" / "review18" / "same_wave_plan.json")
        affine = REFERENCE / "affine_headroom.json"
        if options.census is not None:
            affine = output / "affine_headroom.json"
            run("audit/affine_headroom.py", affine, "--data", masked)
            run("audit/census_cross_frame.py", options.census.resolve(), confirmation / "census_cross_frame.json")
        run(
            "manuscript/build_results.py", "--clean", clean, "--registry", registry,
            "--stress", stress, "--v749", masked, "--threshold", threshold, "--affine", affine,
            "--plan-results", plan, "--confirmation", confirmation, "--composite", composite,
            "--two-cell", two_cell, "--sequential", sequential, "--pilot-study", pilot,
            "--nhanes-pilot-cost", nhanes_pilot, "--nested-measurement", nested,
            "--nested-allocation", nested_allocations, "--realized-measurement", realized,
            "--same-wave-holdout", same_wave,
            "--output", output / "manuscript_exhibits",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "sources" / "nhanes_2017_2018")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    parser.add_argument("--stage", choices=("qualification", "evaluation"), default="evaluation")
    parser.add_argument("--fetch", action="store_true", help="Download missing public CDC files.")
    parser.add_argument("--census", type=Path, help="Rebuild the masked Census audit from census-income-kdd.zip.")
    main(parser.parse_args())
