"""Rebuild two summaries and nine repository figures from aggregate data in isolation."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from statistics import mean

ROOT = Path(__file__).resolve().parent
# Repository figure ID -> original plot function and file stem.
PLOTS = {
    3: ("decomposition", "fig3_gain_decomposition"),
    4: ("shift", "fig6_leave_family_out"),
    6: ("failures", "fig9_failures"),
    7: ("controls", "fig5_controls"),
    8: ("granularity", "fig11_granularity"),
    9: ("difficulty", "fig4_difficulty_vs_model_specific"),
    11: ("probe", "fig7_probe_then_route"),
    12: ("calibration_and_learning", "fig10_calibration_learning"),
}


def row(path, **match):
    with path.open(encoding="utf-8", newline="") as f:
        found = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in match.items())]
    if len(found) != 1:
        raise ValueError(f"Expected one row in {path.name} for {match}")
    return found[0]


def check(label, value, expected):
    digits = len(expected.partition(".")[2])
    if f"{value:.{digits}f}" != expected:
        raise ValueError(f"{label}: expected {expected}, found {value}")
    print(f"  {label:<38} {expected}")


def main_results(study):
    post = study / "posthoc/outputs"
    saved = json.loads((post / "summary.json").read_text())
    for dataset, gain, pct, p4, p52 in [
        ("sprout", "0.0329", "74", "0.030", "0.18"),
        ("routerbench", "0.0345", "68", "0.022", "0.11"),
    ]:
        d = study / "results" / dataset
        with (d / "decomposition.csv").open(encoding="utf-8") as f:
            data = [r for r in csv.DictReader(f) if r["method"] == "mlp"]
        if sorted(int(float(r["seed"])) for r in data) != list(range(5)):
            raise ValueError(f"{dataset}: expected MLP seeds 0 through 4")
        full = mean(float(r["q_query_c_query"]) for r in data)
        base = mean(float(r["q_bench_c_bench"]) for r in data)
        table = float(row(d / "main_summary.csv", method="mlp")["gain_mean"])
        for a, b in zip([full, base, full - base], saved[dataset]["F, B, F-B"], strict=True):
            if not math.isclose(a, b, abs_tol=1e-7):
                raise ValueError(f"{dataset}: inconsistent decomposition")
        check(dataset + " MLP gain", table, gain)
        check(dataset + " gain from five seeds", full, gain)
        check(dataset + " retained (%)", 100 * base / full, pct)
        target = dict(dataset=dataset, loss="mlp_regret")
        t = row(post / "h3_tests.csv", **target)
        check(dataset + " regret Holm (4)", float(t["holm4_p_norm"]), p4)
        check(dataset + " seed sensitivity", float(t["holm4_p_seed_and_query"]), "0.13")
        wide = row(post / "h3_family52_direct.csv", **target)
        check(dataset + " regret Holm (52)", float(wide["holm52"]), p52)
    ft = row(study / "results/sprout/finetune.csv", contrast="fine-tuned - frozen MLP")
    check("SPROUT fine-tuning difference", float(ft["diff"]), "-0.0002")


def extension_results(numbers):
    x = json.loads(numbers.read_text())
    if len(x["families"]) != 6 or sum(r["n"] for r in x["families"].values()) != 6590:
        raise ValueError("Expected six families and 6,590 held-out prompts")
    for policy, held, seen in [
        ("ensemble", "0.673", "0.780"),
        ("fallback_novelty_p10", "0.706", "0.777"),
        ("global_prior", "0.711", "0.739"),
    ]:
        check(policy + " held out", x["mean"][policy]["unseen"], held)
        check(policy + " seen", x["mean"][policy]["seen"], seen)
    for key, expected in [("mean", "0.034"), ("mean_without_musr", "0.011"),
                          ("prompt_weighted", "0.009")]:
        check("fallback gain " + key, x["novelty_p10_gain"][key], expected)


def run(folder, *args):
    result = subprocess.run(
        [sys.executable, "-B", *args], cwd=folder,
        env=dict(os.environ, MPLBACKEND="Agg"), text=True, stdout=subprocess.PIPE,
    )
    if result.returncode:
        raise SystemExit(f"{args[0]} exited with code {result.returncode}\n{result.stdout}")


def rebuild(tmp):
    study = ROOT / "main_study"
    # The original scripts read results relative to their working directory.
    # Stage only approved aggregate formats. No raw datasets or predictions.
    dirs = ["results", "results/sprout", "results/routerbench", "posthoc/outputs"]
    metadata = {"checks_repo.json", "summary.json", "training_logs.json", "latency_cloud.json"}
    for sub in dirs:
        folder = tmp / sub
        folder.mkdir(parents=True, exist_ok=True)
        for path in (study / sub).iterdir():
            if path.name in metadata or path.suffix == ".csv":
                shutil.copyfile(path, folder / path.name)
    print("Main study | saved estimates and five-seed consistency")
    main_results(tmp)
    run(tmp, study / "scripts/12_summary.py")
    run(tmp, study / "posthoc/make_tables.py")
    run(tmp, study / "scripts/10_figures.py", *(v[0] for v in PLOTS.values()))
    checks = tmp / "reliability_checks"
    checks.mkdir()
    for name in ["verify_reliability.py", "fig_reliability.py"]:
        shutil.copyfile(ROOT / "reliability_checks" / name, checks / name)
    inputs = tmp / "reliability_extension/results"
    inputs.mkdir(parents=True)
    for name in ["fallback.json", "lodo.json"]:
        shutil.copyfile(ROOT / "reliability_extension/results" / name, inputs / name)
    run(checks, "verify_reliability.py")
    numbers = checks / "reliability_numbers.json"
    print("Extension | aggregate AIQ only, no per-prompt checks")
    extension_results(numbers)
    run(checks, "fig_reliability.py")
    out = tmp / "report"
    (out / "figures").mkdir(parents=True)
    for src in [tmp / "results/RESULTS_SUMMARY.md", tmp / "posthoc/REVISED_NUMBERS.md", numbers]:
        shutil.copyfile(src, out / src.name)
    charts = {i: tmp / "figures" / name for i, (_, name) in PLOTS.items()}
    charts[5] = checks / "fig12_reliability"
    for i, stem in charts.items():
        for suffix, prefix in [(".png", b"\x89PNG"), (".pdf", b"%PDF")]:
            src = stem.with_suffix(suffix)
            if not src.is_file() or not src.read_bytes().startswith(prefix):
                raise ValueError(f"Missing or invalid repository figure {i}: {src.name}")
            shutil.copyfile(src, out / "figures" / f"figure-{i:02d}{suffix}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New output directory, e.g. build/report")
    dest = parser.parse_args().output
    if dest and dest.exists():
        parser.error("Output already exists. Choose a new directory.")
    with tempfile.TemporaryDirectory() as folder:
        report = rebuild(Path(folder))
        if dest:
            shutil.copytree(report, dest)
            print(f"Saved {dest}")
    print("Passed. Rebuilt two summaries, one aggregate JSON and nine figures (PDF + PNG).")


if __name__ == "__main__":
    main()
