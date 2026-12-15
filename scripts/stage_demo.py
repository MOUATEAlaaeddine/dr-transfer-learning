"""Build a compact RetinaLens deployment directory from the verified local artifacts."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("output/retinalens-report")
GATE_CHECKPOINT = Path("outputs/mobilenetv4__feature_extraction__fold0/best.pt")
PREDICTION_CONFIGURATIONS = (
    ("mobilenetv4", "feature_extraction"),
    ("mobilenetv4", "partial_finetuning"),
    ("mobilenetv4", "full_finetuning"),
    ("scratch_cnn", "scratch"),
)
RUN_FIELDS = ("run_id", "model", "strategy", "fold", "status", "data_source", "val_f1_macro",
              "val_accuracy", "config_hash", "splits_hash")


def verified_runs():
    runs = {}
    for directory in (ROOT / "results/demo-validation", ROOT / "outputs/demo-validation", ROOT / "results/runs"):
        for path in sorted(directory.glob("*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("status") == "completed" and row.get("data_source") not in (None, "synthetic-SIMULATED"):
                runs[row["run_id"]] = {key: row[key] for key in RUN_FIELDS}
    if not runs:
        raise ValueError("No completed validation runs found.")
    return runs


def checkpoint_selection(runs):
    chosen = []
    for model, strategy in PREDICTION_CONFIGURATIONS:
        candidates = [row for row in runs.values() if (row["model"], row["strategy"]) == (model, strategy)
                      and (ROOT / "outputs" / row["run_id"] / "best.pt").is_file()]
        if not candidates:
            raise ValueError(f"Missing verified checkpoint for {model}/{strategy}.")
        best = max(candidates, key=lambda row: (row["val_f1_macro"], -row["fold"]))
        chosen.append(Path("outputs") / best["run_id"] / "best.pt")
    return chosen


def build(destination, full=False, link_weights=False):
    runs = verified_runs()
    if full:
        checkpoints = [Path("outputs") / rid / "best.pt" for rid in sorted(runs)
                       if (ROOT / "outputs" / rid / "best.pt").is_file()]
        present = {row["model"] for rid, row in runs.items()
                   if (ROOT / "outputs" / rid / "best.pt").is_file()}
        expected = {row["model"] for row in runs.values()}
        if present != expected:
            raise ValueError(f"Full demo is missing checkpoints for {', '.join(sorted(expected - present))}.")
    else:
        checkpoints = checkpoint_selection(runs)
    figures = ROOT / REPORT / "figures"
    plots = [*sorted(figures.glob("confusion__*.png")), *sorted(figures.glob("curves__*.png")),
             figures / "class_balance.png", figures / "ensemble_validation.png"]
    sources = [Path("app/app.py"), Path("configs/default.yaml"), Path("configs/fundus_gate.json"),
               *dict.fromkeys([*checkpoints, GATE_CHECKPOINT])]
    sources += [path.relative_to(ROOT) for path in sorted((ROOT / "src/drtl").glob("*.py")) + plots]
    reported = ROOT / REPORT / "vgg19_reported_validation.json"
    if not reported.is_file():
        reported = ROOT / "results" / reported.name
    with tempfile.TemporaryDirectory(prefix=".retinalens-", dir=destination.parent) as temp:
        package = Path(temp) / "app"
        package.mkdir()
        for name in ("Dockerfile", "requirements.txt", "README.md"):
            shutil.copyfile(ROOT / "deploy" / name, package / name)
        for relative in sources:
            target = package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if link_weights and relative.suffix == ".pt":
                os.link(ROOT / relative, target)
            else:
                shutil.copyfile(ROOT / relative, target)
        demo_photo = REPORT / "demo_fundus.jpg"
        source = ROOT / demo_photo
        if not source.is_file():
            source = ROOT / "deploy/assets/demo_fundus.jpg"
        if source.is_file():
            shutil.copyfile(source, package / demo_photo)
        metadata = package / "outputs/demo-validation"
        metadata.mkdir()
        for row in runs.values():
            (metadata / f"{row['run_id']}.json").write_text(json.dumps(row) + "\n", encoding="utf-8")
        for name in ("final_test.csv", "final_test_team_ensemble.csv"):
            frozen_test = ROOT / "results" / name
            if frozen_test.is_file():
                shutil.copyfile(frozen_test, package / REPORT / name)
        robustness = ROOT / "results" / "handoff-2026-12-15" / "robustness"
        for name in ("robustness_ranking.csv", "robustness_heatmap.png"):
            artifact = robustness / name
            if artifact.is_file():
                shutil.copyfile(artifact, package / REPORT / name)
        if reported.is_file():
            raw_report = json.loads(reported.read_text(encoding="utf-8"))
            (package / REPORT / reported.name).write_text(json.dumps({"runs": raw_report["runs"]}) + "\n",
                                                         encoding="utf-8")
        package.rename(destination)
    print(f"Staged {len(checkpoints)} checkpoints and {len(runs)} validation runs in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory for the app bundle")
    parser.add_argument("--full", action="store_true", help="Stage all verified available checkpoints")
    parser.add_argument("--link-weights", action="store_true", help="Hard-link weights on this filesystem")
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists():
        parser.error(f"{destination} already exists. Choose a new directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        build(destination, args.full, args.link_weights)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
