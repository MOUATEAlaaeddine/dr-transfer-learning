"""Step 7: select, then evaluate once on the frozen test set. Run after the CV grid.

    python scripts/final_evaluation.py

1. results/summary.csv from the validation folds (drtl.evaluate).
2. Selection on validation only: best strategy of each model by mean macro F1.
3. For each selected configuration, the chosen fold checkpoints predict the test set; their averaged
   probabilities are the declared final model. Single-fold test scores are also
   reported (mean ± std) to show the spread.
4. Robustness: macro F1 on test images degraded by blur, under-exposure, noise and JPEG (levels 1–4).
5. Cost: parameters, weight file size, CPU inference time per image.
Outputs: results/final_test.csv, results/robustness.csv, results/cost.csv, results/figures/*.png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchvision import transforms as T

from drtl import evaluate
from drtl.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from drtl.data import CACHE_INFO, FundusDataset, load_splits, make_test_loader
from drtl.fixtures import SYNTHETIC_SOURCE
from drtl.plots import plot_confusion, plot_curves
from drtl.results import REAL_STATUS, expected_run_ids, file_hash, load_runs, merge_runs, run_id
from drtl.robustness import KINDS, degrade
from drtl.run import on_kaggle
from drtl.train import load_best, predict
from drtl.transforms import build_eval_transform
from drtl.utils import get_device

RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"


def checkpoint(rid: str, root: Path) -> Path:
    return root / rid / "best.pt"


def image_root(config) -> Path:
    cache = PROJECT_ROOT / "data" / "cache" / str(config["data"]["image_size"])
    return cache if (cache / CACHE_INFO).is_file() else PROJECT_ROOT / config["data"]["root"]


def check_validation_predictions(directory, runs, splits, num_classes):
    """Verify that each CSV corresponds to its declared validation fold."""
    labels_by_fold = {
        fold: rows["label"].to_numpy()
        for fold, rows in splits[splits["split"] == "cv"].groupby("fold")
    }
    probability_columns = [f"prob_{index}" for index in range(num_classes)]
    for run in runs.itertuples():
        if run.run_id != run_id(run.model, run.strategy, run.fold):
            raise ValueError(f"{run.run_id}: model, strategy or fold does not match its ID")
        predictions = pd.read_csv(directory / run.predictions_file)
        if not np.array_equal(predictions["label"].to_numpy(), labels_by_fold[run.fold]):
            raise ValueError(f"{run.run_id}: saved labels differ from the frozen validation fold")
        if [column for column in predictions if column.startswith("prob_")] != probability_columns:
            raise ValueError(f"{run.run_id}: invalid probability columns")
        probs = predictions[probability_columns].to_numpy(dtype=float)
        if (not np.isfinite(probs).all() or (probs < 0).any()
                or not np.allclose(probs.sum(axis=1), 1, atol=1e-5)):
            raise ValueError(f"{run.run_id}: invalid validation probabilities")


def check_checkpoint(path, run, config, expected_values):
    """Check selected checkpoint metadata without loading weights into RAM."""
    metadata = torch.load(path, map_location="meta", weights_only=True, mmap=True)["metadata"]
    expected = {"run_id": run.run_id, "timm_name": config["models"][run.model],
                "config_hash": expected_values["config_hash"], "splits_hash": expected_values["splits_hash"],
                "class_names": config["data"]["class_names"], "image_size": config["data"]["image_size"]}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"{path}: checkpoint {key} differs from the selected run")


def load_reported_validation(path, expected_values, expected_ids, missing_ids):
    """Read published fold macro F1 values without substituting for saved predictions."""
    if path is None:
        return [], None
    document = json.loads(path.read_text(encoding="utf-8"))
    if any(document.get(key) != expected_values[key] for key in ("config_hash", "splits_hash")):
        raise SystemExit("Reported validation uses a different config or frozen split.")
    source = document.get("source_url", "")
    if not isinstance(source, str) or not source.startswith("https://"):
        raise SystemExit("Reported validation needs an HTTPS source URL.")
    reported = []
    for rid, score in document["runs"].items():
        if rid not in expected_ids or isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
            raise SystemExit(f"Invalid reported validation result for {rid}.")
        if rid in missing_ids:
            model, strategy, fold = rid.split("__")
            reported.append({"run_id": rid, "model": model, "strategy": strategy,
                             "fold": int(fold.removeprefix("fold")), "f1_macro": score})
    return reported, source


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(config["data"]["n_folds"])))
    parser.add_argument("--runs-dir", type=Path, default=RESULTS / "runs",
                        help="Directory with verified run records and validation predictions")
    parser.add_argument("--checkpoints-dir", type=Path,
                        default=Path("/kaggle/working/outputs") if on_kaggle() else PROJECT_ROOT / "outputs",
                        help="Root directory of the selected checkpoints")
    parser.add_argument("--reported-validation", type=Path,
                        help="Optional cited validation macro F1 for folds whose predictions are unavailable")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify inputs without opening held-out images or writing results")
    parser.add_argument("--skip-robustness", action="store_true",
                        help="Run the clean held-out benchmark without the 16 degradation passes")
    parser.add_argument("--batch-size", type=int, default=config["training"]["batch_size"],
                        help="Images per inference batch")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Data reader subprocesses (zero is compatible with sandboxed macOS)")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto",
                        help="Compute device for held-out inference")
    args = parser.parse_args()
    folds = sorted(args.folds)
    if len(folds) < 2 or len(folds) != len(set(folds)) or folds[0] < 0 or folds[-1] >= config["data"]["n_folds"]:
        parser.error("select at least two distinct folds from the frozen split")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    runs = load_runs(args.runs_dir)
    expected = {rid for rid in expected_run_ids(config) if int(rid.rsplit("__fold", 1)[1]) in folds}
    runs = runs[(runs["status"] == REAL_STATUS) & (runs["data_source"] != SYNTHETIC_SOURCE)
                & runs["run_id"].isin(expected)]
    if runs["run_id"].duplicated().any():
        raise SystemExit("Validation inputs contain duplicate run IDs.")
    splits_path = PROJECT_ROOT / config["data"]["splits_file"]
    expected_values = {"config_hash": file_hash(DEFAULT_CONFIG), "splits_hash": file_hash(splits_path),
                       "seed": config["seed"], "data_source": config["data"]["kaggle_dataset"]}
    missing_ids = expected - set(runs["run_id"])
    reported, report_source = load_reported_validation(args.reported_validation, expected_values,
                                                       expected, missing_ids)
    missing_runs = sorted(missing_ids - {row["run_id"] for row in reported})
    missing_predictions = sorted(row.run_id for row in runs.itertuples()
                                 if not isinstance(row.predictions_file, str)
                                 or not (args.runs_dir / row.predictions_file).is_file())
    if missing_runs or missing_predictions:
        lines = [f"Validation preflight found {len(missing_runs)} missing run records "
                 f"and {len(missing_predictions)} missing prediction files."]
        lines.extend(f"Missing run record: {rid}" for rid in missing_runs)
        lines.extend(f"Missing predictions: {rid}" for rid in missing_predictions)
        raise SystemExit("\n".join(lines))
    for column, value in expected_values.items():
        if not runs[column].eq(value).all():
            raise SystemExit(f"Validation run {column} differs from the frozen project setting.")
    if len(set(runs["amp"])) != 1 or runs["amp"].isna().any():
        raise SystemExit("Validation runs use inconsistent precision settings.")
    splits = load_splits(splits_path)
    names = config["data"]["class_names"]
    check_validation_predictions(args.runs_dir, runs, splits, len(names))
    metrics = evaluate.run_metrics(args.runs_dir, runs)
    selection_metrics = metrics
    if reported:
        selection_metrics = pd.concat([metrics, pd.DataFrame(reported)], ignore_index=True)
    summary = evaluate.summarize(selection_metrics, len(folds))
    raw_counts = metrics.groupby(["model", "strategy"]).size().rename("folds_with_predictions")
    summary = summary.join(raw_counts, on=["model", "strategy"])
    summary["folds_with_predictions"] = summary["folds_with_predictions"].fillna(0).astype(int)
    summary["folds_reported_only"] = summary["folds_done"] - summary["folds_with_predictions"]
    final = evaluate.select_final_configurations(summary)
    if final.empty:
        raise SystemExit("No configuration has all its folds: finish the grid first.")
    selected_ids = {run_id(row.model, row.strategy, fold) for row in final.itertuples() for fold in folds}
    selected_runs = [row for row in selection_metrics.itertuples() if row.run_id in selected_ids]
    missing = [path for rid in sorted(selected_ids)
               if not (path := checkpoint(rid, args.checkpoints_dir)).is_file()]
    if missing:
        raise SystemExit("Missing selected checkpoints:\n" + "\n".join(map(str, missing)))
    for row in selected_runs:
        check_checkpoint(checkpoint(row.run_id, args.checkpoints_dir), row, config, expected_values)
    print(f"Verified {len(runs)} validation runs with predictions, {len(reported)} from the cited report, "
          f"and {len(selected_ids)} selected checkpoints.", flush=True)
    if args.check_only:
        return
    device = get_device() if args.device == "auto" else torch.device(args.device)
    print(f"Running held-out inference on {device} with batch size {args.batch_size}.", flush=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    merge_runs(args.runs_dir, config, RESULTS / "runs.csv")
    metrics.to_csv(RESULTS / "per_run_metrics.csv", index=False)
    summary.assign(validation_folds=",".join(map(str, folds))).to_csv(
        RESULTS / "summary.csv", index=False, float_format="%.4f")
    (RESULTS / "validation_selection.json").write_text(json.dumps(
        {"folds": folds, "runs_with_predictions": len(runs), "report_source": report_source,
         "reported_only": reported, "selected_checkpoints": sorted(selected_ids)},
        indent=2) + "\n", encoding="utf-8")
    root = image_root(config)
    loader_config = {**config, "training": {**config["training"], "num_workers": args.num_workers}}
    test_loader = make_test_loader(loader_config, splits, root, batch_size=args.batch_size)
    test_rows = splits[splits["split"] == "test"]
    labels = test_rows["label"].to_numpy()
    robust_loaders = {}
    if not args.skip_robustness:
        for kind in KINDS:
            for level in range(1, 5):
                transform = T.Compose([T.Lambda(lambda im, k=kind, l=level: degrade(im, k, l)),
                                       build_eval_transform(config["data"]["image_size"])])
                robust_loaders[kind, level] = torch.utils.data.DataLoader(
                    FundusDataset(test_rows, root, transform), batch_size=args.batch_size)

    rows, robust, cost = [], [], []
    for _, cfg in final.iterrows():
        model_key, strategy = cfg["model"], cfg["strategy"]
        fold_probs = []
        robust_probs = {condition: [] for condition in robust_loaders}
        for fold in folds:
            path = checkpoint(run_id(model_key, strategy, fold), args.checkpoints_dir)
            model = load_best(path)["model"].to(device)
            prediction = predict(model, test_loader, device)
            if not np.array_equal(prediction["labels"], labels):
                raise ValueError(f"{path}: predictions differ from the frozen test label order")
            fold_probs.append(prediction["probs"])
            if not args.skip_robustness:
                for condition, loader in robust_loaders.items():
                    robust_probs[condition].append(predict(model, loader, device)["probs"])
            if fold == folds[0]:
                cost.append(_cost(cfg, model.cpu(), path, config["data"]["image_size"]))
            del model
            print(f"{model_key}/{strategy} fold {fold}: {len(labels)} test predictions", flush=True)
        ensemble = np.mean(fold_probs, axis=0)
        m = evaluate.compute_metrics(labels, ensemble, len(names))
        single = pd.DataFrame([{k: evaluate.compute_metrics(labels, p, len(names))[k] for k in evaluate.METRICS}
                               for p in fold_probs])
        rows.append({"model": model_key, "strategy": strategy, "test_images": m["n"],
                     **{f"test_{k}": m[k] for k in evaluate.METRICS},
                     **{f"single_fold_{k}_mean": single[k].mean() for k in evaluate.METRICS},
                     **{f"single_fold_{k}_std": single[k].std() for k in evaluate.METRICS},
                     "val_f1_macro_mean": cfg["f1_macro_mean"], "absent_classes": m["absent_classes"],
                     "validation_folds": ",".join(map(str, folds))})
        pd.DataFrame(ensemble, columns=[f"prob_{i}" for i in range(len(names))]).assign(
            label=labels, image_id=test_rows["image_id"].to_numpy()).to_csv(
            RESULTS / f"final_test_predictions_{model_key}.csv", index=False, float_format="%.6f")
        _figures(model_key, strategy, labels, ensemble, names, len(folds))

        for (kind, level), probabilities in robust_probs.items():
            f1 = evaluate.compute_metrics(labels, np.mean(probabilities, axis=0), len(names))["f1_macro"]
            robust.append({"model": model_key, "strategy": strategy, "kind": kind, "level": level,
                           "f1_macro": f1, "f1_drop": m["f1_macro"] - f1})
        print(f"{model_key}/{strategy}: test macro F1 {m['f1_macro']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(RESULTS / "final_test.csv", index=False, float_format="%.4f")
    pd.DataFrame(cost).to_csv(RESULTS / "cost.csv", index=False)
    if robust:
        rob = pd.DataFrame(robust)
        rob.to_csv(RESULTS / "robustness.csv", index=False, float_format="%.4f")
        _robustness_figure(rob)
    print(json.dumps({"final": [r["model"] + "/" + r["strategy"] for r in rows]}, indent=2))


def _cost(cfg, cpu_model, path, image_size):
    """Benchmark one image at a time on CPU, using the first selected fold."""
    x = torch.randn(1, 3, image_size, image_size)
    with torch.no_grad():
        for _ in range(3):
            cpu_model(x)
        start = time.perf_counter()
        for _ in range(20):
            cpu_model(x)
    return {"model": cfg["model"], "strategy": cfg["strategy"],
            "params_total": int(cfg["params_total"]),
            "params_trainable": int(cfg["params_trainable"]) if pd.notna(cfg["params_trainable"]) else None,
            "weights_mb": round(path.stat().st_size / 1e6, 1),
            "cpu_ms_per_image": round((time.perf_counter() - start) / 20 * 1000, 1),
            "train_minutes_per_fold": round(cfg["train_minutes_mean"], 1)}


def _figures(model_key, strategy, labels, probs, names, n_folds):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    plot_confusion(axes[0], labels, probs.argmax(1), names)
    plot_curves(axes[1], labels, probs, names)
    fig.suptitle(f"{model_key} · {strategy} · {n_folds}-fold ensemble · frozen test")
    fig.savefig(FIGURES / f"test_{model_key}.png", dpi=150)
    plt.close(fig)


def _robustness_figure(rob):
    fig, axes = plt.subplots(1, len(KINDS), figsize=(4 * len(KINDS), 3.4), sharey=True)
    for ax, kind in zip(axes, KINDS):
        for model, g in rob[rob["kind"] == kind].groupby("model"):
            ax.plot(g["level"], g["f1_macro"], marker="o", label=model)
        ax.set(title=kind, xlabel="level", xticks=[1, 2, 3, 4])
    axes[0].set_ylabel("test macro F1"); axes[-1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "robustness.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
