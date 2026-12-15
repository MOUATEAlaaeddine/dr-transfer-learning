"""Regenerate validation-only figures from saved fold predictions and epoch histories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drtl.config import PROJECT_ROOT, load_config
from drtl.data import load_splits
from drtl.evaluate import run_metrics, summarize
from drtl.plots import plot_confusion, plot_curves
from drtl.results import REAL_STATUS, expected_run_ids, file_hash, load_runs

FOLDS = (0, 1, 2)


def _save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _distribution(splits, names, out):
    cv = splits[splits["split"] == "cv"]
    train = cv[cv["fold"] != FOLDS[0]]
    cv_counts = cv["label"].value_counts().reindex(range(len(names)), fill_value=0)
    test_counts = splits.loc[splits["split"] == "test", "label"].value_counts().reindex(cv_counts.index, fill_value=0)
    train_counts = train["label"].value_counts().reindex(cv_counts.index, fill_value=0)
    balance = pd.DataFrame({"grade": names, "cv_images": cv_counts, "test_images": test_counts,
                            "fold0_training_images": train_counts,
                            "expected_balanced_draws_per_epoch": len(train) / len(names)})
    balance.to_csv(out / "data_balance.csv", index=False)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    x = np.arange(len(names))
    left.bar(x, cv_counts, color="#225e86", label="Cross-validation pool")
    left.bar(x, test_counts, bottom=cv_counts, color="#8eb8d0", label="Frozen test")
    left.set(title="Unique images by grade", ylabel="Images")
    left.legend(fontsize=9)
    right.bar(x - .2, train_counts, .4, label="Original exposure", color="#225e86")
    right.bar(x + .2, balance["expected_balanced_draws_per_epoch"], .4, label="Balanced sampler (expected)",
              color="#138778")
    right.set(title="Fold 0 training exposure", ylabel="Draws per epoch")
    right.legend(fontsize=9)
    for ax in (left, right):
        ax.set_xticks(x, names, rotation=25, ha="right")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    _save(fig, out / "class_balance.png")


def _configuration_figures(group, source, splits, names, out):
    all_labels, all_probs = [], []
    for run in group.sort_values("fold").itertuples():
        predictions = pd.read_csv(source / run.predictions_file)
        truth = splits.loc[(splits["split"] == "cv") & (splits["fold"] == run.fold), "label"].to_numpy()
        labels = predictions["label"].to_numpy(dtype=int)
        if not np.array_equal(labels, truth):
            raise ValueError(f"{run.run_id} saved labels differ from the frozen validation fold")
        probs = predictions[[f"prob_{i}" for i in range(len(names))]].to_numpy(dtype=float)
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1, atol=1e-5):
            raise ValueError(f"{run.run_id} has invalid probabilities")
        all_labels.append(labels)
        all_probs.append(probs)
    labels, probs = np.concatenate(all_labels), np.concatenate(all_probs)
    model, strategy = group.iloc[0][["model", "strategy"]]
    ids = ", ".join(map(str, sorted(group["fold"])))
    caption = f"{model} · {strategy.replace('_', ' ')} · validation folds {ids} · n={len(labels)}"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    plot_confusion(axes, labels, probs.argmax(1), names)
    fig.suptitle(caption)
    _save(fig, out / f"confusion__{model}__{strategy}.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    plot_curves(axes, labels, probs, names)
    fig.suptitle(caption)
    _save(fig, out / f"curves__{model}__{strategy}.png")


def _histories(runs, checkpoints, out):
    available = []
    for run in runs.itertuples():
        path = checkpoints / run.run_id / "history.csv"
        if not path.is_file():
            continue
        history = pd.read_csv(path)
        if len(history) != run.epochs_run:
            continue
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        left.plot(history["epoch"], history["train_loss"], label="Training")
        left.plot(history["epoch"], history["val_loss"], label="Validation")
        left.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
        left.legend()
        right.plot(history["epoch"], history["val_f1_macro"], color="#138778")
        right.axvline(run.best_epoch, linestyle="--", color="#778997", label="Selected checkpoint")
        right.set(xlabel="Epoch", ylim=(0, 1), ylabel="Validation macro F1")
        right.legend()
        fig.suptitle(run.run_id.replace("__", " · "))
        _save(fig, out / f"history__{run.run_id}.png")
        available.append(run.run_id)
    return available


def generate(source, out, checkpoints):
    cfg = load_config()
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    split_path = PROJECT_ROOT / cfg["data"]["splits_file"]
    splits = load_splits(split_path)
    names = cfg["data"]["class_names"]
    expected = {rid for rid in expected_run_ids(cfg) if int(rid.rsplit("fold", 1)[1]) in FOLDS}
    runs = load_runs(source)
    runs = runs[(runs["status"] == REAL_STATUS) & runs["run_id"].isin(expected)]
    if runs.empty:
        raise ValueError("No completed validation runs were found")
    if runs["run_id"].duplicated().any():
        raise ValueError("Duplicate run IDs")
    if set(runs["splits_hash"]) != {file_hash(split_path)}:
        raise ValueError("Prediction records use a different frozen split")
    if set(runs["config_hash"]) != {file_hash(PROJECT_ROOT / "configs" / "default.yaml")}:
        raise ValueError("Prediction records use a different config")
    if set(runs["seed"]) != {cfg["seed"]} or set(runs["amp"]) != {False}:
        raise ValueError("Prediction records use a different seed or precision")
    metrics = run_metrics(source, runs)
    metrics.to_csv(out / "per_fold_metrics.csv", index=False)
    summary = summarize(metrics, len(FOLDS))
    summary.to_csv(out / "validation_summary.csv", index=False)
    groups = list(runs.groupby(["model", "strategy"]))
    for _, group in groups:
        _configuration_figures(group, source, splits, names, figures)
    histories = _histories(runs, checkpoints, figures)
    _distribution(splits, names, figures)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for (model, strategy), group in metrics.groupby(["model", "strategy"]):
        group = group.sort_values("fold")
        ax.plot(group["fold"], group["f1_macro"], marker="o", label=f"{model} · {strategy.replace('_', ' ')}")
    ax.set(title="Validation macro F1 by fold", xlabel="Validation fold", ylabel="Macro F1",
           xticks=FOLDS, ylim=(0, 1))
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=8)
    ax.grid(alpha=.2)
    _save(fig, figures / "macro_f1_by_fold.png")
    meta = {"verified_runs": len(runs), "expected_runs": len(expected),
            "missing": sorted(expected - set(runs["run_id"])), "available_histories": histories,
            "shown_configurations": len(groups)}
    (out / "coverage.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(runs)}/{len(expected)} runs, {len(groups)} confusion/curve pairs, {len(histories)} epoch histories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "results" / "runs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "retinalens-report")
    parser.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()
    generate(args.runs_dir, args.output_dir, args.checkpoints_dir)
