"""Measure equal-weight ensembling using the saved out-of-fold validation predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drtl.config import PROJECT_ROOT, load_config
from drtl.data import load_splits
from drtl.ensemble import ENSEMBLE_FOLDS, ENSEMBLE_MODELS
from drtl.evaluate import compute_metrics
from drtl.plots import plot_confusion, plot_curves

ENSEMBLE = "Equal-weight ensemble"


def evaluate(source, out):
    config = load_config()
    names = config["data"]["class_names"]
    splits = load_splits(PROJECT_ROOT / config["data"]["splits_file"])
    rows, pooled_labels, pooled_probabilities = [], [], []
    for fold in ENSEMBLE_FOLDS:
        labels = splits.loc[(splits["split"] == "cv") & (splits["fold"] == fold), "label"].to_numpy()
        predictions = {}
        for name, rid in ENSEMBLE_MODELS.items():
            table = pd.read_csv(source / f"{rid}__fold{fold}_val_predictions.csv")
            if not np.array_equal(labels, table["label"].to_numpy()):
                raise ValueError(f"Prediction order differs for {rid} fold {fold}")
            predictions[name] = table[[f"prob_{i}" for i in range(len(names))]].to_numpy()
        predictions[ENSEMBLE] = np.mean(list(predictions.values()), axis=0)
        for name, probs in predictions.items():
            scores = compute_metrics(labels, probs, len(names))
            rows.append({"model": name, "fold": fold, "accuracy": scores["accuracy"],
                         "macro_f1": scores["f1_macro"], "qwk": scores["qwk"]})
        pooled_labels.append(labels)
        pooled_probabilities.append(predictions[ENSEMBLE])
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "ensemble_per_fold.csv", index=False)
    summary = metrics.groupby("model", sort=False)[["accuracy", "macro_f1", "qwk"]].mean()
    summary.to_csv(out / "ensemble_validation_summary.csv")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    x = np.arange(len(summary))
    ax.bar(x - .18, summary["accuracy"], width=.36, label="Accuracy", color="#225e86")
    ax.bar(x + .18, summary["macro_f1"], width=.36, label="Macro F1", color="#138778")
    ax.set(xticks=x, xticklabels=summary.index, ylim=(0, 1), title="Saved validation predictions · folds 0–2")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.savefig(figures / "ensemble_validation.png", dpi=150)
    plt.close(fig)

    labels = np.concatenate(pooled_labels)
    probs = np.concatenate(pooled_probabilities)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    plot_confusion(axes[0], labels, probs.argmax(1), names)
    plot_curves(axes[1], labels, probs, names)
    fig.suptitle("Equal-weight ensemble · pooled validation folds 0–2")
    fig.savefig(figures / "ensemble_diagnostics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "retinalens-report")
    args = parser.parse_args()
    evaluate(args.runs_dir, args.output_dir)
