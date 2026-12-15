"""Evaluate the locked RetinaLens classifiers under the 16 specified image degradations."""

from __future__ import annotations

import argparse
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from drtl.config import PROJECT_ROOT
from drtl.evaluate import compute_metrics
from drtl.robustness import KINDS, LEVELS, degrade
from drtl.train import load_best
from drtl.transforms import build_eval_transform
from handoff_common import ARTIFACTS, FOLDS, LABELS, TEAM, checkpoints, clean_probabilities, frozen_inputs, save_csv


@torch.inference_mode()
def evaluate_condition(models, paths, transform, seed, kind, level, batch_size, device):
    predictions = [[] for _ in models]
    for start in range(0, len(paths), batch_size):
        transformed = []
        for offset, path in enumerate(paths[start:start + batch_size]):
            with Image.open(path) as image:
                sample = degrade(image, kind, level, seed=seed + start + offset)
                transformed.append(transform(sample))
        batch = torch.stack(transformed).to(device)
        for model, pieces in zip(models, predictions):
            pieces.append(model(batch).softmax(dim=1).cpu().numpy())
    return np.stack([np.concatenate(pieces) for pieces in predictions])


def metric_row(model, kind, level, labels, fold_probs, clean_f1, validation_sd):
    metrics = compute_metrics(labels, fold_probs.mean(axis=0))
    spread = [compute_metrics(labels, probabilities)["f1_macro"] for probabilities in fold_probs]
    return {"model": model, "kind": kind, "level": level, "images": len(labels),
            "macro_f1": metrics["f1_macro"], "accuracy": metrics["accuracy"], "qwk": metrics["qwk"],
            "delta_f1": metrics["f1_macro"] - clean_f1, "test_fold_f1_sd": np.std(spread, ddof=1),
            "cv_f1_sd": validation_sd}


def figures(rows, output):
    by_model = pd.DataFrame(rows)
    for kind, block in by_model.groupby("kind", sort=False):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for model, scores in block.groupby("model", sort=False):
            ax.plot(scores["level"], scores["delta_f1"], marker="o", label=LABELS[model])
        ax.axhline(0, color="#777", linewidth=0.8)
        ax.set(xlabel="Degradation level", ylabel="Macro F1 difference from clean", title=kind.capitalize(),
               xticks=list(LEVELS[1:]))
        ax.legend(fontsize=8, ncol=2)
        fig.savefig(output / f"robustness_{kind}.png", dpi=145)
        plt.close(fig)
    table = by_model.pivot(index="model", columns=["kind", "level"], values="delta_f1")
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    limit = float(table.abs().max().max())
    image = ax.imshow(table.to_numpy(), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set(yticks=range(len(table)), yticklabels=[LABELS[key] for key in table.index],
           xticks=range(len(table.columns)), xticklabels=[f"{kind} {level}" for kind, level in table.columns])
    ax.tick_params(axis="x", labelrotation=55)
    fig.colorbar(image, ax=ax, label="Macro F1 difference from clean")
    fig.savefig(output / "robustness_heatmap.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    config, rows, clean, provenance = frozen_inputs()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    output = ARTIFACTS / "robustness"
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    labels = rows["label"].to_numpy()
    paths = [PROJECT_ROOT / config["data"]["root"] / path for path in rows["path"]]
    transform = build_eval_transform(config["data"]["image_size"])
    conditions = [(kind, level) for kind in KINDS for level in LEVELS[1:]]
    clean_f1 = {model: compute_metrics(labels, probs)["f1_macro"]
                for model, probs in clean_probabilities(rows, clean).items()}
    summary = pd.read_csv(PROJECT_ROOT / "results/summary.csv").set_index(["model", "strategy"])
    member_probs = {}
    measurements = []
    start = time.monotonic()
    for model, strategy in clean["strategy"].items():
        paths_to_weights = checkpoints(model, strategy, config, provenance)
        networks = [load_best(path)["model"].to(device).eval() for path in paths_to_weights]
        validation_sd = float(summary.at[(model, strategy), "f1_macro_std"])
        block = []
        for kind, level in conditions:
            probabilities = evaluate_condition(networks, paths, transform, config["seed"], kind, level,
                                               args.batch_size, device)
            if probabilities.shape != (len(FOLDS), len(labels), 5):
                raise ValueError(f"Unexpected probability dimensions for {model}/{kind}/{level}")
            if model in TEAM:
                member_probs[model, kind, level] = probabilities
            block.append(metric_row(model, kind, level, labels, probabilities, clean_f1[model], validation_sd))
            print(f"{model} {kind} {level}: F1 {block[-1]['macro_f1']:.4f}", flush=True)
        save_csv(block, output / f"{model}.csv")
        measurements.extend(block)
        del networks
        if device.type == "mps":
            torch.mps.empty_cache()
    for kind, level in conditions:
        mean = np.mean([member_probs[model, kind, level] for model in TEAM], axis=0)
        measurements.append(metric_row("team_ensemble", kind, level, labels, mean, clean_f1["team_ensemble"], math.nan))
    save_csv(measurements, output / "robustness.csv")
    rank = pd.DataFrame(measurements).groupby("model", as_index=False).agg(
        mean_delta_f1=("delta_f1", "mean"), mean_f1=("macro_f1", "mean"),
        mean_test_fold_f1_sd=("test_fold_f1_sd", "mean"), cv_f1_sd=("cv_f1_sd", "first"),
    ).sort_values("mean_delta_f1", ascending=False)
    save_csv(rank, output / "robustness_ranking.csv")
    figures(measurements, output)
    print(f"Completed {len(measurements)} conditions in {time.monotonic() - start:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
