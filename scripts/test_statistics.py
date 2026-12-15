"""Paired image bootstrap, class metrics and latency for the locked final models."""

from __future__ import annotations

import argparse
from itertools import combinations
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from drtl.config import PROJECT_ROOT
from drtl.models import apply_strategy, count_parameters
from drtl.plots import plot_confusion
from drtl.train import load_best
from handoff_common import ARTIFACTS, FOLDS, LABELS, checkpoints, clean_probabilities, frozen_inputs, save_csv

METRICS = ("macro_f1", "accuracy", "qwk")


def confusion_samples(labels, predicted, indices, classes):
    size = classes**2
    pairs = (classes * labels + predicted)[indices]
    offsets = size * np.arange(len(indices))[:, None]
    return np.bincount((pairs + offsets).ravel(), minlength=size * len(indices)).reshape(-1, classes, classes)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


def measure(confusion):
    classes = confusion.shape[1]
    support = confusion.sum(axis=2)
    predicted = confusion.sum(axis=1)
    true_positive = confusion.diagonal(axis1=1, axis2=2)
    sizes = support.sum(axis=1)
    macro_f1 = divide(2 * true_positive, support + predicted).mean(axis=1)
    accuracy = divide(true_positive.sum(axis=1), sizes)
    distance = (np.arange(classes) - np.arange(classes)[:, None]) ** 2
    expected = support[:, :, None] * predicted[:, None, :] / sizes[:, None, None]
    disagreement = (expected * distance).sum(axis=(1, 2))
    qwk = 1 - divide((confusion * distance).sum(axis=(1, 2)), disagreement)
    return np.column_stack([macro_f1, accuracy, qwk])


def bootstrap(rows, probabilities, classes, count, seed, output):
    labels = rows["label"].to_numpy()
    ids = np.arange(len(labels))[None, :]
    choices = np.random.default_rng(seed).integers(len(labels), size=(count, len(labels)))
    estimates, simulated = {}, {}
    summary, per_class = [], []
    for model, probs in probabilities.items():
        predicted = probs.argmax(axis=1)
        confusion = confusion_samples(labels, predicted, ids, len(classes))
        estimates[model] = measure(confusion)[0]
        simulated[model] = measure(confusion_samples(labels, predicted, choices, len(classes)))
        for metric, estimate, values in zip(METRICS, estimates[model], simulated[model].T):
            low, high = np.quantile(values, [0.025, 0.975])
            summary.append({"model": model, "reference": "", "metric": metric, "estimate": estimate,
                            "lower_95": low, "upper_95": high, "resamples": count, "seed": seed})
        cm = confusion[0]
        precision = divide(cm.diagonal(), cm.sum(axis=0))
        recall = divide(cm.diagonal(), cm.sum(axis=1))
        class_f1 = divide(2 * precision * recall, precision + recall)
        for grade, p, r, f1, support in zip(classes, precision, recall, class_f1, cm.sum(axis=1)):
            per_class.append({"model": model, "grade": grade, "precision": p, "recall": r,
                              "f1": f1, "support": support})
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.25), layout="constrained")
        plot_confusion(axes, labels, predicted, classes)
        fig.suptitle(f"{LABELS[model]} · frozen confusion matrix")
        fig.savefig(output / f"confusion_{model}.png", dpi=140)
        plt.close(fig)
    for candidate, reference in combinations(probabilities, 2):
        draws = simulated[candidate] - simulated[reference]
        for metric, estimate, values in zip(METRICS, estimates[candidate] - estimates[reference], draws.T):
            low, high = np.quantile(values, [0.025, 0.975])
            summary.append({"model": candidate, "reference": reference, "metric": metric, "estimate": estimate,
                            "lower_95": low, "upper_95": high, "resamples": count, "seed": seed})
    save_csv(summary, output / "test_bootstrap.csv")
    save_csv(per_class, output / "test_per_class.csv")


@torch.inference_mode()
def latency(model, image, device, warmup, repetitions):
    target = torch.device(device)
    model = model.to(target)
    image = image.to(target)
    for _ in range(warmup):
        model(image)
    if target.type == "mps":
        torch.mps.synchronize()
    durations = []
    for _ in range(repetitions):
        start = time.perf_counter()
        model(image)
        if target.type == "mps":
            torch.mps.synchronize()
        durations.append(time.perf_counter() - start)
    return 1000 * float(np.median(durations))


def cost(config, clean, provenance, output, repetitions):
    metadata = pd.read_csv(PROJECT_ROOT / "results/per_run_metrics.csv").set_index("run_id")
    reported = pd.read_csv(PROJECT_ROOT / "paper/handoff-reported-runtime.csv").set_index("run_id")
    rows = []
    image_size = config["data"]["image_size"]
    image = torch.randn(1, 3, image_size, image_size, generator=torch.Generator().manual_seed(config["seed"]))
    for model, strategy in clean["strategy"].items():
        paths = checkpoints(model, strategy, config, provenance)
        network = load_best(paths[0])["model"]
        options = config["strategies"].get(strategy, {})
        apply_strategy(network, strategy, options.get("unfreeze_fraction", 0.33))
        params = count_parameters(network)
        warmup = 8
        cpu_ms = latency(network, image, "cpu", warmup, repetitions)
        mps_ms = latency(network, image, "mps", warmup, repetitions) if torch.backends.mps.is_available() else None
        record = {"model": model, "strategy": strategy, **params, "weight_mb": paths[0].stat().st_size / 1e6,
                  "cpu_median_ms": cpu_ms, "mps_median_ms": mps_ms, "warmup": warmup, "measurements": repetitions}
        for fold, path in zip(FOLDS, paths):
            run = path.parent.name
            duration = metadata.at[run, "duration_s"]
            minutes, source = None, "not recorded"
            if pd.notna(duration):
                minutes, source = float(duration) / 60, "verified run record"
            elif run in reported.index:
                minutes, source = reported.at[run, "minutes"], reported.at[run, "source"]
            record[f"training_minutes_fold{fold}"] = minutes
            record[f"training_minutes_source_fold{fold}"] = source
        rows.append(record)
        del network
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        print(f"{model}: {cpu_ms:.3f} ms CPU, {mps_ms} ms MPS", flush=True)
    save_csv(rows, output / "cost.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--timing-repetitions", type=int, default=30)
    args = parser.parse_args()
    if args.resamples < 2000 or args.timing_repetitions < 1:
        parser.error("Use at least 2,000 resamples and one timing repetition.")
    start = time.monotonic()
    config, rows, clean, provenance = frozen_inputs()
    directory = ARTIFACTS / "statistics"
    directory.mkdir(parents=True, exist_ok=False)
    bootstrap(rows, clean_probabilities(rows, clean), config["data"]["class_names"],
              args.resamples, config["seed"], directory)
    cost(config, clean, provenance, directory, args.timing_repetitions)
    print(f"Completed statistics and cost in {time.monotonic() - start:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
