"""Evaluate the predeclared team ensemble from saved frozen-test probabilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from drtl.config import PROJECT_ROOT, load_config
from drtl.data import load_splits
from drtl.ensemble import ENSEMBLE_FOLDS, ENSEMBLE_MODELS
from drtl.evaluate import METRICS, compute_metrics


def main():
    results = PROJECT_ROOT / "results"
    config = load_config()
    split = load_splits(PROJECT_ROOT / config["data"]["splits_file"])
    truth = split.loc[split["split"] == "test", ["image_id", "label"]].reset_index(drop=True)
    num_classes = len(config["data"]["class_names"])
    columns = [f"prob_{i}" for i in range(num_classes)]
    final = pd.read_csv(results / "final_test.csv")
    planned_folds = ",".join(map(str, ENSEMBLE_FOLDS))
    members = []
    for configuration in ENSEMBLE_MODELS.values():
        model, strategy = configuration.split("__")
        row = final[(final["model"] == model) & (final["strategy"] == strategy)
                    & (final["validation_folds"] == planned_folds) & (final["test_images"] == len(truth))]
        if len(row) != 1:
            raise ValueError(f"Missing the frozen test result for {configuration} on the planned folds")
        saved = pd.read_csv(results / f"final_test_predictions_{model}.csv")
        if not saved[["image_id", "label"]].equals(truth):
            raise ValueError(f"Saved predictions for {model} differ from frozen image IDs or labels")
        probabilities = saved[columns].to_numpy()
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError(f"Invalid frozen test probabilities for {model}")
        members.append(probabilities)

    mean_probabilities = np.mean(members, axis=0)
    scores = compute_metrics(truth["label"], mean_probabilities, num_classes)
    row = {"model": "team_ensemble", "strategy": "equal_weight", "test_images": scores["n"],
           **{f"test_{name}": scores[name] for name in METRICS},
           "validation_folds": planned_folds, "members": len(members)}
    pd.DataFrame([row]).to_csv(results / "final_test_team_ensemble.csv", index=False, float_format="%.4f")
    print(f"Team ensemble: {scores['n']} frozen images, macro F1 {scores['f1_macro']:.4f}, "
          f"accuracy {scores['accuracy']:.4f}, QWK {scores['qwk']:.4f}.")


if __name__ == "__main__":
    main()
