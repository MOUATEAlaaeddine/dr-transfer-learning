"""Frozen inputs shared by the RetinaLens supplementary analyses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from drtl.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from drtl.data import load_splits
from drtl.ensemble import ENSEMBLE_FOLDS, ENSEMBLE_MODELS
from drtl.results import file_hash, run_id
from final_evaluation import check_checkpoint

RESULTS = PROJECT_ROOT / "results"
ARTIFACTS = RESULTS / "handoff-2026-12-15"
LABELS = {
    "vit_b16": "ViT-B/16", "densenet201": "DenseNet-201", "vgg19": "VGG19-BN",
    "mobilenetv4": "MobileNetV4", "scratch_cnn": "Scratch CNN", "team_ensemble": "Team ensemble",
}
FOLDS = ENSEMBLE_FOLDS
TEAM = tuple(key.split("__")[0] for key in ENSEMBLE_MODELS.values())


def frozen_inputs():
    config = load_config()
    path = PROJECT_ROOT / config["data"]["splits_file"]
    provenance = {"config_hash": file_hash(DEFAULT_CONFIG), "splits_hash": file_hash(path)}
    if provenance != {"config_hash": "bf9763284e73", "splits_hash": "d950ae078e65"} or config["seed"] != 42:
        raise ValueError("The frozen project configuration or split has changed.")
    rows = load_splits(path).query('split == "test"').reset_index(drop=True)
    with (RESULTS / "validation_selection.json").open(encoding="utf-8") as stream:
        selection = json.load(stream)
    clean = pd.read_csv(RESULTS / "final_test.csv").set_index("model")
    if len(rows) != 511 or tuple(selection["folds"]) != FOLDS or set(clean.index) != set(LABELS) - {"team_ensemble"}:
        raise ValueError("The expected frozen benchmark is unavailable.")
    expected = {run_id(model, strategy, fold) for model, strategy in clean["strategy"].items() for fold in FOLDS}
    if expected != set(selection["selected_checkpoints"]):
        raise ValueError("Checkpoint selection differs from the frozen benchmark.")
    if any(clean.at[model, "strategy"] != configuration.split("__")[1]
           for model, configuration in zip(TEAM, ENSEMBLE_MODELS.values())):
        raise ValueError("Team ensemble members differ from the frozen selection.")
    return config, rows, clean, provenance


def checkpoints(model, strategy, config, provenance):
    from types import SimpleNamespace

    paths = []
    for fold in FOLDS:
        rid = run_id(model, strategy, fold)
        path = PROJECT_ROOT / "outputs" / rid / "best.pt"
        check_checkpoint(path, SimpleNamespace(run_id=rid, model=model), config, provenance)
        paths.append(path)
    return paths


def clean_probabilities(rows, clean):
    truth = rows[["image_id", "label"]]
    predictions = {}
    for model in clean.index:
        saved = pd.read_csv(RESULTS / f"final_test_predictions_{model}.csv")
        probabilities = saved[[f"prob_{i}" for i in range(5)]].to_numpy()
        if (not saved[["image_id", "label"]].equals(truth)
                or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError(f"Invalid saved frozen probabilities for {model}")
        predictions[model] = probabilities
    predictions["team_ensemble"] = np.mean([predictions[model] for model in TEAM], axis=0)
    return predictions


def save_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, mode="x", float_format="%.6f")
