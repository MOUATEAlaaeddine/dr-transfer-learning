"""Render deterministic Grad-CAM galleries for the five locked configurations."""

from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from drtl.config import PROJECT_ROOT
from drtl.gradcam import gradcam, overlay
from drtl.train import load_best
from drtl.transforms import CropRetina, build_eval_transform, denormalize
from handoff_common import ARTIFACTS, LABELS, checkpoints, clean_probabilities, frozen_inputs, save_csv


def sample_by_grade(rows, predictions):
    for grade, group in rows.groupby("label", sort=True):
        ordered = group.sort_values("image_id").index.to_numpy()
        correct = ordered[predictions[ordered] == grade]
        incorrect = ordered[predictions[ordered] != grade]
        for index in correct[:2]:
            yield grade, int(index), "correct"
        for index in incorrect[:1]:
            yield grade, int(index), "error"


def render_attribution(model, transform, photo_path, target, device):
    with Image.open(photo_path) as photo:
        tensor = transform(photo)
    heat, layer = gradcam(model, tensor.to(device), int(target))
    rgb = denormalize(tensor)
    mask = np.asarray(Image.fromarray((rgb * 255).round().astype(np.uint8)).convert("L")) > CropRetina().threshold
    mass = float(heat.sum())
    return overlay(rgb, heat), float(heat[mask].sum() / mass) if mass else np.nan, float(mask.mean()), layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config, rows, clean, provenance = frozen_inputs()
    output = ARTIFACTS / "gradcam_handoff"
    output.mkdir(parents=True, exist_ok=False)
    names = config["data"]["class_names"]
    transform = build_eval_transform(config["data"]["image_size"])
    probabilities = clean_probabilities(rows, clean)
    shared = [int(group.sort_values("image_id").index[0]) for _, group in rows.groupby("label")]
    cross, cross_axes = plt.subplots(len(clean), len(shared), figsize=(10, 10), layout="constrained")
    root = PROJECT_ROOT / config["data"]["root"]
    device = torch.device(args.device)
    start = time.monotonic()
    records = []
    for model_index, (model, strategy) in enumerate(clean["strategy"].items()):
        bundle = load_best(checkpoints(model, strategy, config, provenance)[0])
        network = bundle["model"].to(device).eval()
        network.requires_grad_(False)
        predicted = probabilities[model].argmax(axis=1)
        selected = list(sample_by_grade(rows, predicted))
        ids = {index for _, index, _ in selected} | set(shared)
        maps = {index: render_attribution(network, transform, root / rows.at[index, "path"], predicted[index], device)
                for index in sorted(ids)}
        gallery, axes = plt.subplots(5, 3, figsize=(6.7, 9.7), layout="constrained")
        for axis in axes.flat:
            axis.axis("off")
        offsets = [0] * len(names)
        for grade, index, role in selected:
            picture, mass, area, layer = maps[index]
            axis = axes[grade, offsets[grade]]
            offsets[grade] += 1
            axis.imshow(picture)
            axis.set_title(f"{names[grade]} → {names[predicted[index]]}\n{role}", fontsize=8)
            records.append({"model": model, "gallery": "by_grade", "image_id": rows.at[index, "image_id"],
                            "actual": names[grade], "target": names[predicted[index]], "selection": role,
                            "fold": 0, "in_field_mass": mass, "field_area_fraction": area, "layer": layer})
        gallery.suptitle(f"{LABELS[model]} · fold 0 Grad-CAM for the ensemble grade")
        gallery.savefig(output / f"gradcam_{model}.png", dpi=125)
        plt.close(gallery)
        for grade, index in enumerate(shared):
            picture, mass, area, layer = maps[index]
            axis = cross_axes[model_index, grade]
            axis.axis("off")
            axis.imshow(picture)
            if model_index == 0:
                axis.set_title(names[grade], fontsize=9)
            if grade == 0:
                axis.text(0, 1.04, LABELS[model], transform=axis.transAxes, fontsize=8)
            records.append({"model": model, "gallery": "shared", "image_id": rows.at[index, "image_id"],
                            "actual": names[grade], "target": names[predicted[index]], "selection": "lowest ID",
                            "fold": 0, "in_field_mass": mass, "field_area_fraction": area, "layer": layer})
        del bundle, network
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"{model}: {len(selected)} gallery examples and {len(shared)} shared images", flush=True)
    cross.suptitle("Fold-0 attribution on the same five frozen images")
    cross.savefig(output / "gradcam_cross_model.png", dpi=130)
    plt.close(cross)
    save_csv(records, output / "gradcam_manifest.csv")
    print(f"Completed Grad-CAM in {time.monotonic() - start:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
