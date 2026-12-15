"""Fit and audit the fundus input check using cross-validation images only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
import torch

from drtl.config import PROJECT_ROOT, load_config
from drtl.fundus_gate import GATE_CONFIG, REFERENCE_RUN, embeddings, similarity
from drtl.train import load_best
from drtl.transforms import build_eval_transform


def embed_images(paths, model, transform):
    chunks = []
    for start in range(0, len(paths), 24):
        images = []
        for path in paths[start:start + 24]:
            with Image.open(path) as photo:
                images.append(transform(photo))
        chunks.append(embeddings(model, torch.stack(images)))
    return np.concatenate(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negatives", type=Path, help="Optional directory of non-fundus QA images")
    parser.add_argument("--audit-out", type=Path, default=PROJECT_ROOT / "outputs/fundus_gate_audit.json")
    args = parser.parse_args()
    cfg = load_config()["data"]
    data = pd.read_csv(PROJECT_ROOT / cfg["splits_file"])
    data = data[data["split"] == "cv"]
    root = PROJECT_ROOT / cfg["root"]
    reference = data[data["fold"].isin([0, 1, 2])]
    reference = pd.concat([group.sample(n=min(75, len(group)), random_state=42)
                           for _, group in reference.groupby("label")])
    calibration = data[data["fold"] == 3]
    audit = data[data["fold"] == 4]
    bundle = load_best(PROJECT_ROOT / "outputs" / REFERENCE_RUN / "best.pt")
    model = bundle["model"]
    transform = build_eval_transform(bundle["metadata"]["image_size"])

    features = embed_images([root / path for path in reference["path"]], model, transform)
    centers = KMeans(n_clusters=24, n_init=5, random_state=42).fit(features.astype(np.float64)).cluster_centers_
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    centers = centers.astype(np.float32).round(6)
    cal_scores = similarity(embed_images([root / path for path in calibration["path"]], model, transform), centers)
    threshold = float(np.quantile(cal_scores, 0.05))
    audit_scores = similarity(embed_images([root / path for path in audit["path"]], model, transform), centers)
    if not np.isfinite(cal_scores).all() or not np.isfinite(audit_scores).all():
        raise ValueError("The fitted fundus check returned non-finite scores.")
    accepted = audit_scores >= threshold
    metrics = {
        "reference_images": len(reference), "calibration_images": len(calibration), "threshold": threshold,
        "fundus": {
            "fold": 4, "accepted": int(accepted.sum()), "total": len(audit),
            "by_grade": {str(grade): {"accepted": int(group["accepted"].sum()), "total": len(group)}
                         for grade, group in audit.assign(accepted=accepted).groupby("class_name")},
        },
    }
    if args.negatives:
        paths = sorted(path for path in args.negatives.rglob("*")
                       if path.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if not paths:
            parser.error("No negative QA images were found.")
        scores = similarity(embed_images(paths, model, transform), centers)
        metrics["non_fundus"] = {
            "rejected": int((scores < threshold).sum()), "total": len(paths),
            "accepted": [str(path.relative_to(args.negatives)) for path, score in zip(paths, scores)
                         if score >= threshold],
            "sources": sorted({str(path.relative_to(args.negatives).parent) for path in paths}),
        }
    # Only the aggregate prototypes go to the app, with no patient-level images or features.
    artifact = {"threshold": threshold, "prototypes": centers.astype(np.float64).round(6).tolist()}
    GATE_CONFIG.write_text(json.dumps(artifact) + "\n", encoding="utf-8")
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
