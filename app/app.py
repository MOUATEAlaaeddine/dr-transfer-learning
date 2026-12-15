"""RetinaLens Transfer Lab: compare transfer strategies and models on retinal images.

    python app/app.py            # then open http://127.0.0.1:7860

Educational research demo, not a medical device. Checkpoints are read from outputs/<run_id>/best.pt
(trained by scripts/run_grid.py). Without real checkpoints the app runs in example mode on smoke
checkpoints trained on synthetic data, and every output is labelled SIMULATED.
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from inspect import signature
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from drtl.config import load_config  # noqa: E402
from drtl.ensemble import ENSEMBLE_FOLDS, ENSEMBLE_MODELS  # noqa: E402
from drtl.fixtures import SYNTHETIC_SOURCE  # noqa: E402
from drtl.fundus_gate import load_fundus_gate  # noqa: E402
from drtl.gradcam import gradcam, overlay  # noqa: E402
from drtl.models import TRANSFER_STRATEGIES  # noqa: E402
from drtl.results import REAL_STATUS  # noqa: E402
from drtl.robustness import KINDS, degrade  # noqa: E402
from drtl.train import load_best  # noqa: E402
from drtl.transforms import build_eval_transform, denormalize  # noqa: E402

CONFIG = load_config()
BACKBONES = {"MobileNetV4": "mobilenetv4", "DenseNet-201": "densenet201", "VGG19": "vgg19", "ViT-B/16": "vit_b16"}
STRATEGY_LABELS = {"feature_extraction": "Feature extraction", "partial_finetuning": "Partial fine-tuning",
                   "full_finetuning": "Full fine-tuning", "scratch": "From scratch"}
MODEL_LABELS = {**{key: name for name, key in BACKBONES.items()}, "scratch_cnn": "Scratch CNN"}
BEST_AVAILABLE = "Best available per model"
TEAM_ENSEMBLE = "Team ensemble (12 checkpoints)"
STRATEGY_COLORS = {"feature_extraction": "#438ba9", "partial_finetuning": "#8b56b8",
                   "full_finetuning": "#147e71", "scratch": "#a96023"}
DEMO_IMAGE = ROOT / CONFIG["data"]["root"] / "colored_images" / "Moderate" / "000c1434d8d7.png"
REPORT_DIR = ROOT / "output" / "retinalens-report"
PUBLIC_DEMO_IMAGE = next((path for path in (REPORT_DIR / "demo_fundus.jpg", ROOT / "deploy/assets/demo_fundus.jpg")
                          if path.is_file()), REPORT_DIR / "demo_fundus.jpg")
PUBLIC_DEMO_SOURCE = "https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_right_eye.jpg"
INFERENCE_QUEUE = "model-inference"
UNSUPPORTED_UPLOAD = ("**No grade produced.** This image is outside the supported fundus photo format. "
                      "Upload an original colour retinal photograph taken with a fundus camera.")
DISCLAIMER = ("Educational research demo (Master ISI, FSSM). Not a medical device: it gives no diagnosis "
              "and no recommendation.")


@lru_cache(maxsize=128)
def checkpoint_score(path: Path, modified_ns: int):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint.get("val_metrics", {}).get("f1_macro", 0)


def validation_score(path: Path, records):
    record = records.get(path.parent.name)
    return record["val_f1_macro"] if record else checkpoint_score(path, path.stat().st_mtime_ns)


def find_checkpoint(model: str, strategy: str, records=None):
    """(path, simulated) of the best fold for a configuration; real runs before smoke runs."""
    real = sorted((ROOT / "outputs").glob(f"{model}__{strategy}__fold*/best.pt"))
    if real:
        return max(real, key=lambda path: validation_score(path, records or {})), False
    smoke = sorted((ROOT / "outputs" / "smoke").glob(f"{model}__{strategy}__fold*/best.pt"))
    return (smoke[0], True) if smoke else (None, False)


@lru_cache(maxsize=3)
def load(path: str):
    return load_best(Path(path))


def validate(image) -> Image.Image:
    if image is None:
        raise gr.Error("Upload a JPG or PNG fundus photograph first.")
    if isinstance(image, str):
        try:
            image = Image.open(image)
        except (UnidentifiedImageError, OSError):
            raise gr.Error("This file is not a readable image. Use a JPG or PNG fundus photograph.")
    if min(image.size) < 64:
        raise gr.Error("Image too small (under 64 px). Use the original fundus photograph.")
    if image.width * image.height > 24_000_000:
        raise gr.Error("Image is over 24 megapixels. Resize it before uploading.")
    return image.convert("RGB")


def image_for_models(image, kind, level):
    photo = validate(image)
    gate = load_fundus_gate()
    if gate is None:
        return None, "**No grade produced.** The fundus image check is unavailable."
    if not gate.accepts(photo):
        return None, UNSUPPORTED_UPLOAD
    return (degrade(photo, kind, int(level)) if int(level) > 0 else photo), ""


def probabilities(model, image):
    with torch.inference_mode():
        return torch.softmax(model(image.unsqueeze(0)), dim=1)[0].tolist()


def empty_analysis(message=""):
    outputs = [message, None]
    for strategy in TRANSFER_STRATEGIES:
        outputs.extend([None, None, f"**{STRATEGY_LABELS[strategy]}**"])
    return outputs


def empty_comparison(message=""):
    return message, None, None, pd.DataFrame()


def analyze(image, backbone, kind, level):
    model_key = BACKBONES[backbone]
    shown, status = image_for_models(image, kind, level)
    if shown is None:
        return empty_analysis(status)
    records = validation_records()
    outputs, notes = [], []
    for strategy in TRANSFER_STRATEGIES:
        path, simulated = find_checkpoint(model_key, strategy, records)
        title = STRATEGY_LABELS[strategy]
        if path is None:
            outputs += [None, None, f"**{title}** · Checkpoint not available: "
                                    f"`{model_key}__{strategy}` (not trained yet)."]
            continue
        bundle = load(str(path))
        meta, model = bundle["metadata"], bundle["model"]
        x = build_eval_transform(meta["image_size"])(shown)
        probs = probabilities(model, x)
        names = meta["class_names"]
        tag = " · SIMULATED" if simulated else ""
        scores = {f"{n}{tag}": p for n, p in zip(names, probs)}
        target = int(torch.tensor(probs).argmax())
        try:
            cam, method = gradcam(model, x, target)
            heat = overlay(denormalize(x), cam)
            caption = f"{method} · {backbone} · {title} · target grade: {names[target]}{tag}"
        except Exception:  # noqa: BLE001 - attribution must never block the scores
            heat, caption = None, "Attribution unavailable for this model."
        outputs += [scores, heat, f"**{title}**{tag} · {meta['run_id']}  \n{caption}"]
        notes.append(simulated)
    banner = ("⚠ **SIMULATED example mode**: smoke checkpoints trained on synthetic images. Scores mean nothing."
              if notes and any(notes) else "")
    return [banner, shown] + outputs


def validation_records():
    configured = os.getenv("DRTL_RUNS_DIR")
    directories = [Path(configured)] if configured else [
        ROOT / "results" / "demo-validation", ROOT / "outputs" / "demo-validation", ROOT / "results" / "runs",
    ]
    records = {}
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            if run.get("status") == REAL_STATUS and run.get("data_source") != SYNTHETIC_SOURCE:
                records[run["run_id"]] = run
    return records


VALIDATION_FOLDS = (0, 1, 2)
MATCHED_FOLDS = "Matched folds (0–2)"
ALL_FOLDS = "All available results"


def compare_validation(view=MATCHED_FOLDS):
    records = validation_records()
    if not records:
        return "Validation results will appear here when a completed run record is available.", None, pd.DataFrame()

    runs = pd.DataFrame(records.values())
    matched = view != ALL_FOLDS
    if matched:
        runs = runs[runs["fold"].isin(VALIDATION_FOLDS)]
    summary = runs.groupby(["model", "strategy"], as_index=False).agg(
        folds=("fold", lambda values: tuple(sorted(set(values)))),
        mean_f1=("val_f1_macro", "mean"),
        sd_f1=("val_f1_macro", "std"),
        accuracy=("val_accuracy", "mean"),
    )
    note = f"**{len(records)} completed runs available.** "
    if matched:
        summary = summary[summary["folds"].map(lambda folds: folds == VALIDATION_FOLDS)]
        if summary.empty:
            return note + "No configuration has folds 0–2. Choose All available results to inspect individual folds.", None, pd.DataFrame()
        note += f"Comparing {len(summary)} configurations on the same three folds (0–2). "
        included = set(zip(summary["model"], summary["strategy"]))
        planned = [(model, strategy) for model in MODEL_LABELS
                   for strategy in (("scratch",) if model == "scratch_cnn" else TRANSFER_STRATEGIES)]
        missing = [f"{MODEL_LABELS[model]} · {STRATEGY_LABELS[strategy]}"
                   for model, strategy in planned if (model, strategy) not in included]
        if missing:
            note += "Incomplete coverage for " + ", ".join(missing) + ". "
        summary = summary.sort_values("mean_f1", ascending=False)
    else:
        note += "Fold coverage can differ between configurations. Results are listed by model and strategy. "

    summary = summary.assign(folds=summary["folds"].map(lambda folds: ", ".join(map(str, folds))))
    model = summary["model"].map(MODEL_LABELS)
    strategy = summary["strategy"].map(STRATEGY_LABELS)
    labels = model + " · " + strategy + "  [" + summary["folds"] + "]"
    figure = Figure(figsize=(11, max(3.2, len(labels) * 0.39 + 1.5)), layout="constrained")
    axis = figure.subplots()
    axis.barh(labels, summary["mean_f1"], xerr=summary["sd_f1"].fillna(0),
              color=summary["strategy"].map(STRATEGY_COLORS), capsize=3)
    axis.invert_yaxis()
    axis.set(xlim=(0, 1), xlabel="Mean validation macro F1", title="Validation performance by model and strategy")
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    table = summary.assign(model=model, strategy=strategy).rename(columns={
        "model": "Model", "strategy": "Strategy", "folds": "Folds", "mean_f1": "Macro F1",
        "sd_f1": "F1 standard deviation", "accuracy": "Accuracy",
    })
    note += "For configurations with multiple folds, error bars show standard deviation."
    return note, figure, table.round(4)


def compare_photo(image, kind, level, mode):
    shown, status = image_for_models(image, kind, level)
    if shown is None:
        return empty_comparison(status)
    if mode == TEAM_ENSEMBLE:
        return compare_ensemble(shown)
    records = validation_records()
    strategy_by_label = {label: key for key, label in STRATEGY_LABELS.items()}
    predictions, details, unavailable = [], [], []
    for key, name in MODEL_LABELS.items():
        if key == "scratch_cnn" and mode != BEST_AVAILABLE:
            continue
        if mode != BEST_AVAILABLE:
            strategies = (strategy_by_label[mode],)
        else:
            strategies = ("scratch",) if key == "scratch_cnn" else TRANSFER_STRATEGIES
        candidates = [find_checkpoint(key, strategy, records) for strategy in strategies]
        available = [path for path, simulated in candidates if path is not None and not simulated]
        if not available:
            unavailable.append(name)
            continue
        path = max(available, key=lambda candidate: validation_score(candidate, records))
        bundle = load(str(path))
        meta = bundle["metadata"]
        x = build_eval_transform(meta["image_size"])(shown)
        scores = dict(zip(meta["class_names"], probabilities(bundle["model"], x)))
        predictions.append((name, scores))
        top = max(scores, key=scores.get)
        strategy = STRATEGY_LABELS[meta["strategy"]]
        details.append({"Model": name, "Strategy": strategy, "Checkpoint": meta["run_id"],
                        "Top predicted grade": top, "Probability": f"{scores[top]:.1%}"})

    if not predictions:
        return "No trained checkpoints are available for this selection.", shown, None, pd.DataFrame()

    note = ("Best available uses the local checkpoint with the highest validation macro F1 for each model."
            if mode == BEST_AVAILABLE else f"Comparing available models using {mode.lower()}.")
    if unavailable:
        note += " Checkpoint unavailable for " + ", ".join(unavailable) + "."
    return note, shown, prediction_chart(predictions), pd.DataFrame(details)


def ensemble_checkpoints():
    return {
        name: [ROOT / "outputs" / f"{rid}__fold{fold}" / "best.pt" for fold in ENSEMBLE_FOLDS]
        for name, rid in ENSEMBLE_MODELS.items()
    }


def compare_ensemble(shown):
    paths = ensemble_checkpoints()
    missing = [path.parent.name for group in paths.values() for path in group if not path.is_file()]
    if missing:
        return "Team ensemble needs these checkpoints: " + ", ".join(missing) + ".", shown, None, pd.DataFrame()

    grades = CONFIG["data"]["class_names"]
    averages = {}
    for name, group in paths.items():
        fold_scores = []
        for path in group:
            # Release each model after inference so large checkpoints do not accumulate in memory.
            bundle = load_best(path)
            meta = bundle["metadata"]
            if meta["class_names"] != grades:
                raise gr.Error("The checkpoint grades do not match the project configuration.")
            tensor = build_eval_transform(meta["image_size"])(shown)
            fold_scores.append(probabilities(bundle["model"], tensor))
            del bundle
        averages[name] = np.mean(fold_scores, axis=0)
    averages["Team ensemble"] = np.mean(list(averages.values()), axis=0)
    scores = [(name, dict(zip(grades, values))) for name, values in averages.items()]
    details = []
    for name, values in scores:
        top = max(values, key=values.get)
        details.append({"Model": name, "Top predicted grade": top, "Probability": f"{values[top]:.1%}"})
    return ("Each model averages folds 0–2. The team ensemble gives the four model averages equal weight.",
            shown, prediction_chart(scores), pd.DataFrame(details))


def prediction_chart(predictions):
    grades = CONFIG["data"]["class_names"]
    figure = Figure(figsize=(11, 4.8), layout="constrained")
    axis = figure.subplots()
    colors = ("#19766e", "#4c78a8", "#d08737", "#905ba4", "#626b76")
    width = 0.8 / len(predictions)
    for index, (name, scores) in enumerate(predictions):
        offset = (index - (len(predictions) - 1) / 2) * width
        axis.bar([x + offset for x in range(len(grades))], [scores[grade] for grade in grades],
                 width=width, label=name, color=colors[index])
    axis.set(ylim=(0, 1), ylabel="Predicted probability", title="Model predictions for the same photo")
    axis.set_xticks(range(len(grades)), grades)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    return figure


def diagnostic_assets():
    directory = REPORT_DIR / "figures"
    assets = {}
    for model, name in MODEL_LABELS.items():
        for strategy, label in STRATEGY_LABELS.items():
            suffix = f"__{model}__{strategy}.png"
            confusion = directory / f"confusion{suffix}"
            curves = directory / f"curves{suffix}"
            if confusion.is_file() and curves.is_file():
                assets[f"{name} · {label}"] = (str(confusion), str(curves))
    return assets


def frozen_test_artifact(filename):
    paths = (ROOT / "results" / filename, REPORT_DIR / filename)
    return next((candidate for candidate in paths if candidate.is_file()), None)


def frozen_test_results():
    path = frozen_test_artifact("final_test.csv")
    if path is None:
        return "The frozen-test evaluation is pending.", None, pd.DataFrame()

    scores = pd.read_csv(path).sort_values("test_f1_macro", ascending=False)
    scores["model"] = scores["model"].map(MODEL_LABELS).fillna(scores["model"])
    scores["strategy"] = scores["strategy"].map(STRATEGY_LABELS).fillna(scores["strategy"])
    display = scores[["model", "strategy", "test_f1_macro", "test_accuracy"]].rename(columns={
        "model": "Model", "strategy": "Strategy", "test_f1_macro": "Macro F1", "test_accuracy": "Accuracy",
    })
    best = scores.iloc[0]
    folds = ", ".join(str(best["validation_folds"]).split(","))
    note = (
        f"**{int(best['test_images'])} frozen test photos.** Each model averages the grade probabilities "
        f"from folds {folds}. The benchmark grades every frozen photo. Demo uploads use a separate "
        f"fundus screen. **Highest macro F1: {best['model']} ({best['test_f1_macro']:.3f}, "
        f"{best['test_accuracy']:.1%} accuracy).**"
    )
    ensemble_path = frozen_test_artifact("final_test_team_ensemble.csv")
    if ensemble_path is not None:
        ensemble = pd.read_csv(ensemble_path).iloc[0]
        note += (f"\n\nThe four-backbone team ensemble reached **{ensemble['test_f1_macro']:.4f} macro F1**, "
                 f"**{ensemble['test_accuracy']:.2%} accuracy**, and "
                 f"**{ensemble['test_qwk']:.4f} quadratic weighted kappa**.")
    figure = Figure(figsize=(9, max(3.2, len(scores) * 0.6 + 1.5)), layout="constrained")
    axis = figure.subplots()
    order = np.arange(len(scores))
    axis.barh(order - 0.17, scores["test_f1_macro"], height=0.32, label="Macro F1", color="#147e71")
    axis.barh(order + 0.17, scores["test_accuracy"], height=0.32, label="Accuracy", color="#438ba9")
    axis.set(yticks=order, yticklabels=scores["model"], xlim=(0, 1), title="Frozen test performance")
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    return note, figure, display.round(4)


def reported_vgg19_results():
    path = REPORT_DIR / "vgg19_reported_validation.json"
    if not path.is_file():
        path = ROOT / "results" / path.name
    if not path.is_file():
        return pd.DataFrame()
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for run_id, score in report["runs"].items():
        _, strategy, fold = run_id.split("__")
        rows.append({"Strategy": STRATEGY_LABELS[strategy], "Fold": int(fold.removeprefix("fold")),
                     "Reported macro F1": score})
    return pd.DataFrame(rows)


def robustness_assets():
    directory = ROOT / "results" / "handoff-2026-12-15" / "robustness"
    if not (directory / "robustness_ranking.csv").is_file():
        directory = REPORT_DIR
    summary = directory / "robustness_ranking.csv"
    heatmap = directory / "robustness_heatmap.png"
    if not (summary.is_file() and heatmap.is_file()):
        return None, None
    scores = pd.read_csv(summary)
    labels = {**MODEL_LABELS, "team_ensemble": "Team ensemble", "vgg19": "VGG19-BN"}
    scores["model"] = scores["model"].map(labels)
    return str(heatmap), scores.rename(columns={
        "model": "Model", "mean_delta_f1": "Mean macro F1 change", "mean_f1": "Mean degraded macro F1",
        "mean_test_fold_f1_sd": "Mean test fold SD", "cv_f1_sd": "Validation fold SD",
    }).round(4)


def build_app(*, share_banner=False, hide_api=False) -> gr.Blocks:
    event_api = {}
    if hide_api:
        if "api_visibility" in signature(gr.Button().click).parameters:
            event_api = {"api_visibility": "private"}
        else:
            event_api = {"api_name": False}
    internal_api = event_api or {"api_name": False}
    installed = {path.parent.name.split("__", 1)[0] for path in (ROOT / "outputs").glob("*__fold*/best.pt")}
    backbones = [name for name, key in BACKBONES.items() if key in installed] or list(BACKBONES)
    comparison_choices = [BEST_AVAILABLE]
    if all(path.is_file() for paths in ensemble_checkpoints().values() for path in paths):
        comparison_choices.append(TEAM_ENSEMBLE)
    comparison_choices.extend(STRATEGY_LABELS[strategy] for strategy in TRANSFER_STRATEGIES)
    with gr.Blocks(title="RetinaLens Transfer Lab", delete_cache=(600, 3600)) as app:
        gr.Markdown("# RetinaLens · Transfer Lab")
        if share_banner:
            gr.Markdown("Educational class demo, not a medical device. Upload only de-identified fundus photos.")
        with gr.Tab("Analyze an image"):
            with gr.Row():
                with gr.Column(scale=1, min_width=280):
                    upload = gr.Image(type="pil", label="Fundus photograph (JPG or PNG)", height=260,
                                      sources=["upload"])
                    gr.Markdown("Use an original colour fundus photograph. Uploads outside the supported "
                                "format are screened before grading.")
                    if DEMO_IMAGE.is_file():
                        example = gr.Button("Load APTOS Moderate example", size="sm")
                        example.click(lambda: str(DEMO_IMAGE), outputs=upload, queue=False, **event_api)
                    elif PUBLIC_DEMO_IMAGE.is_file():
                        example = gr.Button("Load example fundus photo", size="sm")
                        example.click(lambda: str(PUBLIC_DEMO_IMAGE), outputs=upload, queue=False, **event_api)
                        gr.Markdown(f"Example photo by [Mikael Häggström]({PUBLIC_DEMO_SOURCE}), CC0.")
                    backbone = gr.Radio(backbones, value=backbones[0], label="Backbone (ImageNet-pretrained)")
                    kind = gr.Radio(list(KINDS), value="blur", label="Capture quality: degradation")
                    level = gr.Slider(0, 4, value=0, step=1, label="Level (0 = original)")
                    run = gr.Button("Analyze", variant="primary")
                with gr.Column(scale=1, min_width=220):
                    banner = gr.Markdown()
                    seen = gr.Image(label="Image given to the models", height=220, interactive=False)
            columns = []
            with gr.Row():
                for strategy in TRANSFER_STRATEGIES:
                    with gr.Column(min_width=240):
                        note = gr.Markdown(f"**{STRATEGY_LABELS[strategy]}**")
                        label = gr.Label(num_top_classes=5, label="Scores (5 grades)")
                        heat = gr.Image(label="Attribution overlay", height=220, interactive=False)
                        columns += [label, heat, note]
            analysis_outputs = [banner, seen] + columns
            run.click(analyze, [upload, backbone, kind, level], analysis_outputs,
                      concurrency_id=INFERENCE_QUEUE, concurrency_limit=1, **event_api)
        with gr.Tab("Compare models"):
            with gr.Tab("Same photo"):
                gr.Markdown("Upload a photo in **Analyze an image**, then compare the models here.")
                if installed and installed != set(MODEL_LABELS):
                    names = ", ".join(name for key, name in MODEL_LABELS.items() if key in installed)
                    gr.Markdown(f"Photo inference on this installation uses **{names}**.")
                with gr.Row():
                    mode = gr.Dropdown(comparison_choices, value=BEST_AVAILABLE, label="Strategy")
                    predict_button = gr.Button("Compare this photo", variant="primary")
                prediction_note = gr.Markdown()
                with gr.Row():
                    compared_image = gr.Image(label="Compared photo", height=220, interactive=False, scale=1)
                    prediction_plot = gr.Plot(scale=3)
                prediction_table = gr.Dataframe(interactive=False)
                comparison_outputs = [prediction_note, compared_image, prediction_plot, prediction_table]
                predict_button.click(compare_photo, [upload, kind, level, mode],
                                     comparison_outputs,
                                     concurrency_id=INFERENCE_QUEUE, concurrency_limit=1, **event_api)
                upload.change(lambda: empty_analysis() + list(empty_comparison()),
                              outputs=analysis_outputs + comparison_outputs, queue=False, **internal_api)
            with gr.Tab("Validation results"):
                initial_note, initial_plot, initial_table = compare_validation()
                with gr.Row():
                    validation_view = gr.Dropdown([MATCHED_FOLDS, ALL_FOLDS], value=MATCHED_FOLDS,
                                                  label="Validation coverage")
                    refresh = gr.Button("Refresh results")
                validation_note = gr.Markdown(initial_note)
                validation_plot = gr.Plot(initial_plot)
                validation_table = gr.Dataframe(initial_table, interactive=False)
                validation_outputs = [validation_note, validation_plot, validation_table]
                refresh.click(compare_validation, validation_view, validation_outputs, **event_api)
                validation_view.change(compare_validation, validation_view, validation_outputs,
                                       **internal_api)
                reported = reported_vgg19_results()
                if not reported.empty:
                    with gr.Accordion("VGG19 scores from Abdelati’s report", open=False):
                        gr.Markdown("These scores come from page 2 of Abdelati’s VGG19 report. The plots "
                                    "and rankings above use runs with saved per-image validation predictions.")
                        gr.Dataframe(reported, interactive=False)
            with gr.Tab("Frozen test"):
                test_note, test_plot, test_table = frozen_test_results()
                test_outputs = [gr.Markdown(test_note), gr.Plot(test_plot), gr.Dataframe(test_table, interactive=False)]
                gr.Button("Refresh frozen-test results").click(frozen_test_results, outputs=test_outputs, **event_api)
                app.load(frozen_test_results, outputs=test_outputs, **internal_api)
            heatmap, robustness_scores = robustness_assets()
            if heatmap:
                with gr.Tab("Robustness"):
                    gr.Markdown("Macro F1 change relative to clean predictions on the same 511 frozen images. "
                                "Values closer to zero show a smaller loss under these simulated degradations.")
                    gr.Dataframe(robustness_scores, interactive=False)
                    gr.Image(value=heatmap, label="Macro F1 changes by degradation and level", interactive=False)
            with gr.Tab("Diagnostics"):
                assets = diagnostic_assets()
                if assets:
                    first = next(iter(assets))
                    configuration = gr.Dropdown(list(assets), value=first, label="Model and training strategy")
                    gr.Markdown("These plots use validation predictions. Confusion matrix rows are true grades; "
                                "columns are predicted grades. The percentage diagonal gives per-grade recall.")
                    confusion = gr.Image(value=assets[first][0], label="Confusion matrix", interactive=False)
                    curves = gr.Image(value=assets[first][1], label="ROC and precision–recall", interactive=False)
                    configuration.change(lambda selection: assets.get(selection, (None, None)),
                                         configuration, [confusion, curves], queue=False, **event_api)
                else:
                    gr.Markdown("No generated validation plots are available in this installation.")
                for filename, label in (("class_balance.png", "Class balance and training exposure"),
                                        ("ensemble_validation.png", "Ensemble validation comparison")):
                    path = REPORT_DIR / "figures" / filename
                    if path.is_file():
                        with gr.Accordion(label, open=False):
                            gr.Image(value=str(path), label=label, interactive=False)
                with gr.Row():
                    for filename, label in (("RetinaLens-Technical-Report.pdf", "Download technical report"),
                                            ("RetinaLens-Figures-and-Tables.zip", "Download figures and tables")):
                        path = REPORT_DIR / filename
                        if path.is_file():
                            gr.DownloadButton(label, value=str(path))
        gr.Markdown(f"<small>{DISCLAIMER}</small>")
    return app


if __name__ == "__main__":
    build_app().queue(max_size=8).launch(
        share=False, max_file_size="10mb",
        blocked_paths=[str(ROOT / name) for name in (".git", "app", "configs", "outputs", "results", "src")],
    )
