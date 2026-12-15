"""Generate publication tables and learning curves from measured RetinaLens files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from drtl.config import PROJECT_ROOT
from handoff_common import ARTIFACTS, LABELS

RESULTS = PROJECT_ROOT / "results"
REPORT = PROJECT_ROOT / "output/retinalens-report"
STRATEGIES = {"feature_extraction": "Feature extraction", "partial_finetuning": "Partial fine-tuning",
              "full_finetuning": "Full fine-tuning", "scratch": "Scratch"}


def text_cell(value):
    return str(value).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def number(value, places=4):
    return f"{value:.{places}f}" if pd.notna(value) else "n/r"


def table(path, keys, rows, widths):
    lines = [r"\begin{tabular}{" + widths + "}", r"\toprule", " & ".join(keys) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with path.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def descriptive_tables(directory):
    base = PROJECT_ROOT / "paper"
    works = pd.read_csv(base / "handoff-related-work.csv")
    table(directory / "related.tex", ("Study", "Evaluation data", "Model / task", "Reported result"),
          ((text_cell(r.study) + r" \cite{" + r.key + "}", text_cell(r.dataset), text_cell(r.model_task),
            text_cell(r.result)) for r in works.itertuples()),
          r"@{}p{.22\linewidth}p{.20\linewidth}p{.29\linewidth}p{.20\linewidth}@{}")
    contributions = pd.read_csv(base / "handoff-contributions.csv")
    table(directory / "contributions.tex", ("Team member", "Contribution"),
          ((text_cell(r.member), text_cell(r.contribution)) for r in contributions.itertuples()),
          r"@{}p{.30\linewidth}p{.65\linewidth}@{}")


def learning_curves(directory):
    paths = sorted((PROJECT_ROOT / "outputs").glob("*__fold*/history.csv"))
    wanted = []
    for path in paths:
        model = path.parent.name.split("__")[0]
        history = pd.read_csv(path)
        if model in LABELS and {"train_loss", "val_loss", "val_accuracy", "epoch"} <= set(history.columns):
            wanted.append((path, history))
    if len(wanted) != 13:
        raise ValueError(f"Expected 13 original learning histories, found {len(wanted)}")
    for page, start in enumerate(range(0, len(wanted), 5), 1):
        batch = wanted[start:start + 5]
        fig, axes = plt.subplots(len(batch), 2, figsize=(9, 1.55 * len(batch)), layout="constrained", squeeze=False)
        for (path, history), (loss, acc) in zip(batch, axes):
            model, strategy, fold = path.parent.name.split("__")
            label = f"{LABELS[model]} · {STRATEGIES[strategy]} · {fold}"
            loss.plot(history["epoch"], history["train_loss"], label="Train", color="#17635d")
            loss.plot(history["epoch"], history["val_loss"], label="Validation", color="#cf734c")
            acc.plot(history["epoch"], history["val_accuracy"], color="#36568c")
            loss.set(title=label, ylabel="Loss")
            acc.set(title="Validation accuracy", ylim=(0, 1))
            for axis in (loss, acc):
                axis.set_xlabel("Epoch")
                axis.title.set_fontsize(8)
                axis.grid(alpha=0.18)
        axes[0, 0].legend(fontsize=8)
        fig.savefig(directory / f"learning_{page}.png", dpi=135)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "paper/generated-handoff")
    args = parser.parse_args()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    validation = pd.read_csv(RESULTS / "summary.csv")
    table(directory / "cv.tex", ("Model", "Strategy", "Macro F1", "SD", "CSV / report"),
          ((LABELS[r.model], STRATEGIES[r.strategy], number(r.f1_macro_mean), number(r.f1_macro_std),
            f"{r.folds_with_predictions} / {r.folds_reported_only}") for r in validation.itertuples()), "llrrr")

    stats = ARTIFACTS / "statistics"
    stats_data = pd.read_csv(stats / "test_bootstrap.csv")
    absolute = stats_data[stats_data.reference.isna()].set_index(["model", "metric"])
    clean = pd.read_csv(RESULTS / "final_test.csv")
    clean_scores = pd.concat([clean, pd.read_csv(RESULTS / "final_test_team_ensemble.csv")])
    rows = []
    for key in clean_scores.sort_values("test_f1_macro", ascending=False)["model"]:
        scores = [absolute.loc[(key, metric)] for metric in ("macro_f1", "accuracy", "qwk")]
        rows.append([LABELS[key], *(f"{s.estimate:.4f} [{s.lower_95:.3f}, {s.upper_95:.3f}]" for s in scores)])
    table(directory / "test.tex", ("Model", r"Macro F1 [95\% CI]", r"Accuracy [95\% CI]", r"QWK [95\% CI]"), rows, "llll")
    by_grade = pd.read_csv(stats / "test_per_class.csv")
    grade_rows = []
    for model, group in by_grade.groupby("model", sort=False):
        recall = group.set_index("grade")["recall"]
        grade_rows.append([LABELS[model], *(number(recall[grade], 3) for grade in
                           ("No DR", "Mild", "Moderate", "Severe", "Proliferative"))])
    table(directory / "recall.tex", ("Model", "No DR", "Mild", "Moderate", "Severe", "Prolif."), grade_rows, "lrrrrr")
    comparisons = stats_data[(stats_data.model == "vit_b16") & stats_data.reference.notna()
                             & (stats_data.metric == "macro_f1")]
    table(directory / "pairs.tex", ("ViT minus", "Estimate", r"Lower 95\%", r"Upper 95\%"),
          ((LABELS[r.reference], number(r.estimate), number(r.lower_95), number(r.upper_95))
           for r in comparisons.itertuples()), "lrrr")

    costs = pd.read_csv(stats / "cost.csv")
    table(directory / "cost.tex", ("Model", "Total (M)", "Trainable (M)", "MB", "CPU ms", "MPS ms"),
          ((LABELS[r.model], number(r.total / 1e6, 2), number(r.trainable / 1e6, 2),
            number(r.weight_mb, 2), number(r.cpu_median_ms, 2), number(r.mps_median_ms, 2))
           for r in costs.itertuples()), "lrrrrr")
    table(directory / "training_time.tex", ("Model", "Fold 0 min", "Fold 1 min", "Fold 2 min"),
          ((LABELS[r.model], *(number(getattr(r, f"training_minutes_fold{fold}"), 1) for fold in range(3)))
           for r in costs.itertuples()), "lrrr")

    robust = ARTIFACTS / "robustness"
    robustness = pd.read_csv(robust / "robustness_ranking.csv")
    table(directory / "robustness.tex", ("Model", "Mean change", "Mean F1", "Test fold SD", "CV F1 SD"),
          ((LABELS[r.model], number(r.mean_delta_f1), number(r.mean_f1), number(r.mean_test_fold_f1_sd),
            number(r.cv_f1_sd)) for r in robustness.itertuples()), "lrrrr")
    winner = robustness.iloc[0]
    dense = comparisons[comparisons.reference == "densenet201"].iloc[0]
    findings = {
        "MostRobust": LABELS[winner.model],
        "RobustChange": number(winner.mean_delta_f1),
        "RobustFOne": number(winner.mean_f1),
        "VITDenseDifference": number(dense.estimate),
        "VITDenseLower": number(dense.lower_95),
        "VITDenseUpper": number(dense.upper_95),
        "SmallestModel": LABELS[costs.sort_values("total").iloc[0].model],
    }
    with (directory / "findings.tex").open("x", encoding="utf-8") as file:
        for name, value in findings.items():
            file.write("\\newcommand{\\" + name + "}{" + str(value) + "}\n")
    attribution = pd.read_csv(ARTIFACTS / "gradcam_handoff/gradcam_manifest.csv")
    attribution = attribution[attribution.gallery == "shared"].groupby("model", as_index=False).agg(
        mass=("in_field_mass", "mean"), area=("field_area_fraction", "mean"), defined=("in_field_mass", "count"))
    table(directory / "cam.tex", ("Model", "CAM mass in mask", "Mask area", "Nonzero maps"),
          ((LABELS[r.model], number(r.mass, 3), number(r.area, 3), r.defined)
           for r in attribution.itertuples()), "lrrr")
    pilot = pd.read_csv(REPORT / "imbalance_pilot.csv")
    table(directory / "pilot.tex", ("Training policy", "Macro F1", "Accuracy", "Mild recall", "Severe recall"),
          ((text_cell(r.method), number(r.f1), number(r.accuracy), number(r.mild_recall), number(r.severe_recall))
           for r in pilot.itertuples()), "lrrrr")
    descriptive_tables(directory)
    learning_curves(directory)
    print(f"Generated tables and 13 histories in {directory}")


if __name__ == "__main__":
    main()
