"""Figures for five-grade validation and frozen-test predictions."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_curve


def plot_confusion(axes, labels, predicted, names):
    """Show counts and recall-oriented percentages in the same fixed ICDR order."""
    counts = confusion_matrix(labels, predicted, labels=range(len(names)))
    totals = counts.sum(axis=1, keepdims=True)
    fractions = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
    for ax, image, title in zip(axes, (counts, fractions), ("Counts", "% within each true grade")):
        normalized = image is fractions
        ax.imshow(image, cmap="Blues", vmin=0, vmax=1 if normalized else max(1, counts.max()))
        ax.set(xticks=range(len(names)), yticks=range(len(names)), yticklabels=names,
               xlabel="Predicted grade", ylabel="True grade", title=title)
        ax.set_xticklabels(names, rotation=32, ha="right")
        threshold = 0.55 if normalized else counts.max() * 0.55
        for i in range(len(names)):
            for j in range(len(names)):
                value = image[i, j]
                label = f"{value:.1%}" if normalized else str(value)
                if normalized and totals[i, 0] == 0:
                    label = "n/a"
                ax.text(j, i, label, ha="center", va="center",
                        color="white" if value > threshold else "#182b3d")


def plot_curves(axes, labels, probabilities, names):
    """Plot one-vs-rest ROC and precision–recall curves for grades present in the data."""
    roc, precision_recall = axes
    labels = np.asarray(labels)
    for idx, name in enumerate(names):
        truth = labels == idx
        if not 0 < truth.sum() < len(truth):
            continue
        fpr, tpr, _ = roc_curve(truth, probabilities[:, idx])
        precision, recall, _ = precision_recall_curve(truth, probabilities[:, idx])
        roc.plot(fpr, tpr, label=name)
        ap = average_precision_score(truth, probabilities[:, idx])
        precision_recall.plot(recall, precision, label=f"{name} (AP {ap:.2f})")
    roc.plot([0, 1], [0, 1], "--", color="#8998a7")
    roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    precision_recall.set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8, loc="best")
