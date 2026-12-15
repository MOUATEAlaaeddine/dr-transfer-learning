import pytest

pytest.importorskip("gradio")

from app import app as retinalens


def test_validation_rankings_use_matched_folds(monkeypatch):
    records = {}
    for model, strategy, fold_scores in (
        ("densenet201", "full_finetuning", (0.65, 0.68, 0.71, 0.1)),
        ("vgg19", "full_finetuning", (0.70, 0.71, 0.72)),
        ("vgg19", "feature_extraction", (0.95,)),
    ):
        for fold, score in enumerate(fold_scores):
            records[f"{model}__{strategy}__fold{fold}"] = {
                "model": model,
                "strategy": strategy,
                "fold": fold,
                "val_f1_macro": score,
                "val_accuracy": score,
            }
    monkeypatch.setattr(retinalens, "validation_records", lambda: records)

    note, figure, table = retinalens.compare_validation()
    assert "same three folds" in note
    assert "VGG19 · Feature extraction" in note
    assert len(figure.axes[0].patches) == 2
    assert table["Model"].tolist() == ["VGG19", "DenseNet-201"]
    assert table["Folds"].tolist() == ["0, 1, 2", "0, 1, 2"]
    assert table["Macro F1"].tolist() == pytest.approx([0.71, 0.68])

    note, figure, table = retinalens.compare_validation(retinalens.ALL_FOLDS)
    assert "coverage can differ" in note
    assert len(figure.axes[0].patches) == 3
    assert table["Strategy"].tolist() == ["Full fine-tuning", "Feature extraction", "Full fine-tuning"]
    assert table["Folds"].tolist() == ["0, 1, 2, 3", "0", "0, 1, 2"]
