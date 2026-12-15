from types import SimpleNamespace

from PIL import Image
import pytest

pytest.importorskip("gradio")

from app import app as retinalens


def test_rejected_input_clears_outputs_and_never_reaches_models(monkeypatch):
    photo = Image.new("RGB", (96, 96))
    monkeypatch.setattr(retinalens, "load_fundus_gate", lambda: SimpleNamespace(accepts=lambda image: False))
    monkeypatch.setattr(retinalens, "validation_records", lambda: pytest.fail("Grading path was reached"))
    monkeypatch.setattr(retinalens, "compare_ensemble", lambda image: pytest.fail("Ensemble was reached"))
    monkeypatch.setattr(retinalens, "degrade", lambda *args: pytest.fail("Input was degraded before checking"))

    banner, shown, *strategies = retinalens.analyze(photo, "MobileNetV4", "blur", 4)
    assert "No grade produced" in banner
    assert shown is None
    assert strategies[::3] == [None, None, None]
    assert strategies[1::3] == [None, None, None]

    for mode in (retinalens.BEST_AVAILABLE, retinalens.TEAM_ENSEMBLE):
        banner, shown, plot, table = retinalens.compare_photo(photo, "blur", 4, mode)
        assert "No grade produced" in banner
        assert shown is None and plot is None and table.empty
