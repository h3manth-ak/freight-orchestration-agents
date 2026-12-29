"""The Streamlit page, driven without a browser or a model."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parent.parent / "ui.py")


def click(app, label):
    next(b for b in app.button if b.label == label).click()
    return app.run()


def test_pause_then_approve(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    click(app, "Run request")
    assert not app.exception
    assert app.warning[0].value == "Paused for a human decision"
    app.radio[0].set_value("approve_override").run()
    click(app, "Submit decision")
    assert not app.exception
    assert app.success[0].value.startswith("Dispatched DSP-")


def test_denied_party_is_blocked(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    next(s for s in app.selectbox if s.label == "Sample request").set_value(
        "Denied party (blocked)").run()
    click(app, "Run request")
    assert not app.exception
    assert any(e.value == "BLOCKED_SANCTIONS" for e in app.error)
