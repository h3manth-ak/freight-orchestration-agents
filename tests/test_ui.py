"""The Streamlit page, driven without a browser or a model."""
from pathlib import Path

import pytest

import demo
from freight import nodes
from freight.parser import NotARequest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parent.parent / "ui.py")


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch):
    """The page must never find a key and call a paid model from a test."""
    monkeypatch.setattr(demo, "load_model_key", lambda wanted: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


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
    next(s for s in app.selectbox if s.label == "Sample").set_value(
        "Denied party (blocked)").run()
    click(app, "Run request")
    assert not app.exception
    assert any(e.value == "BLOCKED_SANCTIONS" for e in app.error)


def test_without_a_key_the_offline_parser_is_selected(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    reader = next(s for s in app.selectbox if s.label == "Who reads the request")
    assert reader.value == "Offline parser (no key)"


def test_your_own_question_is_read_by_the_model_and_answered(tmp_path, monkeypatch):
    seen = []

    def extract(text):
        seen.append(text)
        raise NotARequest("off_topic")

    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setitem(demo.MODELS, "--openai", (lambda: extract, "OPENAI_API_KEY"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert app.text_area[0].value == demo.FREE_REQUEST
    app.text_area[0].input("Who is the president of America?").run()
    click(app, "Run request")
    assert not app.exception and seen == ["Who is the president of America?"]
    assert app.info[0].value.startswith("I can only help with freight") and not app.warning


def test_a_run_that_stopped_halfway_can_be_continued(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    real, calls = nodes.dispatch, []

    def fails_once(state):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("disk full")
        return real(state)

    monkeypatch.setattr(nodes, "dispatch", fails_once)
    app = AppTest.from_file(APP, default_timeout=120).run()
    click(app, "Run request")
    app.radio[0].set_value("approve_override").run()
    click(app, "Submit decision")
    assert any("disk full" in e.value for e in app.error)
    click(app, "Continue the run")
    assert not app.exception and not app.error
    assert app.success[0].value.startswith("Dispatched DSP-")


def test_request_text_is_not_rendered_as_markdown(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.text_area[0].input(demo.REQUEST.replace("Rhine Coatings", "Orion Global Holdings")
                           + "; other_parties: ![x](http://example.invalid)").run()
    click(app, "Run request")
    assert not app.exception
    assert not any("![x](" in m.value for m in app.markdown if "SANCTIONS" in m.value)
