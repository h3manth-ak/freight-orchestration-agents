"""The Streamlit page, driven without a browser or a model."""
from pathlib import Path

import pytest

import demo
from freight import nodes
from freight.agents import Briefing, LaneChoice
from freight.parser import NotARequest, rule_extractor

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
    assert app.warning[0].value.startswith("This shipment costs more than the budget")
    assert app.radio[0].value is None and len(app.button) == 2   # nothing preselected
    app.radio[0].set_value("approve_override").run()
    click(app, "Confirm: Approve anyway")
    assert not app.exception
    assert app.success[0].value.startswith("Booked: DSP-")


def test_denied_party_is_blocked(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    next(s for s in app.selectbox if s.label == "Sample").set_value(
        "Denied party (blocked)").run()
    click(app, "Run request")
    assert not app.exception
    assert any(e.value.startswith("Blocked: Volkov Arms Trading") for e in app.error)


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
    monkeypatch.setitem(demo.MODELS, "--openai", (lambda: extract, "OPENAI_API_KEY",
                                                    lambda: (None, None)))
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
    click(app, "Confirm: Approve anyway")
    assert any("disk full" in e.value for e in app.error)
    click(app, "Continue the run")
    assert not app.exception and not app.error
    assert app.success[0].value.startswith("Booked: DSP-")


def test_request_text_is_not_rendered_as_markdown(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.text_area[0].input(demo.REQUEST.replace("Rhine Coatings", "Orion Global Holdings")
                           + "; other_parties: ![x](http://example.invalid)").run()
    click(app, "Run request")
    assert not app.exception
    assert not any("![x](" in m.value for m in app.markdown if "SANCTIONS" in m.value)


def test_the_agents_reasoning_is_shown_as_plain_text(tmp_path, monkeypatch):
    def advise(facts, find_routes):
        find_routes()
        return LaneChoice(lane_id="SEA-7", reason="cheapest ![x](http://example.invalid)")

    def synthesize(findings):
        return Briefing(summary="Over budget.", options=["Approve the override"])

    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setitem(demo.MODELS, "--openai",
                        (lambda: lambda text: rule_extractor(demo.REQUEST), "OPENAI_API_KEY",
                         lambda: (advise, synthesize)))
    app = AppTest.from_file(APP, default_timeout=120).run()
    click(app, "Run request")
    assert not app.exception
    shown = [m.value for m in app.markdown]
    assert "Over budget." in shown and "- Approve the override" in shown
    assert any(v.startswith("Logistics agent: cheapest") for v in shown)
    assert not any("![x](" in v for v in shown)


def test_a_recovered_failure_is_said_in_words(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    click(app, "Run request")
    assert any("routing service failed at first" in i.value for i in app.info)
    app.radio[0].set_value("terminate").run()
    click(app, "Confirm: Cancel order")
    assert any("cancelled" in i.value for i in app.info)


def test_bare_addresses_are_not_linked_and_a_resume_keeps_its_models(tmp_path, monkeypatch):
    built = []
    monkeypatch.setenv("FREIGHT_UI_DIR", str(tmp_path / "ui"))
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setitem(demo.MODELS, "--openai",
                        (lambda: lambda text: rule_extractor("see http://example.invalid"),
                         "OPENAI_API_KEY", lambda: built.append(1) or (None, None)))
    app = AppTest.from_file(APP, default_timeout=120).run()
    click(app, "Run request")
    assert not any("://example" in w.value for w in app.warning)
    next(s for s in app.selectbox if s.label == "Who reads the request").set_value(
        "Offline parser (no key)").run()
    app.radio[0].set_value("terminate").run()
    before = len(built)
    click(app, "Confirm: Cancel order")
    assert not app.exception and len(built) == before + 1
