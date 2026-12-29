import os
import re

import pytest

import demo
from demo import load_model_key, main
from freight import mcp_server
from freight.parser import rule_extractor


def no_agents():
    return None, None


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(demo, "DEMO_DIR", tmp_path / "demo")
    mcp_server.FAULTS.clear()


def test_pause_survives_a_new_connection(tmp_path, capsys):
    database = str(tmp_path / "c.sqlite")
    main(["start", "--offline"], database)
    quote = re.search(r"resume approve_override (\w+)", capsys.readouterr().out).group(1)
    main(["resume", "approve_override", "stale"], database)
    assert "PAUSED" in capsys.readouterr().out
    main(["resume", "approve_override", quote], database)   # new saver and graph
    assert "status: DISPATCHED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["resume", "terminate"], database)


def test_only_the_requested_key_is_loaded(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("git_token=secret\nOPENAI_API_KEY='k'")
    for name in ("git_token", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    load_model_key("OPENAI_API_KEY", str(env))
    assert os.environ["OPENAI_API_KEY"] == "k" and "git_token" not in os.environ


def test_a_reroute_from_the_command_line_dispatches(tmp_path, capsys):
    database = str(tmp_path / "c.sqlite")
    main(["start", "--offline"], database)
    main(["resume", "reroute", "budget_usd=50000"], database)
    assert "status: DISPATCHED" in capsys.readouterr().out


@pytest.mark.parametrize("args", [["reroute"], ["reroute", "consignee=X"],
                                  ["reroute", "budget_usd=lots"], ["clear_match", "ref"]])
def test_malformed_decisions_show_the_usage(tmp_path, args):
    with pytest.raises(SystemExit):
        main(["resume", *args], str(tmp_path / "c.sqlite"))


def test_the_demo_never_resets_another_ledger(tmp_path, monkeypatch):
    other = tmp_path / "real" / "dispatch"
    other.mkdir(parents=True)
    (other / "booking.json").write_text("{}")
    monkeypatch.setenv("ARTIFACT_DIR", str(other.parent))
    main(["start", "--offline"], str(tmp_path / "c.sqlite"))
    assert (other / "booking.json").exists()


def test_a_model_outage_can_be_retried_from_the_command_line(tmp_path, monkeypatch, capsys):
    replies = iter([RuntimeError("down"), None])

    def extract(text):
        failure = next(replies)
        if failure:
            raise failure
        return rule_extractor(demo.REQUEST)

    monkeypatch.setitem(demo.MODELS, "--openai", (lambda: extract, "UNUSED_KEY", no_agents))
    database = str(tmp_path / "c.sqlite")
    main(["start", "--openai"], database)
    assert "EXTRACTION_FAILED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["resume", "retry_extraction", "--offline"], database)
    main(["resume", "retry_extraction"], database)
    assert "BUDGET_BREACHED" in capsys.readouterr().out


def test_a_mode_restriction_can_be_lifted():
    assert demo.decision_from(["reroute", "mode=any"])["allowed_modes"] == []
    assert demo.decision_from(["reroute", "mode=sea"])["allowed_modes"] == ["sea"]
    assert "allowed_modes" not in demo.decision_from(["reroute", "budget_usd=5"])
    with pytest.raises(SystemExit):
        demo.decision_from(["reroute", "mode=any", "mode=sea"])


def test_a_model_reads_the_request_by_default(tmp_path, monkeypatch, capsys):
    seen = []

    def extract(text):
        seen.append(text)
        return rule_extractor(demo.REQUEST)

    monkeypatch.setitem(demo.MODELS, "--openai", (lambda: extract, "UNUSED_KEY", no_agents))
    main(["start"], str(tmp_path / "c.sqlite"))
    assert seen == [demo.FREE_REQUEST] and "PAUSED" in capsys.readouterr().out


def test_a_missing_key_says_how_to_run_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "load_model_key", lambda wanted: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="--offline"):
        main(["start"], str(tmp_path / "c.sqlite"))


def test_your_own_request_replaces_the_default(tmp_path, capsys):
    mine = demo.REQUEST.replace("45000", "50000")
    main(["start", mine, "--offline"], str(tmp_path / "c.sqlite"))
    out = capsys.readouterr().out
    assert mine in out and "status: DISPATCHED" in out and "MCP_SCHEMA" not in out


def test_a_mistyped_flag_shows_the_usage(tmp_path):
    with pytest.raises(SystemExit):
        main(["start", "--offlin"], str(tmp_path / "c.sqlite"))


def test_the_pause_is_readable_and_json_is_opt_in(tmp_path, capsys):
    main(["start", "--offline"], str(tmp_path / "c.sqlite"))
    out = capsys.readouterr().out
    assert "This shipment costs more than the budget: over budget by $2,200." in out
    assert "routing service failed at first" in out and '"violations"' not in out
    main(["start", "--offline", "--json"], str(tmp_path / "c.sqlite"))
    assert '"violations"' in capsys.readouterr().out
