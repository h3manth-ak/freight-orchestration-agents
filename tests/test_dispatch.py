import pytest

from freight import artifacts
from freight.nodes import dispatch

STATE = {"quote_hash": "q1", "route": "dispatch_approved", "shipment": {}, "total_cost_usd": 5}


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))


def test_replay_books_once():
    first = dispatch(STATE)
    record = artifacts.root() / "dispatch" / f"{first['dispatch_id']}.json"
    before = record.read_text()
    assert dispatch({**STATE, "total_cost_usd": 9})["dispatch_id"] == first["dispatch_id"]
    assert record.read_text() == before


@pytest.mark.parametrize("state", [
    {**STATE, "quote_hash": None},
    {**STATE, "route": "interrupt_for_human_override"},
    {**STATE, "route": "interrupt_for_human_override",
     "human_decision": {"action": "approve_override", "quote_hash": "old"}}])
def test_unapproved_quotes_are_never_booked(state):
    with pytest.raises(RuntimeError):
        dispatch(state)
