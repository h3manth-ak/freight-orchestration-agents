import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from freight import artifacts, nodes
from freight.nodes import dispatch

STATE = {"quote_hash": "q1", "route": "dispatch_approved", "total_cost_usd": 5,
         "shipment": {"customer_id": "ACME"}, "screening": {"ref": "sha256:s"}}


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


def test_an_interrupted_write_is_not_a_booking(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(nodes.json, "dump", fail)
    with pytest.raises(OSError):
        dispatch(STATE)
    assert not list((artifacts.root() / "dispatch").iterdir())
    monkeypatch.undo()


def test_bookings_use_up_credit():
    dispatch({**STATE, "total_cost_usd": 60_000})
    assert nodes.available_credit("ACME") == 40_000
    held = dispatch({**STATE, "quote_hash": "q2", "total_cost_usd": 60_000})
    assert held["violations"][0]["code"] == "CREDIT_EXCEEDED" and "status" not in held


def test_record_names_the_screening_it_relied_on():
    record = artifacts.root() / "dispatch" / f"{dispatch(STATE)['dispatch_id']}.json"
    assert '"screening_ref": "sha256:s"' in record.read_text()


def test_replaying_an_approved_booking_does_not_screen_again(monkeypatch):
    approved = {**STATE, "route": "interrupt_for_human_override",
                "human_decision": {"action": "approve_override", "quote_hash": "q1"}}
    monkeypatch.setattr(nodes, "sanctions_agent",
                        lambda state: {"screening": {"status": "CLEAR", "ref": "sha256:t"}})
    first = dispatch(approved)
    monkeypatch.setattr(nodes, "sanctions_agent", lambda state: pytest.fail("screened"))
    assert dispatch(approved)["dispatch_id"] == first["dispatch_id"]


def test_concurrent_orders_cannot_overdraw_the_credit(monkeypatch):
    real = nodes.json.dump

    def slow(*args, **kwargs):
        time.sleep(0.2)   # hold the gap between the credit check and the booking
        real(*args, **kwargs)

    monkeypatch.setattr(nodes.json, "dump", slow)
    orders = [{**STATE, "quote_hash": q, "total_cost_usd": 60_000} for q in ("q1", "q2")]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(dispatch, orders))
    assert sorted(r.get("status") or "HELD" for r in results) == ["DISPATCHED", "HELD"]


def test_record_describes_the_booking():
    state = {**STATE, "logistics": {"lane": {"lane_id": "SEA-7", "mode": "sea"}},
             "compliance": {"duty_usd": 2, "hazmat_surcharge_usd": 1,
                            "documents": ["dangerous_goods_declaration"]},
             "decisions": [{"action": "reroute", "changes": {"budget_usd": [1, 9]}}]}
    path = artifacts.root() / "dispatch" / f"{dispatch(state)['dispatch_id']}.json"
    record = json.loads(path.read_text())
    assert record["lane"]["mode"] == "sea" and record["duty_usd"] == 2
    assert record["documents"] == ["dangerous_goods_declaration"]
    assert record["decisions"] == state["decisions"]


def test_only_an_approval_is_recorded_as_one():
    state = {**STATE, "human_decision": {"action": "reroute", "reviewer": "a"}}
    path = artifacts.root() / "dispatch" / f"{dispatch(state)['dispatch_id']}.json"
    assert json.loads(path.read_text())["approval"] is None
