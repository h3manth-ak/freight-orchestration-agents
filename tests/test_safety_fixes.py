"""Disguised names, a hazard flag kept through rejection, and domestic requests."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from freight.graph import build_graph
from freight.nodes import make_router, sanctions_agent, un_numbers
from freight.parser import Draft, draft_fields, rule_extractor
from freight.state import Shipment

SHIPMENT = dict(customer_id="ACME", shipper="Northwind", consignee="Rhine", origin="US",
                destination="DE", cargo="paint", weight_kg=10, cargo_value_usd=100,
                budget_usd=90000, deadline_days=30)


def screen(name):
    shipment = Shipment(**{**SHIPMENT, "consignee": name}).model_dump()
    return sanctions_agent({"shipment": shipment})["screening"]["status"]


@pytest.mark.parametrize("name", [
    "Volkov\u034f Arms Trading", "Volkov\ufe0f Arms Trading", "Volkov\u200b Arms Trading",
    "V\u00f3lkov Arms Tr\u00e4ding", "Vo\u0301lkov Arms Trading", "VOLKOV ARMS TRADING"])
def test_a_disguised_denied_name_is_still_denied(name):
    assert screen(name) == "DENIED"


@pytest.mark.parametrize("name", ["V\u043elkov Arms Trading", "Rhine \u041aoatings",
                                  "Volkov\u3164 Arms Trading X\u00f8",
                                  "Volkov\x01 Arms Trading", "Volkov\x7f Arms Trading",
                                  "Volkov\u2800 Arms Trading", "V\u3007lkov Arms Trading",
                                  "V\u07c0lkov Arms Trading", "Volkov\u0903 Arms Trading",
                                  "Volkov\U000e0000 Arms Trading"])
def test_a_name_the_lists_cannot_be_compared_with_goes_to_a_human(name):
    assert screen(name) == "REVIEW"


def test_an_accented_name_off_the_lists_is_clear():
    assert screen("M\u00fcller Stra\u00dfe") == "CLEAR"


def test_an_invisible_character_cannot_hide_a_un_number():
    assert un_numbers("UN34\u034f80") == ["UN3480"]


def draft(**changes):
    base = dict.fromkeys(Draft.model_fields)
    base.update(SHIPMENT, intent="freight_request", other_parties=[],
                dangerous_goods=True, unidentified_hazard=False,
                multiple_shipments=False, hazmat_un_number="UN3480")
    return Draft(**{**base, **changes})


@pytest.mark.parametrize("changes", [
    {"budget_usd": None}, {"multiple_shipments": True}, {},
    {"budget_usd": None, "dangerous_goods": False},
    {"multiple_shipments": True, "dangerous_goods": False}])
def test_a_rejected_dangerous_request_still_needs_a_un_number(changes):
    # the number the model reported is not one the text check can find
    graph = build_graph(InMemorySaver(), lambda text: draft_fields(draft(**changes)))
    config = {"configurable": {"thread_id": "t"}}
    out = graph.invoke({"raw_request": "dangerous goods class 9, number 3480"}, config)
    updates = {k: v for k, v in SHIPMENT.items()}
    out = graph.invoke(Command(resume={"action": "reroute", "reviewer": "a",
                                       "updates": updates}), config)
    assert out.get("status") is None and out["refusal"]["code"] == "HAZMAT_UNRESOLVED"


def test_a_domestic_request_is_not_accepted():
    text = "; ".join(f"{k}: {v}" for k, v in {**SHIPMENT, "destination": "US"}.items())
    out = make_router(rule_extractor)({"raw_request": text})
    assert out["shipment"] is None
    assert out["violations"][0]["detail"] == "missing/invalid: destination"


def request_text(**changes):
    return "; ".join(f"{k}: {v}" for k, v in {**SHIPMENT, **changes}.items())


def complete(text, **updates):
    """Reject a request offline, then let a reviewer fill in the fields."""
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke({"raw_request": text}, config)
    decision = {"action": "reroute", "reviewer": "a", "updates": {**SHIPMENT, **updates}}
    return graph.invoke(Command(resume=decision), config)


@pytest.mark.parametrize("tail", ["hazmat_un: 3480", "hazmat_un_number: 3480; fragile",
                                  "dangerous goods: yes"])
def test_a_hazard_the_offline_reader_rejects_still_needs_a_un_number(tail):
    out = complete(f"{request_text()}; {tail}")
    assert out.get("status") is None and out["refusal"]["code"] == "HAZMAT_UNRESOLVED"


def test_a_reviewer_cannot_complete_a_domestic_shipment():
    out = complete("origin: US", destination="US")
    assert out.get("status") is None and out["refusal"]["code"] == "INVALID_UPDATES"
