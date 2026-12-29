import pytest

from freight.routing import after_auditor, after_dispatch, after_human, after_router, after_sanctions


def test_only_a_parsed_shipment_is_screened():
    assert after_router({"shipment": {"origin": "US"}}) == "sanctions"
    assert after_router({"shipment": None}) == "human"


@pytest.mark.parametrize("status,target", [("CLEAR", "fanout"), ("REVIEW", "human"),
                                           ("UNKNOWN", "human"), ("DENIED", "blocked")])
def test_only_clear_screening_proceeds(status, target):
    assert after_sanctions({"screening": {"status": status}}) == target


@pytest.mark.parametrize("route", ["dispatch_approved", "trigger_mcp_schema_retry",
                                   "interrupt_for_human_override"])
def test_auditor_edge_follows_the_recorded_route(route):
    assert after_auditor({"route": route}) == route


@pytest.mark.parametrize("decision,target", [
    (None, "human"), ({"action": "terminate"}, "end"),
    ({"action": "approve_override"}, "dispatch"), ({"action": "reroute"}, "sanctions")])
def test_human_decision_routing(decision, target):
    assert after_human({"human_decision": decision}) == target


def test_a_held_dispatch_returns_to_a_human():
    assert after_dispatch({"status": None}) == "human"
    assert after_dispatch({"status": "DISPATCHED"}) == "end"
