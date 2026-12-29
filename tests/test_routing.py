import pytest

from freight.routing import after_auditor, after_router, after_sanctions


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
