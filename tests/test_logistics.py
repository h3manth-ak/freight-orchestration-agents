import pytest

from freight import mcp_server
from freight.nodes import logistics_agent

SHIPMENT = {"origin": "US", "destination": "DE", "weight_kg": 10, "deadline_days": 30,
            "hazmat_un_number": None, "cargo_value_usd": 100_000}


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    mcp_server.FAULTS.clear()
    yield
    mcp_server.FAULTS.clear()


def route(shipment=(), **state):
    return logistics_agent({"shipment": {**SHIPMENT, **dict(shipment)}, **state})


def lane(out):
    return out["logistics"]["lane"]["lane_id"]


def test_picks_the_cheapest_lane_within_the_deadline():
    assert lane(route()) == "SEA-7"
    assert lane(route({"deadline_days": 5})) == "AIR-1"


def test_impossible_deadline_still_returns_a_lane_to_audit():
    assert lane(route({"deadline_days": 1})) == "SEA-7"


def test_allowed_modes_filter_lanes():
    assert lane(route(allowed_modes=["rail"])) == "RAIL-3"
    assert route(allowed_modes=["road"])["logistics"]["lane"] is None


def test_failure_is_counted_and_recorded():
    mcp_server.FAULTS["find_routes"] = 1
    out = route(retry_counts={"logistics": 1})
    assert out["retry_counts"] == {"logistics": 1} and out["errors"][0]["attempt"] == 2
    assert "logistics" not in out


def test_completed_branch_is_not_repeated():
    mcp_server.FAULTS["find_routes"] = 1
    assert route(logistics={"lane": None}) == {} and mcp_server.FAULTS["find_routes"] == 1


def test_dangerous_goods_only_travel_on_lanes_that_accept_them():
    hazmat = {"hazmat_un_number": "UN3480", "deadline_days": 5}
    assert lane(route(hazmat)) == "SEA-7"        # AIR-1 is faster but refuses them
    assert route(hazmat, allowed_modes=["air"])["logistics"]["lane"] is None
