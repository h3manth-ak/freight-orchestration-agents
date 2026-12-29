"""Several shipments, the itemised quote, schema rediscovery and the loop limits."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp.server.mcpserver import MCPServer

from freight import mcp_client, mcp_server, nodes
from freight.graph import build_graph
from freight.mcp_client import ToolFailure, check_contract
from freight.parser import Draft, MultipleShipments, UnidentifiedHazard, draft_fields

REQUEST = ("customer_id: ACME; shipper: Northwind; consignee: Rhine; origin: US; "
           "destination: DE; cargo: batteries; weight_kg: 12000; cargo_value_usd: 100000; "
           "budget_usd: 45000; deadline_days: 30; hazmat_un_number: UN3480")
ROUTE_ARGS = {"origin": "US", "destination": "DE", "weight_kg": 10, "hazmat": False}


@pytest.fixture(autouse=True)
def no_faults():
    mcp_server.FAULTS.clear()
    yield
    mcp_server.FAULTS.clear()


def draft(**changes):
    empty = dict.fromkeys(Draft.model_fields)
    return Draft(**{**empty, "intent": "freight_request", "other_parties": [],
                    "dangerous_goods": False, "unidentified_hazard": False,
                    "multiple_shipments": False, **changes})


def start(extract=None, text=REQUEST):
    args = (InMemorySaver(), extract) if extract else (InMemorySaver(),)
    graph, config = build_graph(*args), {"configurable": {"thread_id": "t"}}
    return graph, config, graph.invoke({"raw_request": text}, config)


def resume(graph, config, action, **more):
    decision = {"action": action, "reviewer": "a", **more}
    return graph.invoke(Command(resume=decision), config)


def pause(out):
    return out["__interrupt__"][0].value


@pytest.mark.parametrize("intent", ["freight_request", "off_topic"])
def test_several_shipments_are_never_reduced_to_one(intent):
    with pytest.raises(MultipleShipments):
        draft_fields(draft(intent=intent, multiple_shipments=True))


def test_an_unnumbered_hazard_outranks_several_shipments():
    with pytest.raises(UnidentifiedHazard):
        draft_fields(draft(multiple_shipments=True, unidentified_hazard=True))


def test_several_shipments_reach_a_human_before_screening():
    _, _, out = start(lambda text: draft_fields(draft(multiple_shipments=True)))
    assert pause(out)["violations"][0]["code"] == "MULTIPLE_SHIPMENTS"
    assert not out.get("screening") and "retry_extraction" not in pause(out)["allowed_actions"]


def test_the_pause_itemises_the_total_and_its_sources():
    _, _, out = start()
    quote = pause(out)["quote"]
    assert [line["usd"] for line in quote["lines"]] == [38500, 5200, 3500]
    assert sum(line["usd"] for line in quote["lines"]) == quote["total_usd"] == 47200
    assert quote["over_budget_usd"] == 2200
    assert quote["lines"][2]["source"] == "3B compliance"
    assert quote["lines"][2]["ref"] == pause(out)["provenance"]["compliance"]


def test_there_is_no_quote_without_both_results():
    mcp_server.FAULTS["find_routes"] = 99
    _, _, out = start()
    assert pause(out)["quote"] is None


def test_the_mock_contract_accepts_our_calls():
    check_contract("find_routes", ROUTE_ARGS)
    check_contract("assess_customs", {"origin": "US", "destination": "DE",
                                      "cargo_value_usd": 1, "hazmat_un_number": None})


def changed_server():
    server = MCPServer("changed")

    @server.tool()
    def find_routes(origin: str, destination: str, weight_kg: str, mode: str) -> dict:
        return {}

    return server


def test_a_changed_contract_is_described(monkeypatch):
    monkeypatch.setattr(mcp_client, "TARGET", changed_server())
    with pytest.raises(ToolFailure) as caught:
        check_contract("find_routes", ROUTE_ARGS)
    assert caught.value.code == "MCP_CONTRACT_CHANGED"
    for part in ("no longer accepts hazmat", "now requires mode", "type of weight_kg"):
        assert part in caught.value.detail
    with pytest.raises(ToolFailure, match="no longer offered"):
        check_contract("assess_customs", {})


def test_the_schema_is_fetched_only_after_a_malformed_reply(monkeypatch):
    checked = []
    monkeypatch.setattr(nodes, "check_contract", lambda tool, args: checked.append(tool))
    start()
    assert checked == []
    mcp_server.FAULTS["find_routes"] = 1
    start()
    assert checked == ["find_routes"]


def test_a_changed_contract_stops_the_retries(monkeypatch):
    calls = []
    real = nodes.call_tool
    monkeypatch.setattr(nodes, "call_tool", lambda *a: calls.append(a[0]) or real(*a))

    def changed(tool, args):
        raise ToolFailure("MCP_CONTRACT_CHANGED", "changed")

    monkeypatch.setattr(nodes, "check_contract", changed)
    mcp_server.FAULTS["find_routes"] = 1
    _, _, out = start()
    assert pause(out)["violations"][0]["code"] == "MCP_RETRIES_EXHAUSTED"
    assert calls.count("find_routes") == 1
    assert pause(out)["recent_errors"][-1]["code"] == "MCP_CONTRACT_CHANGED"


@pytest.mark.parametrize("faults,status", [(1, "CLEAR"), (3, "UNKNOWN")])
def test_screening_still_fails_closed_around_the_schema_check(faults, status):
    mcp_server.FAULTS["screen_entities"] = faults
    out = nodes.sanctions_agent({"shipment": {"customer_id": "A", "shipper": "B",
                                              "consignee": "C"}})
    assert out["screening"]["status"] == status


def test_extraction_retries_are_capped():
    calls = []

    def down(text):
        calls.append(text)
        raise RuntimeError("model unavailable")

    graph, config, out = start(down)
    for _ in range(3):
        out = resume(graph, config, "retry_extraction")
    assert len(calls) == 4 and "retry_extraction" not in pause(out)["allowed_actions"]
    out = resume(graph, config, "retry_extraction")
    assert len(calls) == 4 and out["errors"][-1]["code"] == "INVALID_DECISION"


def test_replans_after_a_screening_outage_are_capped():
    mcp_server.FAULTS["screen_entities"] = 999
    graph, config, out = start()
    for _ in range(3):
        out = resume(graph, config, "reroute")
    assert pause(out)["allowed_actions"] == ["terminate"] and out["reroute_count"] == 0
