import threading

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from freight import mcp_server, nodes
from freight.graph import build_graph

REQUEST = ("customer_id: ACME; shipper: Northwind; consignee: Rhine; origin: US; "
           "destination: DE; cargo: batteries; weight_kg: 12000; cargo_value_usd: 100000; "
           "budget_usd: 45000; deadline_days: 30; hazmat_un_number: UN3480")
WITHIN_BUDGET = REQUEST.replace("budget_usd: 45000", "budget_usd: 50000")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    mcp_server.FAULTS.clear()
    yield
    mcp_server.FAULTS.clear()


def run(request=REQUEST):
    return build_graph().invoke({"raw_request": request})


def test_both_branches_contribute():
    out = run()
    assert out["logistics"]["lane"] and out["compliance"]["duty_usd"] == 5200


def test_branches_run_concurrently(monkeypatch):
    both_inside = threading.Barrier(2, timeout=10)   # breaks if they run in turn
    real = nodes.call_tool

    def meet(*args):
        both_inside.wait()
        return real(*args)

    monkeypatch.setattr(nodes, "call_tool", meet)
    assert run()["compliance"]


def test_dispatch_approved_route():
    out = run(WITHIN_BUDGET)
    assert out["route"] == "dispatch_approved" and out["total_cost_usd"] == 47200


def test_budget_breach_route():
    out = run()
    assert out["route"] == "interrupt_for_human_override"
    assert out["violations"][0]["code"] == "BUDGET_BREACHED"


@pytest.mark.parametrize("tool,node,healthy", [
    ("find_routes", "logistics", "assess_customs"),
    ("assess_customs", "compliance", "find_routes")])
def test_schema_retry_heals_without_repeating_the_good_branch(monkeypatch, tool, node, healthy):
    calls = []
    real = nodes.call_tool
    monkeypatch.setattr(nodes, "call_tool", lambda *a: calls.append(a[0]) or real(*a))
    mcp_server.FAULTS[tool] = 2
    out = run(WITHIN_BUDGET)
    assert out["route"] == "dispatch_approved" and out["retry_counts"] == {node: 2}
    assert calls.count(tool) == 3 and calls.count(healthy) == 1


@pytest.mark.parametrize("tools", [["find_routes"], ["find_routes", "assess_customs"]])
def test_retries_are_capped(tools):
    for tool in tools:
        mcp_server.FAULTS[tool] = 99
    out = run()
    assert out["route"] == "interrupt_for_human_override"
    assert out["violations"][0]["code"] == "MCP_RETRIES_EXHAUSTED"
    assert set(out["retry_counts"].values()) == {3}


@pytest.mark.parametrize("request_text", [
    REQUEST.replace("Rhine", "Volkov Arms Trading"),
    REQUEST.replace("Rhine", "Orion Global Holdings"),
    "origin: US"])
def test_nothing_is_computed_unless_screening_is_clear(request_text):
    out = run(request_text)
    assert not out.get("logistics") and not out.get("compliance")


@pytest.mark.parametrize("second", [
    WITHIN_BUDGET.replace("cargo_value_usd: 100000", "cargo_value_usd: 200000")
    .replace("budget_usd: 50000", "budget_usd: 60000"), "origin: US"])
def test_a_new_request_on_the_same_thread_starts_clean(second):
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    mcp_server.FAULTS["find_routes"] = 1
    graph.invoke({"raw_request": REQUEST}, config)
    out = graph.invoke({"raw_request": second}, config)
    assert out["retry_counts"] == {}
    assert out["route"] == ("dispatch_approved" if out["shipment"] else None)
    if out["shipment"]:
        assert out["compliance"]["duty_usd"] == 10400
    else:
        assert not out["compliance"] and not out["logistics"] and not out["screening"]


def test_a_repeat_order_gets_its_own_quote():
    assert run()["quote_hash"] != run()["quote_hash"]
