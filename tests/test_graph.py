import threading

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from freight import mcp_server, nodes
from freight.graph import build_graph

REQUEST = ("customer_id: ACME; shipper: Northwind; consignee: Rhine; origin: US; "
           "destination: DE; cargo: batteries; weight_kg: 12000; cargo_value_usd: 100000; "
           "budget_usd: 45000; deadline_days: 30; hazmat_un_number: UN3480")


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


def test_one_failing_branch_does_not_lose_the_other():
    mcp_server.FAULTS["find_routes"] = 1
    out = run()
    assert out["compliance"] and not out.get("logistics")
    assert out["retry_counts"] == {"logistics": 1}


@pytest.mark.parametrize("request_text", [
    REQUEST.replace("Rhine", "Volkov Arms Trading"),
    REQUEST.replace("Rhine", "Orion Global Holdings"),
    "origin: US"])
def test_nothing_is_computed_unless_screening_is_clear(request_text):
    out = run(request_text)
    assert not out.get("logistics") and not out.get("compliance")


@pytest.mark.parametrize("second", [
    REQUEST.replace("cargo_value_usd: 100000", "cargo_value_usd: 200000"), "origin: US"])
def test_a_new_request_on_the_same_thread_starts_clean(second):
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    mcp_server.FAULTS["find_routes"] = 1
    graph.invoke({"raw_request": REQUEST}, config)
    out = graph.invoke({"raw_request": second}, config)
    assert out["retry_counts"] == {}
    if out["shipment"]:
        assert out["compliance"]["duty_usd"] == 10400
    else:
        assert not out["compliance"] and not out["logistics"] and not out["screening"]
