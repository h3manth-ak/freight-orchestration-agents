import threading

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from freight import mcp_server, nodes
from freight.graph import build_graph
from freight.parser import rule_extractor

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


def start(request=REQUEST):
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    return graph, config, graph.invoke({"raw_request": request}, config)


def run(request=REQUEST):
    return start(request)[2]


def paused(out):
    return out["__interrupt__"][0].value


def resume(graph, config, **decision):
    return graph.invoke(Command(resume={"reviewer": "ops", **decision}), config)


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


def test_within_budget_dispatches():
    assert run(WITHIN_BUDGET)["status"] == "DISPATCHED"


def test_override_resumes_and_dispatches():
    graph, config, out = start()
    info = paused(out)
    assert info["projected_usd"] == 47200 and "approve_override" in info["allowed_actions"]
    out = resume(graph, config, action="approve_override", quote_hash=info["quote_hash"])
    assert out["status"] == "DISPATCHED"


def test_refused_decision_pauses_again():
    graph, config, _ = start()
    out = resume(graph, config, action="approve_override", quote_hash="old")
    assert paused(out) and not out.get("status")


def test_terminate_ends_without_booking():
    graph, config, _ = start()
    out = resume(graph, config, action="terminate")
    assert out["status"] == "TERMINATED" and not out.get("dispatch_id")


def test_reroute_rescreens_and_requotes():
    graph, config, _ = start()
    out = resume(graph, config, action="reroute", updates={"budget_usd": 50000})
    assert out["status"] == "DISPATCHED" and out["reroute_count"] == 1
    assert sum("screening" in m.content for m in out["messages"]) == 2


def test_reroute_recovers_from_exhausted_retries():
    mcp_server.FAULTS["find_routes"] = 3
    graph, config, out = start(WITHIN_BUDGET)
    assert paused(out)["violations"][0]["code"] == "MCP_RETRIES_EXHAUSTED"
    assert resume(graph, config, action="reroute")["status"] == "DISPATCHED"


def test_incomplete_request_can_be_completed_by_a_human():
    graph, config, out = start(WITHIN_BUDGET.replace("consignee: Rhine; ", ""))
    assert paused(out)["raw_request"]
    fields = dict(part.split(": ") for part in WITHIN_BUDGET.split("; "))
    assert resume(graph, config, action="reroute", updates=fields)["status"] == "DISPATCHED"


def test_possible_sanctions_match_cannot_be_approved():
    graph, config, out = start(WITHIN_BUDGET.replace("Rhine", "Orion Global Holdings"))
    out = resume(graph, config, action="approve_override", quote_hash=None)
    assert paused(out) and not out.get("logistics")


def test_hazmat_beyond_the_kept_text_is_still_required():
    graph, config, _ = start("x" * 5000 + " UN3480")
    fields = dict(part.split(": ") for part in WITHIN_BUDGET.split("; "))
    del fields["hazmat_un_number"]
    out = resume(graph, config, action="reroute", updates=fields)
    assert paused(out) and out["errors"][-1]["code"] == "HAZMAT_UNRESOLVED"


@pytest.mark.parametrize("watchlist,status", [("DENIED", "BLOCKED_SANCTIONS"), ("REVIEW", None)])
def test_a_party_listed_during_the_pause_is_not_dispatched(monkeypatch, watchlist, status):
    graph, config, out = start()
    monkeypatch.setattr(mcp_server, watchlist, {"rhine"})
    out = resume(graph, config, action="approve_override",
                 quote_hash=paused(out)["quote_hash"])
    assert out.get("status") == status and not out.get("dispatch_id")
    if status is None:
        assert "approve_override" not in paused(out)["allowed_actions"]


def test_an_override_is_held_if_screening_is_down():
    graph, config, out = start()
    mcp_server.FAULTS["screen_entities"] = 99
    out = resume(graph, config, action="approve_override",
                 quote_hash=paused(out)["quote_hash"])
    assert not out.get("dispatch_id")
    assert paused(out)["violations"][0]["code"] == "SCREENING_UNAVAILABLE"


def test_old_quote_is_refused_after_a_reroute():
    graph, config, out = start()
    old = paused(out)["quote_hash"]
    out = resume(graph, config, action="reroute", updates={"budget_usd": 46000})
    assert paused(out)["quote_hash"] != old
    out = resume(graph, config, action="approve_override", quote_hash=old)
    assert out["errors"][-1]["code"] == "STALE_APPROVAL" and not out.get("dispatch_id")
    out = resume(graph, config, action="approve_override",
                 quote_hash=paused(out)["quote_hash"])
    assert out["status"] == "DISPATCHED"


def test_reroute_cap_end_to_end():
    graph, config, out = start()
    for _ in range(2):
        out = resume(graph, config, action="reroute")
    assert paused(out)["allowed_actions"] == ["terminate", "approve_override"]


@pytest.mark.parametrize("decision", ["approve", {}, {"action": "reroute"}])
def test_malformed_resume_values_pause_again(decision):
    graph, config, _ = start()
    out = graph.invoke(Command(resume=decision), config)
    assert paused(out) and not out.get("status") and not out.get("dispatch_id")
    # LangGraph reads {} as "resume nothing", so only other values reach the node
    if decision != {}:
        assert out["errors"][-1]["code"] == "INVALID_DECISION"


def test_rejected_input_is_not_retried(monkeypatch):
    calls = []
    real = nodes.call_tool
    monkeypatch.setattr(nodes, "call_tool", lambda *a: calls.append(a[0]) or real(*a))
    out = run(WITHIN_BUDGET.replace("destination: DE", "destination: ZZ"))
    assert paused(out)["violations"][0]["code"] == "MCP_RETRIES_EXHAUSTED"
    assert sorted(calls) == ["assess_customs", "find_routes"]


def test_an_outage_at_dispatch_does_not_strand_the_order():
    graph, config, _ = start()
    for _ in range(2):   # use up both reroutes
        out = resume(graph, config, action="reroute")
    mcp_server.FAULTS["screen_entities"] = 3
    out = resume(graph, config, action="approve_override",
                 quote_hash=paused(out)["quote_hash"])
    assert "reroute" in paused(out)["allowed_actions"]
    out = resume(graph, config, action="reroute")
    out = resume(graph, config, action="approve_override",
                 quote_hash=paused(out)["quote_hash"])
    assert out["status"] == "DISPATCHED" and out["reroute_count"] == 2


def test_a_cleared_match_carries_on_to_dispatch():
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "clear"}}
    text = REQUEST.replace("consignee: Rhine;", "consignee: Orion Global Holdings;").replace("45000", "60000")
    out = graph.invoke({"raw_request": text}, config)
    pause = out["__interrupt__"][0].value
    assert "clear_match" in pause["allowed_actions"]
    out = graph.invoke(Command(resume={
        "action": "clear_match", "reviewer": "a", "reason": "different company",
        "clear_token": pause["clear_token"]}), config)
    assert out["status"] == "DISPATCHED"


def test_the_pause_says_why_a_decision_was_refused():
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "why"}}
    graph.invoke({"raw_request": REQUEST}, config)
    out = graph.invoke(Command(resume={"action": "approve_override", "reviewer": "a",
                                       "quote_hash": "old"}), config)
    assert out["__interrupt__"][0].value["recent_errors"][-1]["code"] == "STALE_APPROVAL"


def test_extraction_can_be_retried_after_an_outage():
    calls = []

    def flaky(text):
        calls.append(text)
        if len(calls) < 3:
            raise RuntimeError("model unavailable")
        return rule_extractor(text)

    graph = build_graph(InMemorySaver(), flaky)
    config = {"configurable": {"thread_id": "retry"}}
    out = graph.invoke({"raw_request": REQUEST}, config)
    assert "retry_extraction" in out["__interrupt__"][0].value["allowed_actions"]
    out = graph.invoke(Command(resume={"action": "retry_extraction", "reviewer": "a"}), config)
    out = graph.invoke(Command(resume={"action": "retry_extraction", "reviewer": "b"}), config)
    assert calls == [REQUEST] * 3 and out["shipment"]["budget_usd"] == 45000
    assert [d["reviewer"] for d in out["decisions"]] == ["a", "b"]


def test_the_offline_parser_does_not_offer_a_retry():
    _, _, out = start("free text it cannot read")
    assert "retry_extraction" not in out["__interrupt__"][0].value["allowed_actions"]
