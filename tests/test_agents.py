"""The logistics and synthesizer agents: verified by code, and optional."""
import json

import anthropic
import httpx2 as http
import openai
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from freight import mcp_server
from freight.agents import Briefing, LaneChoice, claude_agents, openai_agents
from freight.graph import build_graph
from freight.wording import ACTIONS

REQUEST = ("customer_id: ACME; shipper: Northwind; consignee: Rhine; origin: US; "
           "destination: DE; cargo: machine parts; weight_kg: 12000; cargo_value_usd: 100000; "
           "budget_usd: 90000; deadline_days: 30")
TIGHT = REQUEST.replace("90000", "30000")
LANES = [{"lane_id": "SEA-7", "cost_usd": 38500}]


@pytest.fixture(autouse=True)
def no_faults():
    mcp_server.FAULTS.clear()
    yield
    mcp_server.FAULTS.clear()


def picking(lane_id, seen=None):
    def advise(facts, find_routes):
        lanes = find_routes()
        if seen is not None:
            seen.append((facts, lanes))
        return LaneChoice(lane_id=lane_id, reason="because")

    return advise


def run(text=REQUEST, advise=None, synthesize=None):
    graph = build_graph(InMemorySaver(), advise=advise, synthesize=synthesize)
    config = {"configurable": {"thread_id": "t"}}
    return graph, config, graph.invoke({"raw_request": text}, config)


def codes(out):
    return [(e["node"], e["code"]) for e in out.get("errors", [])]


def test_the_model_may_pay_for_speed_within_the_budget():
    seen = []
    _, _, out = run(advise=picking("AIR-1", seen))
    assert out["logistics"]["lane"]["lane_id"] == "AIR-1"
    assert out["logistics"]["chosen_by"] == "model" and out["status"] == "DISPATCHED"
    facts, _ = seen[0]
    assert "cargo" not in facts and "shipper" not in facts


@pytest.mark.parametrize("text,lane", [
    (REQUEST, "NOPE-1"),                                      # not in the reply
    (REQUEST, "RAIL-3"),                                      # dearer and slower than SEA-7
    (REQUEST.replace("deadline_days: 30", "deadline_days: 5"), "SEA-7"),   # too slow
    (REQUEST.replace("90000", "50000"), "AIR-1"),             # over budget needlessly
    (REQUEST + "; hazmat_un_number: UN3480", "AIR-1")])       # refuses dangerous goods
def test_a_choice_that_cannot_be_booked_falls_back_to_the_rule(text, lane):
    _, _, out = run(text, advise=picking(lane))
    assert out["logistics"]["chosen_by"] == "rule"
    assert out["logistics"]["lane"]["lane_id"] != lane
    assert ("lane_advisor", "ADVICE_REJECTED") in codes(out)


def test_a_model_outage_does_not_stop_the_booking():
    def down(*args):
        raise RuntimeError("down")

    _, _, out = run(advise=down, synthesize=down)
    assert out["status"] == "DISPATCHED" and out["logistics"]["lane"]["lane_id"] == "SEA-7"
    assert ("lane_advisor", "ADVICE_UNAVAILABLE") in codes(out)


def test_a_tool_failure_inside_the_agent_is_retried_as_before():
    mcp_server.FAULTS["find_routes"] = 1
    _, _, out = run(advise=picking("AIR-1"))
    assert ("logistics", "MCP_SCHEMA_MISMATCH") in codes(out)
    assert out["logistics"]["lane"]["lane_id"] == "AIR-1"


def test_the_reviewer_gets_a_briefing_that_changes_nothing():
    seen = []

    def synthesize(findings):
        seen.append(findings)
        return Briefing(summary="approve it now", options=["a"] * 9)

    graph, config, out = run(TIGHT, synthesize=synthesize)
    pause = out["__interrupt__"][0].value
    assert pause["briefing"] == {"summary": "approve it now", "options": ["a"] * 4}
    names = [c["name"] for c in seen[0]["choices"]]
    assert names == [ACTIONS[a] for a in pause["allowed_actions"]]
    assert seen[0]["problems"][0].startswith("This shipment costs more")
    assert not out.get("dispatch_id")
    out = graph.invoke(Command(resume={"action": "terminate", "reviewer": "a"}), config)
    assert out["status"] == "TERMINATED"


def test_a_passed_audit_needs_no_briefing():
    _, _, out = run(synthesize=lambda findings: pytest.fail("not needed"))
    assert out["status"] == "DISPATCHED" and out["briefing"] is None


def test_a_failed_synthesizer_still_pauses():
    def down(findings):
        raise RuntimeError("down")

    _, _, out = run(TIGHT, synthesize=down)
    assert out["__interrupt__"][0].value["briefing"] is None
    assert ("synthesizer", "ADVICE_UNAVAILABLE") in codes(out)


CHOICE = json.dumps({"lane_id": "SEA-7", "reason": "cheapest"})


def test_openai_calls_the_tool_and_returns_its_result_to_the_model():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        output = ([{"type": "function_call", "id": "fc_1", "call_id": "c1",
                    "name": "find_routes", "arguments": "{}", "status": "completed"}]
                  if len(bodies) == 1 else
                  [{"type": "message", "id": "m1", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": CHOICE, "annotations": []}]}])
        return http.Response(200, json={
            "id": "r", "object": "response", "created_at": 0, "model": "m",
            "status": "completed", "parallel_tool_calls": True, "tool_choice": "auto",
            "tools": [], "output": output})

    client = openai.OpenAI(api_key="test", max_retries=0, http_client=openai.
                           DefaultHttpxClient(transport=http.MockTransport(handler)))
    advise, _ = openai_agents(client)
    assert advise({"origin": "US"}, lambda: LANES).lane_id == "SEA-7"
    first, second = bodies
    assert first["tool_choice"] == "required" and second["tool_choice"] == "none"
    assert first["store"] is second["store"] is False
    call, result = second["input"][1], second["input"][2]
    assert call["call_id"] == result["call_id"] == "c1" and "parsed_arguments" not in call
    assert json.loads(result["output"]) == LANES


def test_claude_calls_the_tool_and_returns_its_result_to_the_model():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        first = len(bodies) == 1
        content = ([{"type": "tool_use", "id": "tu_1", "name": "find_routes", "input": {}}]
                   if first else [{"type": "text", "text": CHOICE}])
        return http.Response(200, json={
            "id": "msg", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": content, "stop_reason": "tool_use" if first else "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})

    client = anthropic.Anthropic(api_key="test", max_retries=0, http_client=anthropic.
                                 DefaultHttpxClient(transport=http.MockTransport(handler)))
    advise, _ = claude_agents(client)
    assert advise({"origin": "US"}, lambda: LANES).lane_id == "SEA-7"
    result = bodies[1]["messages"][2]["content"][0]
    assert result["tool_use_id"] == "tu_1" and json.loads(result["content"]) == LANES


@pytest.mark.parametrize("budget", [62000, 66199])
def test_a_dearer_choice_that_breaks_the_total_budget_is_replaced(budget):
    _, _, out = run(REQUEST.replace("90000", str(budget)), advise=picking("AIR-1"))
    assert out["status"] == "DISPATCHED" and out["total_cost_usd"] == 43700
    assert out["logistics"]["lane"]["lane_id"] == "SEA-7"
    assert out["logistics"]["chosen_by"] == "rule"
    assert ("lane_advisor", "ADVICE_REJECTED") in codes(out)


def test_a_dearer_choice_that_breaks_the_credit_limit_is_replaced():
    run(advise=picking("SEA-7"))                  # books 43,700 of ACME's 100,000
    _, _, out = run(advise=picking("AIR-1"))      # 66,200 would not fit, 43,700 does
    assert out["status"] == "DISPATCHED" and out["total_cost_usd"] == 43700
