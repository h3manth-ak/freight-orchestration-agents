import pytest
from langchain_core.messages import AIMessage, RemoveMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from freight.state import (MAX_DETAIL, MAX_ERRORS, MAX_MESSAGES, RESET, AgentState,
                           Shipment, add_counts, bounded_errors, bounded_messages)


def test_messages_are_windowed():
    new = [AIMessage(content=str(i), id=str(i)) for i in range(MAX_MESSAGES + 5)]
    kept = bounded_messages([], new)
    assert len(kept) == MAX_MESSAGES and kept[0].content == "5"


def test_messages_can_be_removed_by_id():
    old = [AIMessage(content="a", id="1")]
    assert bounded_messages(old, [RemoveMessage(id="1")]) == []


def error(detail):
    return {"node": "n", "code": "c", "detail": detail, "attempt": 1}


def test_error_history_keeps_newest_and_caps_detail():
    old = [error(str(i)) for i in range(MAX_ERRORS)]
    out = bounded_errors(old, [error("z" * 999)])
    assert len(out) == MAX_ERRORS and out[0]["detail"] == "1"
    assert len(out[-1]["detail"]) == MAX_DETAIL


def test_counts_accumulate_across_branches():
    counts = add_counts({"logistics": 1}, {"compliance": 1})
    assert add_counts(counts, {"logistics": 1}) == {"logistics": 2, "compliance": 1}


def test_counts_reset():
    assert add_counts({"logistics": 3}, {RESET: 1}) == {}


GOOD = dict(customer_id="C", shipper="S", consignee="R", origin="US", destination="DE",
            cargo="x", weight_kg=1, cargo_value_usd=1, budget_usd=1, deadline_days=1)


def test_valid_shipment_is_accepted_and_trimmed():
    s = Shipment(**{**GOOD, "customer_id": " C-1 ", "hazmat_un_number": "UN3480"})
    assert s.customer_id == "C-1" and s.hazmat_un_number == "UN3480"


@pytest.mark.parametrize("field,value", [
    ("origin", "usa"), ("destination", "D"), ("weight_kg", 0), ("budget_usd", -1),
    ("hazmat_un_number", "3480"), ("hazmat_un", "UN3480"), ("consignee", "   "),
    ("cargo_value_usd", 10**20), ("budget_usd", True)])
def test_shipment_rejects_bad_values(field, value):
    with pytest.raises(ValidationError) as caught:
        Shipment(**{**GOOD, field: value})
    assert caught.value.errors()[0]["loc"] == (field,)


def test_parallel_nodes_merge_shared_keys_in_a_compiled_graph():
    def branch(name):
        def node(state):
            return {"retry_counts": {name: 1}, "messages": [AIMessage(content=name)],
                    "errors": [{"node": name, "code": "c", "detail": "d", "attempt": 1}]}
        return node

    g = StateGraph(AgentState)
    for name in ("a", "b"):
        g.add_node(name, branch(name))
        g.add_edge(START, name)
    g.add_edge(["a", "b"], END)
    out = g.compile().invoke({})
    assert out["retry_counts"] == {"a": 1, "b": 1}
    assert len(out["errors"]) == 2 and len(out["messages"]) == 2


def test_party_names_are_normalised():
    s = Shipment(**{**GOOD, "consignee": "Volkov  Arms\u200b Trading",
                    "other_parties": [" Orion\u00a0Global "]})
    assert s.consignee == "Volkov Arms Trading" and s.other_parties == ["Orion Global"]
