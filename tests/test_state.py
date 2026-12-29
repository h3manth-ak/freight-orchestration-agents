import pytest
from langchain_core.messages import AIMessage, RemoveMessage
from pydantic import ValidationError

from freight.state import (MAX_ERRORS, MAX_MESSAGES, RESET, Shipment, add_counts,
                           bounded_errors, bounded_messages)


def test_messages_are_windowed():
    new = [AIMessage(content=str(i), id=str(i)) for i in range(MAX_MESSAGES + 5)]
    kept = bounded_messages([], new)
    assert len(kept) == MAX_MESSAGES and kept[0].content == "5"


def test_messages_can_be_removed_by_id():
    old = [AIMessage(content="a", id="1")]
    assert bounded_messages(old, [RemoveMessage(id="1")]) == []


def test_error_history_keeps_newest():
    out = bounded_errors(list(range(MAX_ERRORS)), [99])
    assert len(out) == MAX_ERRORS and out[-1] == 99 and out[0] == 1


def test_counts_accumulate_across_branches():
    counts = add_counts({"logistics": 1}, {"compliance": 1})
    assert add_counts(counts, {"logistics": 1}) == {"logistics": 2, "compliance": 1}


def test_counts_reset():
    assert add_counts({"logistics": 3}, {RESET: 1}) == {}


@pytest.mark.parametrize("field,value", [("origin", "usa"), ("weight_kg", 0),
                                         ("budget_usd", -1), ("hazmat_un_number", "3480")])
def test_shipment_rejects_bad_values(field, value):
    good = dict(customer_id="C", shipper="S", consignee="R", origin="US", destination="DE",
                cargo="x", weight_kg=1, cargo_value_usd=1, budget_usd=1, deadline_days=1)
    with pytest.raises(ValidationError):
        Shipment(**{**good, field: value})
