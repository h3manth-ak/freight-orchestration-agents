import pytest

from freight.parser import llm_extractor, rule_extractor
from freight.state import Shipment


def test_reads_key_value_text():
    assert rule_extractor("origin: US;\n destination : DE ;") == {
        "origin": "US", "destination": "DE"}


def test_unknown_keys_are_kept_for_validation():
    assert rule_extractor("hazmat_un: UN3480") == {"hazmat_un": "UN3480"}


@pytest.mark.parametrize("text", ["origin: US; contains UN3480", "origin: US; origin: DE"])
def test_nothing_is_silently_dropped(text):
    with pytest.raises(ValueError):
        rule_extractor(text)


def test_llm_extractor_asks_for_the_shipment_schema():
    seen = {}

    class FakeModel:
        def with_structured_output(self, schema):
            seen["schema"] = schema
            return self

        def invoke(self, messages):
            seen["messages"] = messages
            return Shipment(customer_id="C", shipper="S", consignee="R", origin="US",
                            destination="DE", cargo="x", weight_kg=1, cargo_value_usd=1,
                            budget_usd=1, deadline_days=1)

    assert llm_extractor(FakeModel())("ship it")["origin"] == "US"
    assert seen["schema"] is Shipment and seen["messages"][1] == ("human", "ship it")


@pytest.mark.parametrize("separator", [", hazmat_un_number: ", " | hazmat_un_number: "])
def test_missed_separator_is_refused(separator):
    with pytest.raises(ValueError):
        rule_extractor(f"cargo: batteries{separator}UN3480")


def test_any_line_break_separates_fields():
    assert rule_extractor("origin: US\rdestination: DE") == {
        "origin": "US", "destination": "DE"}
