from freight.nodes import un_numbers
import time

import pytest

from freight.nodes import MAX_REQUEST, make_router, un_numbers
from freight.parser import rule_extractor

REQUEST = ("customer_id: ACME; shipper: Northwind; consignee: Rhine; origin: US; "
           "destination: DE; cargo: batteries; weight_kg: 12000; cargo_value_usd: 100000; "
           "budget_usd: 45000; deadline_days: 30; hazmat_un_number: UN3480")
router = make_router(rule_extractor)


def code(update):
    return update["violations"][0]["code"]


def test_valid_request_is_structured_and_raw_text_cleared():
    out = router({"raw_request": REQUEST})
    assert out["shipment"]["budget_usd"] == 45000 and out["raw_request"] == ""
    assert out["violations"] == []


def test_missing_fields_are_named():
    out = router({"raw_request": "origin: US"})
    assert out["shipment"] is None and code(out) == "INCOMPLETE_REQUEST"
    assert "consignee" in out["violations"][0]["detail"]


def test_mistyped_hazmat_key_is_rejected():
    out = router({"raw_request": REQUEST.replace("hazmat_un_number", "hazmat_un")})
    assert out["shipment"] is None and "hazmat_un" in out["violations"][0]["detail"]


def test_oversized_and_empty_requests_never_reach_the_extractor():
    def explode(text):
        raise AssertionError("extractor called")

    for text in ("x" * (MAX_REQUEST + 1), "  "):
        assert code(make_router(explode)({"raw_request": text})) == "INVALID_REQUEST"


def test_extractor_crash_goes_to_a_human():
    def crash(text):
        raise TimeoutError("model timed out")

    assert code(make_router(crash)({"raw_request": "x: y"})) == "EXTRACTION_FAILED"


def test_un_number_outside_the_hazmat_field_is_not_lost():
    text = REQUEST.replace("hazmat_un_number: UN3480", "").replace(
        "cargo: batteries", "cargo: batteries UN 3480")
    out = router({"raw_request": text})
    assert out["shipment"] is None and code(out) == "HAZMAT_UNRESOLVED"


def test_rejected_text_is_kept_for_the_reviewer():
    assert router({"raw_request": "origin: US"})["raw_request"] == "origin: US"
    assert len(router({"raw_request": "x" * 9000})["raw_request"]) == MAX_REQUEST
    assert code(router({"raw_request": ["not", "text"]})) == "INVALID_REQUEST"


@pytest.mark.parametrize("spelling", [
    "UN3480", "UN 3480", "un-3480", "U.N. 3480", "UN No. 3480", "UN number: 3480", "UN#3480"])
def test_common_un_number_spellings_are_caught(spelling):
    assert un_numbers(f"batteries {spelling} on pallets") == ["UN3480"]


@pytest.mark.parametrize("text", ["run 3480", "UN 34801", "in June 2026", "fun3480"])
def test_other_numbers_are_not_un_numbers(text):
    assert un_numbers(text) == []


@pytest.mark.parametrize("spelling", [
    "UN No3480", "UNNO3480", "UN number3480", "UN\u20133480", "UN Nos. 3480", "UN Nr. 3480",
    "U. N. 3480", "UN (3480)", "UN\u200b3480"])
def test_awkward_un_spellings_are_caught(spelling):
    assert un_numbers(f"batteries {spelling} on pallets") == ["UN3480"]


@pytest.mark.parametrize("text", ["UN 3480, 3090", "UN3480/UN3090", "UN 3480 & 3090",
                                  "UN numbers 3480 and 3090", "UN3480 + 3090", "UN3480; 3090"])
def test_every_listed_un_number_is_caught(text):
    assert un_numbers(text) == ["UN3090", "UN3480"]


@pytest.mark.parametrize("text,found", [
    ("UN3480, 1200 kg", ["UN3480"]),
    ("UN1263, 2000 litres", ["UN1263"]),
    ("UN1263, 500 L and 2000 gallons", ["UN1263"]),
    ("UN3480 and 1500 lbs of cells", ["UN3480"]),
    ("UN3480, 2500 USD surcharge", ["UN3480"]),
    ("UN numbers 3480, 3090", ["UN3090", "UN3480"]),
    ("UN3480, UN1200 kg", ["UN1200", "UN3480"]),
    ("the UN number is 1263", ["UN1263"]),
    ("UN3480,1263,3090", ["UN1263", "UN3090", "UN3480"]),
    ("UN/ID No. 3480", ["UN3480"]),
    ("UN number(s) 3480", ["UN3480"]),
    ("UN ID 3480", ["UN3480"]),
    ("12 drums of UN3480s", ["UN3480"]),
    ("UN3480 plus 3090", ["UN3090", "UN3480"]),
    ("UN3480 (lithium ion), 3090 (lithium metal)", ["UN3090", "UN3480"]),
    ("UN3480(PI965), 3090", ["UN3090", "UN3480"]),
    ("UN3480 (and 3090)", ["UN3090", "UN3480"]),
    ("UN3480 and/or 3090", ["UN3090", "UN3480"]),
    ("UN3480, also 3090", ["UN3090", "UN3480"]),
    ("UN3480, plus also 3090", ["UN3090", "UN3480"]),
    ("UN or ID No. 3480", ["UN3480"]),
    ("UN identification number 3480", ["UN3480"]),
    ("United Nations number 3480", ["UN3480"]),
    ("4xUN3480", ["UN3480"]),
    ("UN3480PI965", ["UN3480"]),
    ("UN3480 as well as 3090", ["UN3090", "UN3480"]),
    ("UN3480,1263,500 kg", ["UN1263", "UN3480"]),
    ("UN 3480, and 1263", ["UN1263", "UN3480"]),
    ("UN numbers 3480, 1263, and 3090", ["UN1263", "UN3090", "UN3480"]),
    ("UN code = 1263", ["UN1263"]),
    ("UN numbers are 3480 and 1263", ["UN1263", "UN3480"])])
def test_figures_after_a_un_number_are_not_un_numbers(text, found):
    assert un_numbers(text) == found


@pytest.mark.parametrize("text", [
    "UN3480," + " " * 100_000 + "x", "UN3480" + " " * 100_000 + "x",
    "UN" + " " * 100_000 + "x", "UN3480" + " and" * 25_000 + " x"])
def test_hostile_input_is_read_quickly(text):
    began = time.perf_counter()
    un_numbers(text)
    assert time.perf_counter() - began < 1
