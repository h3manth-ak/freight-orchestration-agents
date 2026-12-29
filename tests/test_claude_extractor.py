"""The real SDK against a fake HTTP transport: no network and no key."""
import json

import anthropic
import httpx2
import pytest

from freight.nodes import make_router
from freight.parser import claude_extractor

REPLY = dict(intent="freight_request", customer_id="ACME", shipper="Northwind", consignee="Rhine", other_parties=[],
             origin="US", destination="DE", cargo="batteries", weight_kg=12000,
             cargo_value_usd=100000, budget_usd=45000, deadline_days=30,
             hazmat_un_number="UN3480", dangerous_goods=True,
             unidentified_hazard=False, multiple_shipments=False)


def extractor(reply=REPLY, stop_reason="end_turn", seen=None, body=None):
    def handler(request):
        if seen is not None:
            seen.update(body=json.loads(request.content), headers=request.headers)
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": body or json.dumps(reply)}],
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    client = anthropic.Anthropic(api_key="test", max_retries=0, http_client=anthropic.
                                 DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    return claude_extractor(client)


def test_request_uses_structured_output_and_fallbacks():
    seen = {}
    assert extractor(seen=seen)("ship it")["budget_usd"] == 45000
    body = seen["body"]
    assert body["model"] == "claude-opus-5-6" and body["fallbacks"] == "default"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "tool_choice" not in body
    assert "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert body["messages"][0]["content"] == "<request>\nship it\n</request>"


def route(text="batteries UN3480", **kwargs):
    return make_router(extractor(**kwargs))({"raw_request": text})


def test_a_complete_reply_becomes_a_shipment():
    assert route()["shipment"]["hazmat_un_number"] == "UN3480"


def test_a_missing_value_is_reported_not_invented():
    out = route(reply={**REPLY, "budget_usd": None})
    assert out["violations"][0]["code"] == "INCOMPLETE_REQUEST"
    assert "budget_usd" in out["violations"][0]["detail"]


def test_dangerous_goods_without_a_number_go_to_a_human():
    out = route("some flammable paint", reply={**REPLY, "hazmat_un_number": None})
    assert out["violations"][0]["code"] == "HAZMAT_UNRESOLVED" and out["hazmat_required"]


def test_an_invented_un_number_is_not_trusted():
    out = route("some flammable paint", reply={**REPLY, "hazmat_un_number": "UN1263"})
    assert out["shipment"] is None and out["hazmat_required"]
    assert out["violations"][0]["code"] == "HAZMAT_UNRESOLVED"


def test_model_dropping_a_written_un_number_is_caught():
    reply = {**REPLY, "hazmat_un_number": None, "dangerous_goods": False}
    assert route(reply=reply)["violations"][0]["code"] == "HAZMAT_UNRESOLVED"


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_unfinished_replies_go_to_a_human(stop_reason):
    out = route(stop_reason=stop_reason)
    assert out["violations"][0]["code"] == "EXTRACTION_FAILED" and out["shipment"] is None


@pytest.mark.parametrize("body", ['{"customer_id": "AC', "I can't help with that."])
def test_cut_off_or_prose_replies_are_extraction_failures(body):
    out = route(body=body, stop_reason="max_tokens")
    assert out["violations"][0]["code"] == "EXTRACTION_FAILED"
