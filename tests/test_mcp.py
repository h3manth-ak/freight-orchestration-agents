import sys

import pytest
from mcp import StdioServerParameters
from pydantic import ValidationError

from freight import artifacts, mcp_client, mcp_server
from freight.mcp_client import (Customs, Routes, ScreenResult, ToolFailure,
                                call_tool, screen_parties)

ROUTE_ARGS = {"origin": "US", "destination": "DE", "weight_kg": 10, "hazmat": False}
CUSTOMS_ARGS = {"origin": "US", "destination": "DE", "cargo_value_usd": 100_000,
                "hazmat_un_number": "UN3480"}


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    mcp_server.FAULTS.clear()
    yield
    mcp_server.FAULTS.clear()


def test_screening_verdicts():
    result, _ = call_tool("screen_entities", {
        "names": ["Acme", "Volkov Arms Trading", "Orion Global Holdings"]}, ScreenResult)
    assert [h.verdict for h in result.results] == ["CLEAR", "DENIED", "REVIEW"]


def test_projection_drops_bulk_data_but_the_artifact_keeps_it():
    routes, ref = call_tool("find_routes", ROUTE_ARGS, Routes)
    assert "telemetry" not in routes.model_dump_json()
    assert artifacts.get(ref)["lanes"][0]["telemetry"]


def test_hazmat_adds_surcharge_and_documents():
    customs, _ = call_tool("assess_customs", CUSTOMS_ARGS, Customs)
    assert customs.hazmat_surcharge_usd == 3500
    assert "dangerous_goods_declaration" in customs.documents


def test_schema_drift_is_reported_with_the_field():
    mcp_server.FAULTS["find_routes"] = 1
    with pytest.raises(ToolFailure) as caught:
        call_tool("find_routes", ROUTE_ARGS, Routes)
    assert caught.value.code == "MCP_SCHEMA_MISMATCH" and "lanes" in caught.value.detail


def test_unknown_country_is_a_tool_error():
    with pytest.raises(ToolFailure) as caught:
        call_tool("find_routes", {**ROUTE_ARGS, "origin": "ZZ"}, Routes)
    assert caught.value.code == "MCP_TOOL_ERROR" and "ZZ" in caught.value.detail


def test_partial_screening_reply_is_refused(monkeypatch):
    def partial(tool, args, schema):
        return ScreenResult(results=[{"name": "Acme", "verdict": "CLEAR"}]), "sha256:x"

    monkeypatch.setattr(mcp_client, "call_tool", partial)
    with pytest.raises(ToolFailure):
        screen_parties(["Acme", "Volkov Arms Trading"])


def test_store_failure_is_typed(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "file"))
    with pytest.raises(ToolFailure) as caught:
        call_tool("find_routes", ROUTE_ARGS, Routes)
    assert caught.value.code == "ARTIFACT_STORE"


@pytest.mark.parametrize("bad", [False, "61000"])
def test_amounts_are_not_coerced(bad):
    with pytest.raises(ValidationError):
        Customs.model_validate({"duty_usd": bad, "hazmat_surcharge_usd": 0, "documents": []})


@pytest.mark.parametrize("tool,schema,args", [
    ("screen_entities", ScreenResult, {"names": ["Acme"]}),
    ("assess_customs", Customs, CUSTOMS_ARGS),
    ("find_routes", Routes, ROUTE_ARGS)])
def test_mismatch_detail_keeps_a_usable_ref(tool, schema, args):
    mcp_server.FAULTS[tool] = 1
    with pytest.raises(ToolFailure) as caught:
        call_tool(tool, args, schema)
    assert artifacts.get(caught.value.detail.split()[0])


def test_unreachable_server_is_a_transport_failure(monkeypatch):
    monkeypatch.setattr(mcp_client, "TARGET", "http://127.0.0.1:1/mcp")
    with pytest.raises(ToolFailure) as caught:
        call_tool("find_routes", ROUTE_ARGS, Routes)
    assert caught.value.code == "MCP_TRANSPORT"


def test_works_over_stdio(monkeypatch):
    monkeypatch.setattr(mcp_client, "TARGET", StdioServerParameters(
        command=sys.executable, args=["-m", "freight.mcp_server"]))
    routes, _ = call_tool("find_routes", ROUTE_ARGS, Routes)
    assert routes.lanes


def test_a_reply_without_structured_content_is_retryable(monkeypatch):
    class TextOnly:
        is_error, structured_content, content = False, None, []

    async def reply(tool, args):
        return TextOnly()

    monkeypatch.setattr(mcp_client, "_call", reply)
    with pytest.raises(ToolFailure) as caught:
        call_tool("find_routes", ROUTE_ARGS, Routes)
    assert caught.value.code == "MCP_SCHEMA_MISMATCH"
