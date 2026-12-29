import pytest

from freight import mcp_server, nodes
from freight.mcp_client import Customs
from freight.nodes import compliance_agent

SHIPMENT = {"origin": "US", "destination": "DE", "weight_kg": 10, "deadline_days": 30,
            "hazmat_un_number": None, "cargo_value_usd": 100_000}


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    mcp_server.FAULTS.clear()
    yield
    mcp_server.FAULTS.clear()


def assess(shipment=(), **state):
    return compliance_agent({"shipment": {**SHIPMENT, **dict(shipment)}, **state})


def test_duties_without_hazmat():
    customs = assess()["compliance"]
    assert customs["duty_usd"] == 5200 and customs["hazmat_surcharge_usd"] == 0
    assert customs["ref"] and "tariff_schedule" not in customs


def test_dangerous_goods_protocol():
    customs = assess({"hazmat_un_number": "UN3480"})["compliance"]
    assert customs["hazmat_surcharge_usd"] == 3500
    assert "dangerous_goods_declaration" in customs["documents"]


def test_failure_is_counted():
    mcp_server.FAULTS["assess_customs"] = 1
    out = assess()
    assert out["retry_counts"] == {"compliance": 1} and "compliance" not in out


def test_completed_branch_is_not_repeated():
    mcp_server.FAULTS["assess_customs"] = 1
    assert assess(compliance={"duty_usd": 1}) == {}
    assert mcp_server.FAULTS["assess_customs"] == 1


def test_hazmat_reply_without_a_declaration_is_refused(monkeypatch):
    reply = Customs(duty_usd=1, hazmat_surcharge_usd=0, documents=[])
    monkeypatch.setattr(nodes, "call_tool", lambda *args: (reply, "sha256:x"))
    out = assess({"hazmat_un_number": "UN3480"})
    assert "compliance" not in out and out["errors"][0]["code"] == "MCP_SCHEMA_MISMATCH"
