import pytest

from freight import mcp_server
from freight.nodes import sanctions_agent


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    mcp_server.FAULTS.clear()
    yield
    mcp_server.FAULTS.clear()


def screen(consignee="Rhine Coatings"):
    return sanctions_agent({"shipment": {"shipper": "Northwind", "consignee": consignee}})


@pytest.mark.parametrize("name,status", [("Rhine Coatings", "CLEAR"),
                                         ("Orion Global Holdings", "REVIEW"),
                                         ("Volkov Arms Trading", "DENIED")])
def test_verdicts(name, status):
    assert screen(name)["screening"]["status"] == status


def test_denied_party_is_blocked():
    assert screen("Volkov Arms Trading")["status"] == "BLOCKED_SANCTIONS"


def test_transient_fault_is_retried():
    mcp_server.FAULTS["screen_entities"] = 2
    out = screen()
    assert out["screening"]["status"] == "CLEAR" and len(out["errors"]) == 2


def test_outage_fails_closed():
    mcp_server.FAULTS["screen_entities"] = 99
    out = screen()
    assert out["screening"]["status"] == "UNKNOWN" and len(out["errors"]) == 3
    assert out["violations"][0]["code"] == "SCREENING_UNAVAILABLE"
