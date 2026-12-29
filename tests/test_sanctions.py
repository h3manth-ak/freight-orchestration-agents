import pytest

from freight import mcp_server
from freight.nodes import sanctions_agent


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    mcp_server.FAULTS.clear()
    yield
    mcp_server.FAULTS.clear()


def screen(consignee="Rhine Coatings", **parties):
    return sanctions_agent({"shipment": {
        "customer_id": "ACME", "shipper": "Northwind", "consignee": consignee, **parties}})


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


@pytest.mark.parametrize("party", [
    {"shipper": "Volkov Arms Trading"}, {"customer_id": "Volkov Arms Trading"},
    {"other_parties": ["Volkov Arms Trading"]}])
def test_every_party_is_screened(party):
    assert screen(**party)["screening"]["status"] == "DENIED"


def test_clear_result_replaces_earlier_findings():
    assert screen()["violations"] == []


def test_denied_outranks_a_possible_match():
    out = screen("Volkov Arms Trading", shipper="Orion Global Holdings")
    assert out["screening"]["status"] == "DENIED" and out["status"] == "BLOCKED_SANCTIONS"
    assert len(out["screening"]["hits"]) == 2 and out["screening"]["ref"]


def test_possible_match_cannot_be_waived():
    violation = screen("Orion Global Holdings")["violations"][0]
    assert violation["code"] == "SANCTIONS_REVIEW" and violation["waivable"] is False


def test_outage_cannot_be_waived():
    mcp_server.FAULTS["screen_entities"] = 99
    assert screen()["violations"][0]["waivable"] is False
