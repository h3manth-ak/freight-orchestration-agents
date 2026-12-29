import pytest

from freight import nodes

SHIPMENT = dict(customer_id="ACME", shipper="S", consignee="R", origin="US",
                destination="DE", cargo="x", weight_kg=1, cargo_value_usd=1,
                budget_usd=1, deadline_days=1, hazmat_un_number="UN3480")
WAIVABLE = {"code": "BUDGET_BREACHED", "detail": "", "waivable": True}
HARD = {"code": "CREDIT_EXCEEDED", "detail": "", "waivable": False}


def decide(monkeypatch, decision, **state):
    monkeypatch.setattr(nodes, "interrupt", lambda payload: decision)
    return nodes.human_override({"shipment": SHIPMENT, "violations": [WAIVABLE],
                                 "quote_hash": "q1", "request_id": "r", **state})


def refusal(out):
    assert out["human_decision"] is None
    return out["errors"][0]["code"]


def test_approval_needs_only_waivable_violations():
    assert "approve_override" in nodes.allowed_actions({"violations": [WAIVABLE]})
    for violations in ([HARD], [WAIVABLE, HARD], []):
        assert "approve_override" not in nodes.allowed_actions({"violations": violations})


def test_approval_is_bound_to_the_quote(monkeypatch):
    approve = {"action": "approve_override", "reviewer": "a", "quote_hash": "q1"}
    assert decide(monkeypatch, approve)["human_decision"] == approve
    assert refusal(decide(monkeypatch, {**approve, "quote_hash": "old"})) == "STALE_APPROVAL"


@pytest.mark.parametrize("decision", [
    None, "approve", {}, {"action": "terminate"}, {"action": "terminate", "reviewer": " "},
    {"action": "launch", "reviewer": "a"}])
def test_bad_decisions_are_refused(monkeypatch, decision):
    assert refusal(decide(monkeypatch, decision)) == "INVALID_DECISION"


def reroute(monkeypatch, updates, **state):
    return decide(monkeypatch, {"action": "reroute", "reviewer": "a", "updates": updates},
                  **state)


def test_reroute_discards_the_old_plan(monkeypatch):
    out = reroute(monkeypatch, {"budget_usd": 9}, logistics={"lane": 1},
                  retry_counts={"logistics": 3})
    assert out["shipment"]["budget_usd"] == 9 and out["request_id"] == "r"
    assert out["logistics"] is out["compliance"] is out["quote_hash"] is None
    assert "__reset__" in out["retry_counts"] and out["reroute_count"] == 1


@pytest.mark.parametrize("updates", [
    {"consignee": "Else"}, {"other_parties": []}, {"hazmat_un_number": None},
    {"cargo": "toys"}, {"customer_id": "X"}])
def test_reroute_cannot_change_parties_or_cargo(monkeypatch, updates):
    assert refusal(reroute(monkeypatch, updates)) == "PROTECTED_FIELD"


def test_completing_a_request_cannot_drop_its_hazmat_number(monkeypatch):
    fields = {**SHIPMENT, "hazmat_un_number": None}
    out = reroute(monkeypatch, fields, shipment=None, declared_un=["UN3480"])
    assert refusal(out) == "HAZMAT_UNRESOLVED"


def test_reroutes_are_capped():
    assert "reroute" not in nodes.allowed_actions({"reroute_count": 2})


def test_mode_restriction_is_kept_until_lifted(monkeypatch):
    base = {"action": "reroute", "reviewer": "a"}
    kept = decide(monkeypatch, base, allowed_modes=["rail"])
    assert kept["allowed_modes"] == ["rail"]
    lifted = decide(monkeypatch, {**base, "allowed_modes": []}, allowed_modes=["rail"])
    assert lifted["allowed_modes"] == []


@pytest.mark.parametrize("modes", [["Sea"], ["truck"], "sea"])
def test_unknown_modes_do_not_use_up_a_reroute(monkeypatch, modes):
    out = decide(monkeypatch, {"action": "reroute", "reviewer": "a", "allowed_modes": modes})
    assert refusal(out) == "INVALID_UPDATES"


def test_only_bounded_decision_fields_are_stored(monkeypatch):
    out = decide(monkeypatch, {"action": "terminate", "reviewer": "a" * 900, "junk": "x" * 900})
    assert set(out["human_decision"]) == {"action", "reviewer"}
    assert len(out["human_decision"]["reviewer"]) == 200


def test_unidentified_hazard_cannot_be_completed_as_ordinary_cargo(monkeypatch):
    fields = {**SHIPMENT, "hazmat_un_number": None}
    out = reroute(monkeypatch, fields, shipment=None, hazmat_required=True)
    assert refusal(out) == "HAZMAT_UNRESOLVED"


REVIEW = dict(violations=[{"code": "SANCTIONS_REVIEW", "detail": "", "waivable": False}],
              screening={"status": "REVIEW", "hits": ["Orion"], "ref": "sha256:s"})
CLEARING = {"action": "clear_match", "reviewer": "a", "reason": "different company",
            "clear_token": None}


def clearing(request_id="r"):
    token = nodes.clear_token({**REVIEW, "request_id": request_id})
    return {**CLEARING, "clear_token": token}


def test_a_clearance_from_another_request_is_refused(monkeypatch):
    assert refusal(decide(monkeypatch, clearing("earlier"), **REVIEW)) == "STALE_APPROVAL"


def test_a_possible_match_can_be_cleared_with_a_reason(monkeypatch):
    out = decide(monkeypatch, clearing(), **REVIEW)
    assert out["cleared_parties"] == ["Orion"]
    assert out["decisions"][-1]["reason"] == "different company"


@pytest.mark.parametrize("change,code", [({"reason": " "}, "INVALID_DECISION"),
                                         ({"clear_token": "old"}, "STALE_APPROVAL")])
def test_clearing_needs_a_reason_and_the_current_result(monkeypatch, change, code):
    assert refusal(decide(monkeypatch, {**clearing(), **change}, **REVIEW)) == code


def test_the_record_keeps_what_a_reroute_changed(monkeypatch):
    out = reroute(monkeypatch, {"budget_usd": 9})
    assert out["decisions"][-1]["changes"] == {"budget_usd": [1, 9]}


def test_the_pause_lists_only_what_is_still_wrong():
    errors = [{"node": n, "code": "c", "detail": "d", "attempt": 1, "request_id": "r"}
              for n in ("logistics", "compliance", "sanctions")]
    state = {"request_id": "r", "errors": errors, "logistics": {"lane": None},
             "screening": {"status": "CLEAR"},
             "retry_counts": {"logistics": 1, "compliance": 1}}
    assert [e["node"] for e in nodes.recent_errors(state)] == ["compliance"]
    # after a reroute the counters are reset, so the old plan's errors drop out
    assert nodes.recent_errors({**state, "logistics": None, "retry_counts": {}}) == []
