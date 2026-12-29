from freight.nodes import financial_auditor

SHIPMENT = {"customer_id": "ACME", "budget_usd": 47_200, "deadline_days": 19}
LANE = {"lane_id": "SEA-7", "cost_usd": 38_500, "transit_days": 19}
CUSTOMS = {"duty_usd": 5200, "hazmat_surcharge_usd": 3500}


def audit(shipment=(), lane=LANE, customs=CUSTOMS, **state):
    return financial_auditor({"shipment": {**SHIPMENT, **dict(shipment)},
                              "logistics": {"lane": lane}, "compliance": customs, **state})


def codes(out):
    return {v["code"]: v["waivable"] for v in out["violations"]}


def test_exactly_on_budget_and_deadline_is_approved():
    out = audit()
    assert out["route"] == "dispatch_approved" and out["total_cost_usd"] == 47_200


def test_budget_and_deadline_breaches_are_waivable():
    out = audit({"budget_usd": 45_000, "deadline_days": 18})
    assert codes(out) == {"BUDGET_BREACHED": True, "DEADLINE_MISSED": True}
    assert out["route"] == "interrupt_for_human_override"


def test_credit_breach_is_not_waivable():
    assert codes(audit({"customer_id": "SMALLCO"}))["CREDIT_EXCEEDED"] is False
    assert codes(audit({"customer_id": "NOBODY"}))["CREDIT_EXCEEDED"] is False


def test_no_lane_is_a_violation_not_a_success():
    out = audit(lane=None)
    assert codes(out) == {"NO_VALID_LANE": False} and out["total_cost_usd"] is None


def test_quote_hash_follows_the_figures():
    changed = audit(customs={**CUSTOMS, "duty_usd": 5201})
    assert audit()["quote_hash"] == audit()["quote_hash"] != changed["quote_hash"]


def test_missing_branch_is_retried_then_escalated():
    for count, route in ((2, "trigger_mcp_schema_retry"), (3, "interrupt_for_human_override")):
        out = audit(customs=None, retry_counts={"compliance": count})
        assert out["route"] == route
    assert codes(out) == {"MCP_RETRIES_EXHAUSTED": False}


def test_an_earlier_quote_does_not_survive_a_failed_audit():
    for count in (1, 3):
        out = audit(customs=None, retry_counts={"compliance": count},
                    total_cost_usd=1, quote_hash="old")
        assert out["total_cost_usd"] is None and out["quote_hash"] is None


def test_credit_limit_boundary():
    rich = {"budget_usd": 200_000}
    at_limit = {**CUSTOMS, "duty_usd": 100_000 - 38_500 - 3500}
    assert audit(rich, customs=at_limit)["route"] == "dispatch_approved"
    over = {**at_limit, "duty_usd": at_limit["duty_usd"] + 1}
    assert codes(audit(rich, customs=over)) == {"CREDIT_EXCEEDED": False}


def test_quote_hash_covers_more_than_the_total():
    base = audit()["quote_hash"]
    assert audit(lane={**LANE, "lane_id": "OTHER"})["quote_hash"] != base
    assert audit({"consignee": "Someone"})["quote_hash"] != base
    swapped = {"duty_usd": 5201, "hazmat_surcharge_usd": 3499}
    assert audit(customs=swapped)["quote_hash"] != base
