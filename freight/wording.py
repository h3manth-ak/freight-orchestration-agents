"""Plain-English text for the two front ends. Display only: nothing here decides anything."""

HEADLINES = {
    "BUDGET_BREACHED": "This shipment costs more than the budget",
    "DEADLINE_MISSED": "No suitable lane arrives before the deadline",
    "CREDIT_EXCEEDED": "The account does not have enough credit",
    "NO_VALID_LANE": "No transit lane fits this shipment",
    "MCP_RETRIES_EXHAUSTED": "A service kept failing, so there is no complete quote",
    "SANCTIONS_REVIEW": "A named party may be on a sanctions list",
    "SCREENING_UNAVAILABLE": "Sanctions screening is unavailable, so nothing can proceed",
    "INVALID_REQUEST": "The request could not be read",
    "INCOMPLETE_REQUEST": "The request is missing some details",
    "HAZMAT_UNRESOLVED": "The dangerous goods are not fully identified",
    "EXTRACTION_FAILED": "The request could not be read automatically",
    "MULTIPLE_SHIPMENTS": "The request describes more than one shipment",
}
ACTIONS = {
    "approve_override": "Approve anyway",
    "reroute": "Change terms and re-quote",
    "terminate": "Cancel order",
    "retry_extraction": "Try reading it again",
    "clear_match": "Not the same party: continue",
}
# what each choice really does, so a model does not have to guess
EFFECTS = {
    "approve_override": "book at the quoted total despite the problem",
    "reroute": "change the budget, deadline or transport modes, then screen and quote again",
    "terminate": "cancel the order; nothing is booked",
    "retry_extraction": "have the request read again",
    "clear_match": "record that the flagged party is a different one, with a reason",
}
FIELDS = {
    "customer_id": "account name", "shipper": "shipper", "consignee": "consignee",
    "origin": "origin country", "destination": "destination country (different from the origin)", "cargo": "cargo",
    "weight_kg": "weight", "cargo_value_usd": "cargo value (USD)",
    "budget_usd": "budget (USD)", "deadline_days": "deadline (days)",
    "hazmat_un_number": "UN number",
}
SERVICES = {"sanctions": "sanctions screening", "logistics": "routing", "compliance": "customs"}
COMPLETE = "Complete the details"   # reroute, when nothing could be parsed


def action_label(action: str, parsed: bool) -> str:
    return COMPLETE if action == "reroute" and not parsed else ACTIONS.get(action, action)


def explain(violation: dict) -> str:
    code, detail = violation["code"], violation["detail"]
    if code == "INCOMPLETE_REQUEST" and detail.startswith("missing/invalid: "):
        names = detail.removeprefix("missing/invalid: ").split(", ")
        detail = "please give the " + ", ".join(FIELDS.get(n, n) for n in names)
    elif code == "MCP_RETRIES_EXHAUSTED":
        detail = ", ".join(SERVICES.get(n, n) for n in detail.split(", "))
    return f"{HEADLINES.get(code, code)}: {detail}."


def trouble(error: dict) -> str:
    """One entry of the pause's `recent_errors`."""
    if error["node"] == "human":
        return f"Your last decision was not accepted: {error['detail']}"
    service = SERVICES.get(error["node"], error["node"])
    return f"The {service} service failed ({error['code']}): {error['detail']}"


def recovered(values: dict) -> list[str]:
    """Services that failed for this request and then answered."""
    done = {"logistics": bool(values.get("logistics")),
            "compliance": bool(values.get("compliance")),
            "sanctions": (values.get("screening") or {}).get("status") not in (None, "UNKNOWN")}
    failed = {e["node"] for e in values.get("errors") or []
              if e.get("request_id") == values.get("request_id") and done.get(e["node"])}
    return [f"The {SERVICES[n]} service failed at first, then answered on a retry."
            for n in SERVICES if n in failed]


def money(amount: int) -> str:
    return f"${amount:,}"


def documents(names: list[str]) -> str:
    return ", ".join(n.replace("_", " ") for n in names)


def journey(quote: dict) -> str:
    return (f"Lane {quote['lane']}: {quote['transit_days']} days in transit, "
            f"deadline {quote['deadline_days']} days")


def quote_text(quote: dict) -> list[str]:
    over = quote["over_budget_usd"]
    head = f"Total {money(quote['total_usd'])} against a budget of {money(quote['budget_usd'])}"
    lines = [head + (f" (over by {money(over)})" if over else "")]
    lines += [f"  {line['item']:<18}{money(line['usd']):>9}" for line in quote["lines"]]
    lines += [journey(quote), f"Documents: {documents(quote['documents'])}"]
    if quote.get("lane_reason"):
        lines.append(f"Logistics agent: {quote['lane_reason']}")
    return lines
