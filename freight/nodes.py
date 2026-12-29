"""Graph nodes. Money and compliance decisions are plain code, never LLM output."""
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from . import artifacts, wording
from .agents import LaneAdvisor, Synthesizer
from .mcp_client import (Customs, Routes, ToolFailure, call_tool, check_contract,
                         screen_parties)
from .parser import Extractor, MultipleShipments, NotARequest, UnidentifiedHazard
from .state import (MAX_EXTRACTION_RETRIES, MAX_OUTAGE_RETRIES, MAX_REROUTES,
                    MAX_RETRIES, RESET, AgentState, Shipment, visible)

MAX_REQUEST = 4000   # characters; longer input is refused before any model sees it
# UN3480, U.N. 3480, UN/ID No. 3480, "UN number(s) 3480", UN3480s, "3480 plus 3090"
_SEP = r"[\s#:=().\[\]\-\u2010-\u2015\u2212]*"
# a listed number is not a UN number if it is plainly a weight, a price or a duration
_FIGURE = (r"(?!\.[0-9])(?!\s*(?:kg|kgs|kilos?|kilograms?|t|tonnes?|tons?|lbs?|pounds?|usd|"
           r"eur|dollars?|euros?|days?|weeks?|litres?|liters?|ltrs?|l|ml|gallons?|gal|m3|m\u00b3|"
           r"cbm|cubic|metric|mt|grams?|g)\b)")
_WORDS = (r"(?:(?:numbers?|num|nos?|nr|code|identification|id|is|are|s|or(?=\s+ID\b))"
          rf"(?![a-z]){_SEP})*")
# also the plural "3480s" and a packing instruction run on, "3480PI965"
_ONE = r"[0-9]{4}(?:(?=PI[0-9])|(?:['\u2019]?s)?(?![0-9a-z]))"
_NOTE = r"(?:\s*\([^()\n]{0,40}\))?"   # "3480 (lithium ion), 3090"
_AND = r"(?:and\s*/\s*or|and|or|also|plus|as\s+well\s+as)\b"
# every repeat needs a visible character, so a long run of spaces cannot backtrack
_JOIN = rf"(?:[,;/&+(](?:\s*(?:{_AND}|&))*|{_AND}(?:\s*{_AND})*)"
UN_NUMBER = re.compile(
    r"(?:(?:\b|(?<=[0-9]x))U\.?\s*N\.?|\bUnited\s+Nations\b)"   # "4xUN3480" too
    rf"(?:\s*/\s*(?:ID|NA)\b)?{_SEP}{_WORDS}"
    rf"({_ONE}(?:{_NOTE}\s*{_JOIN}\s*(?:UN\s*{_ONE}|{_ONE}{_FIGURE}))*)", re.IGNORECASE)


# A `key: value` request that names a hazard, even under a mistyped key or in text
# the offline reader then rejects
HAZARD_KEY = re.compile(r"(?:hazmat|hazard|dangerous)[a-z_ ]*:", re.IGNORECASE)


# Fixed text: the model only says which kind of message it was, never what to reply.
REPLIES = {
    "about_assistant": (
        "I handle cross-border freight requests. I screen every named party, find a lane, "
        "work out duties and dangerous-goods documents, check credit and budget, and pause "
        "for a person when something needs approval. Tell me your account name, who is "
        "sending what to whom, the two countries, weight, cargo value, budget in US "
        "dollars, deadline in days and any UN number."),
    "off_topic": (
        "I can only help with freight requests, so I can't answer that. Ask what I can do, "
        "or describe a shipment."),
}


# money or weight in a "question" means it may be a request the model mislabelled
FIGURES = re.compile(r"\$\s*[0-9]|[0-9]\s*(?:kg|kilos?|tonnes?|tons?|lbs?|usd|dollars?)\b",
                     re.IGNORECASE)


# Mock corporate credit ledger: customer -> available credit (USD).
CREDIT = {"ACME": 100_000, "SMALLCO": 20_000}


# What a reviewer may change on a shipment that has already been parsed.
REVISABLE = {"budget_usd", "deadline_days"}
MODES = ("air", "sea", "rail")


def fresh_request() -> dict:
    """Nothing derived from an earlier request on this thread may carry over."""
    return {
        "request_id": uuid.uuid4().hex,
        "screening": None, "logistics": None, "compliance": None,
        "total_cost_usd": None, "quote_hash": None, "route": None, "briefing": None,
        "status": None, "dispatch_id": None,
        "human_decision": None, "refusal": None, "decisions": [],
        "allowed_modes": [], "cleared_parties": [], "hazmat_required": False,
        "reroute_count": 0, "outage_retries": 0, "extraction_retries": 0,
        "retry_counts": {RESET: 1},
    }


def ledger() -> Path:
    path = artifacts.root() / "dispatch"
    path.mkdir(exist_ok=True)
    return path


def available_credit(customer_id: str) -> int:
    """Limit minus what is already booked. Unknown customer: no credit."""
    booked = 0
    for path in ledger().glob("*.json"):
        record = json.loads(path.read_text())
        if record["shipment"].get("customer_id") == customer_id:
            booked += record["total_usd"]
    return CREDIT.get(customer_id, 0) - booked


@contextmanager
def booking_lock():
    """One booking at a time, across processes; released even if the process dies."""
    database = sqlite3.connect(artifacts.root() / "booking.lock", timeout=30,
                               isolation_level=None)
    try:
        database.execute("BEGIN IMMEDIATE")
        yield
    finally:
        database.close()


def un_numbers(text: str) -> list[str]:
    # full-width characters and invisible ones must not hide a number
    return sorted({"UN" + digits for found in UN_NUMBER.findall(visible(text))
                   for digits in re.findall(r"[0-9]{4}", found)})


def say(text: str) -> list:
    return [AIMessage(content=text)]


def violation(code: str, detail: str, waivable: bool = False) -> dict:
    return {"code": code, "detail": detail[:200], "waivable": waivable}


# asking again cannot change these answers
PERMANENT = {"MCP_TOOL_ERROR", "MCP_CONTRACT_CHANGED"}


def drifted(errors: list, node: str) -> bool:
    """Has this node had a malformed reply? Then look at the schema before retrying."""
    return any(e["node"] == node and e["code"] == "MCP_SCHEMA_MISMATCH" for e in errors)


def this_request(state: AgentState) -> list:
    return [e for e in state.get("errors") or []
            if e.get("request_id") == state.get("request_id")]


def failure(node: str, exc: ToolFailure, state: AgentState) -> dict:
    attempt = state.get("retry_counts", {}).get(node, 0) + 1
    # the tool rejected the input itself: asking again cannot help
    spent = MAX_RETRIES - attempt + 1 if exc.code in PERMANENT else 1
    return {"retry_counts": {node: spent},
            "errors": [{"node": node, "code": exc.code, "detail": exc.detail, "attempt": attempt,
                        "request_id": state.get("request_id")}]}


# ---- Node 1 ----------------------------------------------------------------
def make_router(extract: Extractor):
    def reject(code: str, detail: str, text: str, hazardous: bool = False) -> dict:
        if getattr(extract, "deterministic", False):
            hazardous = hazardous or bool(HAZARD_KEY.search(text))
        # nothing was parsed, so keep the (capped) text for the human reviewer
        return {**fresh_request(), "shipment": None, "raw_request": text[:MAX_REQUEST],
                "declared_un": un_numbers(text)[:10],   # from the full text, not the kept part
                "violations": [violation(code, detail)],
                "hazmat_required": hazardous,
                "messages": say(f"Cannot parse request: {detail[:200]}")}

    def read(state: AgentState) -> dict:
        text = state.get("raw_request") or ""
        if not isinstance(text, str):
            return reject("INVALID_REQUEST", "request is not text", "")
        if not text.strip() or len(text) > MAX_REQUEST:
            return reject("INVALID_REQUEST", f"empty or over {MAX_REQUEST} characters", text)
        hazardous = False   # once seen, every rejection below must keep it
        try:
            fields = extract(text)
            hazardous = bool(getattr(fields, "hazardous", False)
                             or fields.get("hazmat_un_number"))
            shipment = Shipment.model_validate(fields)
        except NotARequest as exc:
            if un_numbers(text) or FIGURES.search(text):   # never drop those unseen
                return reject("INCOMPLETE_REQUEST",
                              "reads as a question but names cargo figures", text)
            return {**fresh_request(), "shipment": None, "raw_request": "", "declared_un": [],
                    "violations": [], "status": "ANSWERED",
                    "messages": say(REPLIES[exc.kind])}
        except ValidationError as exc:
            names = ", ".join(".".join(map(str, e["loc"])) or "request" for e in exc.errors())
            return reject("INCOMPLETE_REQUEST", f"missing/invalid: {names}", text, hazardous)
        except MultipleShipments as exc:
            return reject("MULTIPLE_SHIPMENTS", str(exc), text, exc.hazardous)
        except UnidentifiedHazard as exc:
            return reject("HAZMAT_UNRESOLVED", str(exc), text, True)
        except Exception as exc:   # model or parser boundary: fail to a human
            # only a model can succeed on a second try
            code = ("INVALID_REQUEST" if getattr(extract, "deterministic", False)
                    else "EXTRACTION_FAILED")
            return reject(code, f"{type(exc).__name__}: {exc}", text)
        # whoever extracted it, every UN number in the text must be accounted for
        declared = un_numbers(text)
        if set(declared) - {shipment.hazmat_un_number}:
            return reject("HAZMAT_UNRESOLVED", f"UN numbers not captured: {declared}",
                          text, hazardous)
        if shipment.hazmat_un_number and shipment.hazmat_un_number not in declared:
            found = f"{shipment.hazmat_un_number} is not written in the request"
            return reject("HAZMAT_UNRESOLVED", found, text, True)
        return {**fresh_request(), "declared_un": declared,
                "shipment": shipment.model_dump(), "raw_request": "", "violations": [],
                "messages": say(f"Parsed {shipment.origin}->{shipment.destination}")}

    def input_router(state: AgentState) -> dict:
        out = read(state)
        # a retry is the same request: keep its decision history, whatever the result
        if (state.get("human_decision") or {}).get("action") == "retry_extraction":
            out["decisions"] = state.get("decisions") or []
            out["extraction_retries"] = state.get("extraction_retries") or 0
        return out

    return input_router


# ---- Node 2 ----------------------------------------------------------------
def sanctions_agent(state: AgentState) -> dict:
    """Fails closed: no verdict means no logistics computing."""
    s = state["shipment"]
    errors: list = []
    names = [s["customer_id"], s["shipper"], s["consignee"], *s.get("other_parties", [])]
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # this screening's own failures, not an earlier pass's
            if drifted(errors, "sanctions"):
                check_contract("screen_entities", {"names": names})
            result, ref = screen_parties(names)
            break
        except ToolFailure as exc:
            errors.append({"node": "sanctions", "code": exc.code,
                           "detail": exc.detail, "attempt": attempt,
                           "request_id": state.get("request_id")})
            if exc.code == "MCP_CONTRACT_CHANGED":
                break
    if len(errors) == attempt:   # the last attempt failed too
        return {"errors": errors, "screening": {"status": "UNKNOWN"}, "briefing": None,
                "violations": [violation("SCREENING_UNAVAILABLE", "sanctions tool failed")]}

    # a reviewer may have cleared a possible match; a denial can never be cleared
    cleared = state.get("cleared_parties") or []
    open_hits = [h for h in result.results
                 if h.verdict == "DENIED" or h.verdict == "REVIEW" and h.name not in cleared]
    verdicts = {h.verdict for h in open_hits}
    status = "DENIED" if "DENIED" in verdicts else "REVIEW" if "REVIEW" in verdicts else "CLEAR"
    hits = [h.name for h in open_hits]
    update: dict = {"errors": errors, "violations": [],   # replaces any earlier finding
                    "briefing": None,
                    "screening": {"status": status, "hits": hits, "ref": ref},
                    "messages": say(f"Sanctions screening: {status}")}
    if status == "REVIEW":
        update["violations"] = [violation("SANCTIONS_REVIEW", f"possible match: {hits}")]
    if status == "DENIED":
        update["status"] = "BLOCKED_SANCTIONS"
    return update


def fanout(state: AgentState) -> dict:
    """Single entry to 3A/3B, shared by the first pass and every retry."""
    return {}


# ---- Node 3A ---------------------------------------------------------------
def rule_lane(lanes: list, in_time: list):
    """The cheapest lane that meets the deadline; if none does, the fastest."""
    if in_time:
        return min(in_time, key=lambda ln: (ln.cost_usd, ln.transit_days))
    return min(lanes, key=lambda ln: (ln.transit_days, ln.cost_usd), default=None)


def why_not(lane_id: str, lanes: list, in_time: list, budget: int) -> str | None:
    """Why a model's choice cannot be booked, or None if it can."""
    picked = next((ln for ln in lanes if ln.lane_id == lane_id), None)
    if picked is None:
        return f"{lane_id[:40]!r} is not an eligible lane"
    if in_time and picked not in in_time:
        return f"{picked.lane_id} misses the deadline"
    if any(ln.cost_usd <= picked.cost_usd and ln.transit_days <= picked.transit_days
           and (ln.cost_usd, ln.transit_days) != (picked.cost_usd, picked.transit_days)
           for ln in lanes):
        return f"another lane is as cheap and as fast as {picked.lane_id}, or better"
    if picked.cost_usd > budget >= rule_lane(lanes, in_time).cost_usd:
        return f"{picked.lane_id} is over budget and a suitable lane is not"
    return None


def note(node: str, code: str, detail: str, state: AgentState) -> dict:
    return {"node": node, "code": code, "detail": detail[:200], "attempt": 1,
            "request_id": state.get("request_id")}


def make_logistics(advise: LaneAdvisor | None = None):
    def logistics_agent(state: AgentState) -> dict:
        if state.get("logistics"):       # already succeeded: retries do not redo it
            return {}
        s = state["shipment"]
        args = {"origin": s["origin"], "destination": s["destination"],
                "weight_kg": s["weight_kg"], "hazmat": bool(s["hazmat_un_number"])}
        allowed = state.get("allowed_modes") or []
        fetched: list = []

        def fetch():
            if not fetched:
                if drifted(this_request(state), "logistics"):
                    check_contract("find_routes", args)
                fetched.append(call_tool("find_routes", args, Routes))
            return fetched[0]

        def find_routes() -> list:
            return [lane.model_dump() for lane in fetch()[0].lanes]

        choice, problem = None, None
        try:
            if advise:
                # validated fields only: no text written by the customer
                facts = {**args, "budget_usd": s["budget_usd"],
                         "deadline_days": s["deadline_days"],
                         "allowed_modes": allowed or list(MODES)}
                try:
                    choice = advise(facts, find_routes)
                except ToolFailure:
                    raise        # the tool failed, not the model: take the retry path
                except Exception as exc:
                    problem = ("ADVICE_UNAVAILABLE", f"{type(exc).__name__}: {exc}")
            routes, ref = fetch()
        except ToolFailure as exc:
            return failure("logistics", exc, state)

        lanes = [ln for ln in routes.lanes
                 if (not allowed or ln.mode in allowed)
                 and (ln.accepts_dg or not s["hazmat_un_number"])]
        in_time = [ln for ln in lanes if ln.transit_days <= s["deadline_days"]]
        best, reason = rule_lane(lanes, in_time), None
        cheaper = None   # the rule's lane, kept in case the total rules out the model's
        if choice:
            refusal = why_not(choice.lane_id, lanes, in_time, s["budget_usd"])
            if refusal:
                problem = ("ADVICE_REJECTED", refusal)
            else:
                picked = next(ln for ln in lanes if ln.lane_id == choice.lane_id)
                if picked.cost_usd > best.cost_usd:
                    cheaper = best.model_dump()
                best = picked
                reason = choice.reason[:300]
        text = f"Lane: {best.lane_id if best else 'none'}"
        return {"logistics": {"lane": best.model_dump() if best else None,
                              "options": len(lanes), "ref": ref, "rule_lane": cheaper,
                              "chosen_by": "model" if reason is not None else "rule",
                              "reason": reason},
                "errors": [note("lane_advisor", *problem, state)] if problem else [],
                "messages": say(f"{text}, chosen by the model: {reason}" if reason else text)}

    return logistics_agent


logistics_agent = make_logistics()   # no model: the rule alone


# ---- Node 3B ---------------------------------------------------------------
def compliance_agent(state: AgentState) -> dict:
    if state.get("compliance"):
        return {}
    s = state["shipment"]
    args = {"origin": s["origin"], "destination": s["destination"],
            "cargo_value_usd": s["cargo_value_usd"],
            "hazmat_un_number": s["hazmat_un_number"]}
    try:
        if drifted(this_request(state), "compliance"):
            check_contract("assess_customs", args)
        customs, ref = call_tool("assess_customs", args, Customs)
        if s["hazmat_un_number"] and "dangerous_goods_declaration" not in customs.documents:
            raise ToolFailure("MCP_SCHEMA_MISMATCH",
                              f"{ref} no dangerous goods declaration for hazmat cargo")
    except ToolFailure as exc:
        return failure("compliance", exc, state)
    return {"compliance": {**customs.model_dump(), "ref": ref},
            "messages": say(f"Duties ${customs.duty_usd:,}")}


# ---- Node 4 ----------------------------------------------------------------
def audit_line(total: int | None, issues: int) -> str:
    cost = "no total" if total is None else f"total ${total:,}"
    return f"Audit: {cost}, {issues} issue{'' if issues == 1 else 's'}"


def within_means(state: AgentState) -> dict:
    """3A cannot know the duty, so a dearer lane a model chose is checked again here."""
    logistics, customs = state["logistics"], state["compliance"]
    lane, cheaper = logistics["lane"], logistics.get("rule_lane")
    if not cheaper:
        return {}
    s = state["shipment"]
    total = lane["cost_usd"] + customs["duty_usd"] + customs["hazmat_surcharge_usd"]
    if total <= min(s["budget_usd"], available_credit(s["customer_id"])):
        return {}
    detail = f"with duty, {lane['lane_id']} exceeds the budget or credit"
    return {"logistics": {**logistics, "lane": cheaper, "rule_lane": None,
                          "chosen_by": "rule", "reason": None},
            "errors": [note("lane_advisor", "ADVICE_REJECTED", detail, state)]}


def financial_auditor(state: AgentState) -> dict:
    """Fan-in barrier. Decides the route; the edge function only reads it."""
    failed = [n for n in ("logistics", "compliance") if not state.get(n)]
    no_quote = {"total_cost_usd": None, "quote_hash": None}
    if failed:
        counts = state.get("retry_counts", {})
        exhausted = [n for n in failed if counts.get(n, 0) >= MAX_RETRIES]
        if exhausted:
            return {"route": "interrupt_for_human_override", **no_quote,
                    "violations": [violation("MCP_RETRIES_EXHAUSTED", ", ".join(exhausted))]}
        return {"route": "trigger_mcp_schema_retry", "violations": [], **no_quote}

    revised = within_means(state)
    logistics = revised.get("logistics", state["logistics"])
    s, lane, customs = state["shipment"], logistics["lane"], state["compliance"]
    violations, total = [], None
    if lane is None:
        violations.append(violation("NO_VALID_LANE", "no lane matches the constraints"))
    else:
        total = lane["cost_usd"] + customs["duty_usd"] + customs["hazmat_surcharge_usd"]
        credit = available_credit(s["customer_id"])
        if total > credit:
            violations.append(violation("CREDIT_EXCEEDED", f"${total:,} > credit ${credit:,}"))
        if total > s["budget_usd"]:
            violations.append(violation(
                "BUDGET_BREACHED", f"over budget by ${total - s['budget_usd']:,}", True))
        if lane["transit_days"] > s["deadline_days"]:
            violations.append(violation(
                "DEADLINE_MISSED", f"{lane['transit_days']}d > {s['deadline_days']}d", True))
    quote = json.dumps([state.get("request_id"), s, lane, customs, total], sort_keys=True)
    return {**revised, "violations": violations, "total_cost_usd": total,
            "quote_hash": hashlib.sha256(quote.encode()).hexdigest()[:16],
            "route": "interrupt_for_human_override" if violations else "dispatch_approved",
            "messages": say(audit_line(total, len(violations)))}


def make_auditor(synthesize: Synthesizer | None = None):
    """The audit is code. A model may then explain a failed one to the reviewer."""
    def auditor(state: AgentState) -> dict:
        out = {**financial_auditor(state), "briefing": None}
        if not synthesize or out["route"] != "interrupt_for_human_override":
            return out
        after = {**state, **out}
        quote = itemised_quote(after)
        if quote:
            quote["lines"] = [{k: v for k, v in line.items() if k != "ref"}
                              for line in quote["lines"]]
        try:
            brief = synthesize({
                "problems": [wording.explain(v) for v in out["violations"]], "quote": quote,
                "choices": [{"name": wording.ACTIONS[a], "effect": wording.EFFECTS[a]}
                            for a in allowed_actions(after)]})
            out["briefing"] = {"summary": brief.summary[:800],
                               "options": [o[:200] for o in brief.options[:4]]}
        except Exception as exc:   # advice is optional: the pause works without it
            out["errors"] = [note("synthesizer", "ADVICE_UNAVAILABLE",
                                  f"{type(exc).__name__}: {exc}", state)]
        return out

    return auditor


# ---- Node 5 ----------------------------------------------------------------
def clear_token(state: AgentState) -> str:
    """Ties a clearance to this request as well as to the screening result."""
    seen = [state.get("request_id"), (state.get("screening") or {}).get("ref")]
    return hashlib.sha256(json.dumps(seen).encode()).hexdigest()[:16]


def screening_outage(state: AgentState) -> bool:
    codes = {v["code"] for v in state.get("violations") or []}
    return codes == {"SCREENING_UNAVAILABLE"}


def allowed_actions(state: AgentState) -> list[str]:
    violations = state.get("violations") or []
    actions = ["terminate"]
    # trying again after an outage is not a change of plan, so it has its own limit
    if screening_outage(state):
        replans, limit = state.get("outage_retries") or 0, MAX_OUTAGE_RETRIES
    else:
        replans, limit = state.get("reroute_count") or 0, MAX_REROUTES
    if replans < limit:
        actions.append("reroute")
    if violations and all(v["waivable"] for v in violations):
        actions.append("approve_override")
    if ({v["code"] for v in violations} == {"EXTRACTION_FAILED"}
            and (state.get("extraction_retries") or 0) < MAX_EXTRACTION_RETRIES):
        actions.append("retry_extraction")   # the model may only have been unavailable
    if {v["code"] for v in violations} == {"SANCTIONS_REVIEW"}:
        actions.append("clear_match")
    return actions


def refused(code: str, detail: str) -> dict:
    """Record why a decision was not accepted; the graph then pauses again."""
    error = {"node": "human", "code": code, "detail": detail[:200], "attempt": 1}
    return {"human_decision": None, "refusal": error, "errors": [dict(error)]}


def recorded(decision: dict) -> dict:
    """Keep only the fields we act on, at a bounded size."""
    return {k: str(decision[k])[:200]
            for k in ("action", "reviewer", "reason", "quote_hash", "clear_token")
            if decision.get(k) is not None}


def history(state: AgentState, decision: dict, **details) -> list:
    """Accepted decisions for this request, newest last."""
    return [*(state.get("decisions") or []), {**recorded(decision), **details}][-10:]


def replan(state: AgentState, decision: dict) -> dict:
    """Apply a reviewer's changes and discard everything derived from the old plan."""
    updates = decision.get("updates") or {}
    # omitted keeps the earlier restriction; [] lifts it
    modes = decision.get("allowed_modes", state.get("allowed_modes") or [])
    if not isinstance(updates, dict) or not (
            isinstance(modes, list) and all(m in MODES for m in modes)):
        return refused("INVALID_UPDATES", f"updates must be a mapping, modes from {MODES}")
    current = state.get("shipment")
    # On a parsed shipment only commercial terms may change. Parties and cargo
    # (including hazmat) need a new request.
    locked = sorted(map(str, updates.keys() - REVISABLE)) if current else []
    if locked:
        return refused("PROTECTED_FIELD", f"cannot change {locked}")
    try:
        shipment = Shipment.model_validate({**(current or {}), **updates})
    except ValidationError as exc:
        return refused("INVALID_UPDATES", str(exc))
    declared = state.get("declared_un") or []
    if set(declared) - {shipment.hazmat_un_number}:
        return refused("HAZMAT_UNRESOLVED", f"request mentions {declared}")
    if state.get("hazmat_required") and not shipment.hazmat_un_number:
        return refused("HAZMAT_UNRESOLVED", "a UN number is required for this cargo")
    before = {**(current or {}), "allowed_modes": state.get("allowed_modes") or []}
    after = {**shipment.model_dump(), "allowed_modes": modes}
    changes = {k: [before.get(k), after[k]] for k in [*updates, "allowed_modes"]
               if before.get(k) != after.get(k)}
    return {**fresh_request(), "request_id": state.get("request_id"),
            "cleared_parties": state.get("cleared_parties") or [],
            "decisions": history(state, decision, changes=changes),
            "human_decision": recorded(decision), "shipment": shipment.model_dump(),
            "raw_request": "", "violations": [], "allowed_modes": modes,
            "reroute_count": (state.get("reroute_count") or 0)
            + (0 if screening_outage(state) else 1),
            "outage_retries": (state.get("outage_retries") or 0)
            + (1 if screening_outage(state) else 0)}


def human_override(state: AgentState) -> dict:
    out = review(state)
    for error in out.get("errors", []):
        error["request_id"] = state.get("request_id")
    return out


def recent_errors(state: AgentState) -> list:
    """What is still wrong: failures not since recovered from, and the last refusal."""
    # a counter means it failed under the current plan: a reroute resets them
    counts = state.get("retry_counts") or {}
    failing = {n for n in ("logistics", "compliance") if counts.get(n) and not state.get(n)}
    if (state.get("screening") or {}).get("status") == "UNKNOWN":
        failing.add("sanctions")
    mine = [e for e in state.get("errors") or []
            if e.get("request_id") == state.get("request_id") and e["node"] in failing]
    refusal = [state["refusal"]] if state.get("refusal") else []
    return [{k: e[k] for k in ("node", "code", "detail")} for e in mine[-3:] + refusal]


def itemised_quote(state: AgentState) -> dict | None:
    """The total broken into its parts, each with the agent and raw reply it came from."""
    s, logistics = state.get("shipment"), state.get("logistics") or {}
    lane, customs = logistics.get("lane"), state.get("compliance")
    total = state.get("total_cost_usd")
    if not (s and lane and customs) or total is None:
        return None
    lines = [("Freight", lane["cost_usd"], "3A logistics", logistics["ref"]),
             ("Import duty", customs["duty_usd"], "3B compliance", customs["ref"]),
             ("Hazmat surcharge", customs["hazmat_surcharge_usd"], "3B compliance",
              customs["ref"])]
    return {"lines": [dict(zip(("item", "usd", "source", "ref"), line)) for line in lines],
            "total_usd": total, "budget_usd": s["budget_usd"],
            "over_budget_usd": max(0, total - s["budget_usd"]),
            "lane": f"{lane['lane_id']} ({lane['mode']})",
            "transit_days": lane["transit_days"], "deadline_days": s["deadline_days"],
            "documents": customs["documents"],
            "chosen_by": logistics.get("chosen_by", "rule"),
            "lane_reason": logistics.get("reason")}


def review(state: AgentState) -> dict:
    # This node re-runs from the top on resume: no side effects before interrupt().
    actions = allowed_actions(state)
    decision = interrupt({
        "violations": state.get("violations") or [], "allowed_actions": actions,
        "recent_errors": recent_errors(state),
        "clear_token": clear_token(state) if "clear_match" in actions else None,
        "shipment": state.get("shipment"), "raw_request": state.get("raw_request"),
        "projected_usd": state.get("total_cost_usd"), "quote_hash": state.get("quote_hash"),
        "quote": itemised_quote(state), "briefing": state.get("briefing"),
        "provenance": {k: (state.get(k) or {}).get("ref")
                       for k in ("screening", "logistics", "compliance")}})

    if not isinstance(decision, dict):
        return refused("INVALID_DECISION", "decision must be a mapping")
    action, reviewer = decision.get("action"), decision.get("reviewer")
    if action not in actions or not isinstance(reviewer, str) or not reviewer.strip():
        return refused("INVALID_DECISION", f"action {action!r} not permitted or no reviewer")
    if action == "approve_override":
        if decision.get("quote_hash") != state.get("quote_hash"):
            return refused("STALE_APPROVAL", "approval does not match the current quote")
        return {"human_decision": recorded(decision), "refusal": None,
                "decisions": history(state, decision)}
    if action == "terminate":
        return {"human_decision": recorded(decision), "status": "TERMINATED", "refusal": None,
                "decisions": history(state, decision)}
    if action == "retry_extraction":   # the request text is still in state
        return {"human_decision": recorded(decision), "refusal": None,
                "extraction_retries": (state.get("extraction_retries") or 0) + 1,
                "decisions": history(state, decision)}
    if action == "clear_match":
        screening = state.get("screening") or {}
        reason = decision.get("reason")
        if decision.get("clear_token") != clear_token(state):
            return refused("STALE_APPROVAL", "clear_token does not match the current result")
        if not isinstance(reason, str) or not reason.strip():
            return refused("INVALID_DECISION", "clearing a match needs a reason")
        hits = screening.get("hits") or []
        return {"human_decision": recorded(decision), "violations": [], "refusal": None,
                "cleared_parties": [*(state.get("cleared_parties") or []), *hits],
                "decisions": history(state, decision, cleared=hits)}
    return replan(state, decision)


# ---- terminal --------------------------------------------------------------
def dispatch(state: AgentState) -> dict:
    """Mock booking. Idempotent: one request and quote make at most one record."""
    decision = state.get("human_decision") or {}
    approved = (decision.get("action") == "approve_override"
                and decision.get("quote_hash") == state.get("quote_hash"))
    if not state.get("quote_hash") or not (state.get("route") == "dispatch_approved" or approved):
        raise RuntimeError("refusing to dispatch without an approved quote")
    dispatch_id = "DSP-" + state["quote_hash"]
    booked = {"status": "DISPATCHED", "dispatch_id": dispatch_id,
              "messages": say(f"Dispatched {dispatch_id}")}
    record_path = ledger() / f"{dispatch_id}.json"
    if record_path.exists():   # a replay: the booking already happened
        return booked
    screening_ref = (state.get("screening") or {}).get("ref")
    if approved:
        # the pause may have lasted days: watchlists can change in the meantime
        check = sanctions_agent(state)
        status = check["screening"]["status"]
        if status != "CLEAR":
            return {**check, "human_decision": None, "route": "interrupt_for_human_override"}
        screening_ref = check["screening"]["ref"]
    with booking_lock():   # the credit check and the booking are one step
        # other orders may have used the credit since this one was quoted
        if record_path.exists():   # booked while we waited for the lock
            return booked
        credit = available_credit(state["shipment"].get("customer_id"))
        if state["total_cost_usd"] > credit:
            return {"human_decision": None, "route": "interrupt_for_human_override",
                    "briefing": None,
                    "violations": [violation("CREDIT_EXCEEDED", f"only ${credit:,} left")]}
        # Write fully, then publish with link(): atomic, and it never overwrites.
        handle, temp = tempfile.mkstemp(dir=record_path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w") as record:
                customs = state.get("compliance") or {}
                json.dump({"shipment": state["shipment"], "total_usd": state["total_cost_usd"],
                           "lane": (state.get("logistics") or {}).get("lane"),
                           **{k: customs.get(k) for k in
                              ("duty_usd", "hazmat_surcharge_usd", "documents")},
                           "approval": decision if approved else None,
                           "screening_ref": screening_ref,
                           "decisions": state.get("decisions") or []}, record)
            os.link(temp, record_path)
        except FileExistsError:
            pass   # a replay of this step
        finally:
            os.unlink(temp)
        return booked
