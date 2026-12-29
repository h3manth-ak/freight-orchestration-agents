# Technical design

Cross-border freight orchestration with LangGraph and MCP. See the
[requirements](requirements.md). MCP tools, watchlists, rates, the credit ledger and
booking are **mocks with invented data**.

## 1. Design principle

A model may *interpret*; code *decides*. Screening verdicts, arithmetic, limits, routing
and approvals are deterministic.

Three agents use a model. Without a model (`--offline`, or the offline choice in the web
view) Node 1 reads `key: value;` text and 3A and 4 use rules alone.

| Agent | What the model does | What code controls |
|---|---|---|
| 1 Router | reads free text into fields | validation, the UN number cross-check |
| 3A Logistics | calls `find_routes`, picks a lane, says why | which lanes can be booked |
| 4 Synthesizer | explains a failed audit and lists options | violations, route, allowed actions |

**Node 1.** `openai_extractor` (`gpt-6-luna`, chosen by [measurement](model-selection.md))
and `claude_extractor` (`claude-opus-5-6`) in [`parser.py`](../freight/parser.py) use
structured output and share one prompt, schema and set of rules. Every value may be left
empty, so a missing one reaches a human instead of being invented. Refusals, cut-off
replies, dangerous goods without a UN number and requests for more than one shipment also
go to a human.

**3A and 4** are in [`agents.py`](../freight/agents.py), for both providers. The logistics
agent is offered one tool with no arguments: code fills in the shipment, so the model
cannot change what is being routed. Its choice is booked only if it is in the tool's reply,
accepts the cargo, uses an allowed mode, meets the deadline when any lane does, is not
beaten on both cost and time by another lane, and is not over budget when the cheapest
suitable lane is within it. Otherwise the rule's lane is used (cheapest within the
deadline) and `ADVICE_REJECTED` is recorded. Node 4 checks again once duty is known: if the total with a dearer model
lane exceeds the budget or available credit, the rule's lane replaces it. Within those limits it may pay more for speed.

The synthesizer runs inside Node 4, only when the audit fails. Its text is shown to the
reviewer as advice and nothing reads it back. If either model call fails, the run carries on
without it. Neither agent sees free text written by the customer.

Extraction and agent paths for both providers are tested against a fake HTTP transport.
The OpenAI paths have also been run against the live API; the Claude paths have not. Extracted figures
(budget, value, weight, countries) are only checked for format; UN numbers are the one value
cross-checked against the text.

**Why sanctions and compliance are not model-driven.** A screening verdict must not be
something a model can be talked out of, and with mock tariff data there is nothing for a
compliance model to reason about.

**Questions that are not freight requests.** The same model call labels the message as a
freight request, a question about the assistant, or off topic. The last two end the run
with a fixed reply: nothing is screened, paused or booked, and the model writes none of the
text. Shipment details outrank the label, so a real request is not waved away. The offline
parser does not do this.

## 2. Graph topology

```mermaid
flowchart TD
    S([START]) --> R[1 Input Router & Segmenter]
    R -->|parsed| G[2 Global Sanctions Agent]
    R -->|rejected| H[5 Human-in-the-Loop]
    R -->|greeting or question| Q([END answered])
    G -->|CLEAR| F((fanout))
    G -->|REVIEW or tool down| H
    G -->|DENIED| E([END blocked])
    F --> A[3A Logistics Booking]
    F --> C[3B Compliance & Customs]
    A --> AU[4 Financial Auditor]
    C --> AU
    AU -->|dispatch_approved| D[dispatch]
    AU -->|trigger_mcp_schema_retry| F
    AU -->|interrupt_for_human_override| H
    H -->|approve_override| D
    H -->|reroute or clear_match| G
    H -->|retry_extraction| R
    H -->|terminate| X([END])
    H -->|refused input| H
    D -->|booked or denied| Y([END])
    D -->|final screening or credit check fails| H
```

Wiring: [`graph.py`](../freight/graph.py). Edges: [`routing.py`](../freight/routing.py).

| Node | Work | MCP tool |
|---|---|---|
| 1 Router | extract and validate a `Shipment` | none |
| 2 Sanctions | screen customer, shipper, consignee and other named parties | `screen_entities` |
| 3A Logistics | choose a lane (model proposes, code verifies) | `find_routes` |
| 3B Compliance | duties, surcharge, documents | `assess_customs` |
| 4 Auditor & Synthesizer | fan-in barrier; credit, budget, deadline; reviewer briefing | none |
| 5 Human | pause, check the decision, replan | none |
| dispatch | book once; screen again after an override | `screen_entities` |

## 3. AgentState

Definition: [`state.py`](../freight/state.py).

```python
MAX_MESSAGES, MAX_ERRORS, MAX_DETAIL = 12, 10, 200   # history windows
MAX_RETRIES = 3              # tool attempts per MCP-backed node, per plan
MAX_REROUTES = 2             # human replans per request
MAX_OUTAGE_RETRIES = 3       # replans after a screening outage
MAX_EXTRACTION_RETRIES = 3   # re-reads after a model failure
RESET = "__reset__"          # in a counter update: clear every counter

class Shipment(BaseModel):   # Node 1 output; unknown fields are rejected
    customer_id: str         # names: 1-200 characters, normalised
    shipper: str
    consignee: str
    other_parties: list[str]             # at most 10, all screened
    origin: str                          # two capital letters
    destination: str                     # the same, and not the origin
    cargo: str
    weight_kg: int                       # this and the next three: above 0, capped
    cargo_value_usd: int
    budget_usd: int
    deadline_days: int
    hazmat_un_number: str | None = None  # "UN" and four digits

class ErrorRecord(TypedDict):
    node: str
    code: str
    detail: str              # truncated; never a raw payload or stack trace
    attempt: int             # stored entries also carry request_id

class Violation(TypedDict):
    code: str
    detail: str
    waivable: bool           # may a human approve past it?

Route = Literal["dispatch_approved", "trigger_mcp_schema_retry",
                "interrupt_for_human_override"]

class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], bounded_messages]
    raw_request: str
    declared_un: list[str]
    hazmat_required: bool
    request_id: str
    shipment: dict | None
    screening: dict | None
    logistics: dict | None
    compliance: dict | None
    violations: list[Violation]
    total_cost_usd: int | None
    quote_hash: str | None
    route: Route | None
    briefing: dict | None
    retry_counts: Annotated[dict[str, int], add_counts]
    errors: Annotated[list[ErrorRecord], bounded_errors]
    reroute_count: int
    outage_retries: int
    extraction_retries: int
    allowed_modes: list[str]
    human_decision: dict | None
    refusal: dict | None
    decisions: list[dict]
    cleared_parties: list[str]
    status: str
    dispatch_id: str | None
```

### Reducers, counters and errors

```python
def bounded_messages(old, new):      # upsert or delete by id, keep the last 12
    return add_messages(old, new)[-MAX_MESSAGES:]

def bounded_errors(old, new):        # cap each detail at 200, keep the last 10
    capped = [{**e, "detail": e["detail"][:MAX_DETAIL]} for e in new]
    return (old + capped)[-MAX_ERRORS:]

def add_counts(old, new):            # increments, safe for parallel writers
    if RESET in new:
        return {}
    return {k: old.get(k, 0) + new.get(k, 0) for k in old.keys() | new.keys()}
```

- 3A and 3B write different keys. The keys they share have reducers.
- Retry counters are separate from the error list, so trimming history cannot reset a limit.
- Loops are bounded: 2 reroutes per request, and 3 tool attempts per plan (a reroute
  starts the count again). Each screening makes up to 3 attempts of its own. A request
  allows 3 re-reads after a model failure and 3 replans after a screening outage.
- One loop has no count: a refused decision pauses again. It advances only when a human
  sends new input, and capping it would end an order over a typing mistake.
- Node 1 resets the results derived from the previous request on the same thread. The
  bounded `messages` and `errors` histories carry over.

## 4. Routing after Node 4

The auditor writes `route`; the edge only reads it, so the choice is checkpointed.

```python
# routing.py
def after_router(state):
    if state.get("status") == "ANSWERED":
        return "end"                 # not a freight request
    return "sanctions" if state.get("shipment") else "human"

def after_sanctions(state):
    status = state["screening"]["status"]
    if status == "DENIED":
        return "blocked"             # terminal: no human can override
    return "fanout" if status == "CLEAR" else "human"

def after_auditor(state: AgentState) -> Route:
    return state["route"]

def after_human(state):              # where a decision at Node 5 leads
    decision = state.get("human_decision")
    if not decision:
        return "human"               # refused input: ask again
    return {"terminate": "end", "approve_override": "dispatch",
            "reroute": "sanctions", "clear_match": "sanctions",
            "retry_extraction": "router"}[decision["action"]]

def after_dispatch(state):           # no status: the final checks held the booking
    return "end" if state.get("status") else "human"
```

How the auditor chooses:

```python
# financial_auditor, simplified
failed = [n for n in ("logistics", "compliance") if not state.get(n)]
if failed:
    if any(counts.get(n, 0) >= MAX_RETRIES for n in failed):
        route = "interrupt_for_human_override"       # MCP_RETRIES_EXHAUSTED
    else:
        route = "trigger_mcp_schema_retry"
else:
    violations = check_lane_credit_budget_deadline(...)
    route = "interrupt_for_human_override" if violations else "dispatch_approved"

# graph.py
g.add_edge(["logistics_3a", "compliance_3b"], "auditor")   # waits for both
g.add_conditional_edges("auditor", routing.after_auditor, {
    "dispatch_approved": "dispatch",
    "trigger_mcp_schema_retry": "fanout",
    "interrupt_for_human_override": "human",
})
```

**Why a retry re-enters at `fanout`.** The barrier edge fires only when both parents have
run. Re-running only the failed node would never satisfy it. Both are triggered, and the
branch that already succeeded returns without calling its tool.

**What the retry does.** After a malformed reply, the next attempt first fetches the
tool's input schema again (`check_contract`). If the tool is still offered and accepts the
same arguments, the reply is treated as a passing fault and the call is repeated. If the
tool is gone, an argument was removed or changed type, or a new one is required, the
result is `MCP_CONTRACT_CHANGED` and it goes to a human without further attempts.
Arguments are never renamed or dropped to fit, because that could lose something like the
hazmat flag. A transport failure is simply repeated. An error reported by the tool itself,
such as an unsupported country, is not retried.

## 5. Human-in-the-loop

`interrupt()` pauses the run and the checkpointer stores it. The demo uses SQLite, so a
different process can resume.

| Violation | `approve_override` | `reroute` | `terminate` |
|---|---|---|---|
| `BUDGET_BREACHED`, `DEADLINE_MISSED` | yes | yes | yes |
| `CREDIT_EXCEEDED`, `NO_VALID_LANE`, `MCP_RETRIES_EXHAUSTED` | no | yes | yes |
| `SANCTIONS_REVIEW` (also `clear_match`) | no | yes | yes |
| `SCREENING_UNAVAILABLE` | no | yes | yes |
| `INVALID_REQUEST`, `INCOMPLETE_REQUEST`, `HAZMAT_UNRESOLVED`, `MULTIPLE_SHIPMENTS` | no | yes | yes |
| `EXTRACTION_FAILED` (also `retry_extraction`) | no | yes | yes |

`reroute` is offered only while fewer than 2 have been used; after a screening outage it
has a separate limit of 3. `retry_extraction` is limited to 3. `approve_override` needs
*every* violation to be waivable, so a budget breach with a credit breach cannot be
approved.

A party **screened** as denied ends the run. A request rejected by Node 1 reaches a human
before any screening, so its raw text may name a denied party; a reroute screens it.

- An approval must carry the current `quote_hash`, which is unique to the request.
- `clear_match` dismisses a *possible* match for this request only. It needs a reason and
  the `clear_token` shown at the pause, which is tied to this request and its screening. A denial cannot be cleared.
- The pause lists the recent failures for this request and why a decision was refused.
- Accepted decisions, including old and new values from a reroute, are kept in `decisions`
  and written into the booking.
- On a parsed shipment a reroute may change only budget, deadline and transport modes.
  It is screened again and re-quoted.
- Dangerous goods seen by the reader stay binding if the request is rejected for
  something else: completing it needs a UN number.
- A UN number written in the request (`UN1234`, `UN/ID No. 1234`, `UN numbers 1234 plus
  5678` and similar) must be accounted for, whatever read the request. This pattern check
  is a backstop for a model mistake, not the reader, and cannot cover every wording.
- A screening outage can be retried with `reroute` without using up the reroute limit.
- The pause carries an itemised quote: freight, duty and surcharge, each with the agent
  and raw reply it came from, plus budget and overage.
- An override is screened once more before booking.
- The node has no side effects before `interrupt()`, because it re-runs on resume.
- A booking consumes mock credit. The check and the booking happen under one lock, so
  concurrent orders on one machine cannot overdraw it.
- The booking record holds the lane, duties, documents, decisions and the screening it
  relied on.
- The booking record is written to a temporary file and hard-linked into place. Replaying
  the dispatch step for the same request and quote does not book twice, and a failed write
  is not a booking. The file is not flushed to disk explicitly (power loss is not covered).

## 6. State memory lifecycle

1. **Offload at the boundary.** [`call_tool`](../freight/mcp_client.py) stores the raw
   reply by content hash and returns a validated projection plus a `sha256:` ref.
2. **Allow-list by schema.** Fields outside the Pydantic model, such as lane telemetry and
   tariff schedules, never enter state. Reply lists and lane and document strings are
   size-limited.
3. **Reduce early.** 3A keeps one lane and an option count.
4. **Consume and clear.** Node 1 empties `raw_request` once parsed. A rejected request is
   kept, capped at 4,000 characters, for the reviewer.
5. **Bound histories.** Messages and errors are windowed.
6. **Scope model input.** No model receives the state. The extractor sees only the request
   text, the logistics agent sees routing fields and lanes, and the synthesizer sees the
   problems found, the quote and the allowed choices. Their replies are length-capped.

Measured on the demo request at the human pause: about 2,100 characters of state for about
106,000 characters of raw replies. [`test_memory.py`](../tests/test_memory.py) enforces
under 6,000 and over 80,000.

**Not solved by this:** earlier checkpoints still hold the original request, and artifacts
are never deleted. Production needs a retention policy for both.

## 7. MCP integration

[`mcp_server.py`](../freight/mcp_server.py) is an MCP server with mock tools. By default
the client connects to it in memory; `mcp_client.TARGET` can be a URL or stdio parameters
(stdio is tested).

## 8. Front ends and observability

[`demo.py`](../demo.py) and [`ui.py`](../ui.py) build the same graph; neither contains a
business rule. Each keeps its own checkpoints and mock ledger.

- **Plain wording:** [`wording.py`](../freight/wording.py) turns codes into sentences for
  both front ends. It decides nothing. `demo.py --json` prints the full pause payload.
- **Command line:** `start` runs to the end or to a pause, and `resume` sends the decision
  from a new process. Only the default request has a routing fault injected.
- **Web view:** shows the graph, what each node wrote, MCP calls, raw replies, logs and the
  booking. It takes the decision at a pause, offers to continue a run that stopped part-way,
  and runs one request at a time. Request-derived text is shown literally.
- **Models:** `resume` after a replan uses the same models as `start`.
- **Logs:** every MCP call is logged on `freight.mcp` with the tool, arguments, duration and
  artifact ref, or the failure code. The arguments include party names, so production logs
  need the same access control and retention as the data.

## 9. Requirement traceability

| Requirement | Code | Tests |
|---|---|---|
| FR-1 parse request | `parser.py`, `make_router` | `test_parser.py`, `test_router.py` |
| FR-2 screen first | `sanctions_agent`, `after_sanctions` | `test_sanctions.py`, `test_graph.py` |
| FR-3 transit lanes | `make_logistics`, `agents.py` | `test_logistics.py`, `test_agents.py` |
| FR-4 duties and dangerous goods | `compliance_agent` | `test_compliance.py` |
| FR-5 parallel, then audit | `graph.py` | `test_graph.py` |
| FR-6 credit and budget | `financial_auditor` | `test_auditor.py`, `test_review_gaps.py` |
| FR-7 pause and persist | `human_override` | `test_human.py`, `test_demo.py` |
| FR-8 three routes | `after_auditor` | `test_routing.py`, `test_graph.py` |
| FR-9 own input, general questions | `parser.py`, `demo.py`, `ui.py` | `test_openai_extractor.py`, `test_demo.py`, `test_ui.py` |
| NFR-1 fail closed | `screen_parties`, `sanctions_agent` | `test_sanctions.py`, `test_mcp.py` |
| NFR-2 bounded loops | `state.py` limits | `test_graph.py`, `test_human.py` |
| NFR-3 small state | `call_tool` | `test_memory.py` |
| NFR-4 deterministic decisions | `financial_auditor` | `test_auditor.py` |
| NFR-5 no double booking | `dispatch` | `test_dispatch.py` |

## 10. Known limitations

**Input and extraction**
- Free-form text needs a model, so the default demo needs a key and sends the request to
  an external API.
- The logistics agent and synthesizer are not evaluated for quality, only guarded. With
  three mock lanes there is little to choose, and lane choice can differ between runs.
  A failed audit costs one extra model call and each routing costs two.
- Listing every named party and reading figures correctly depends on the model, and only a
  small [smoke test](model-selection.md) measures it.
- Hazmat is detected from written UN numbers only. A description without a number is
  missed, and text such as "UN 2030" is wrongly read as one (which stops for a human).
- One UN number per shipment. A request with two can only be terminated.
- One shipment per request. Spotting a second one depends on the model; no code check
  backs it up.
- A figure after a UN number is skipped only when it carries a weight, volume, money or time unit.
  Other bare four-digit numbers in a list are treated as UN numbers.
- Dangerous goods handling is minimal: a surcharge, a lane flag and a declaration check.
  There are no hazard classes, packing groups, segregation or per-mode rules.
- A reviewer completing a rejected request is trusted to enter the right parties.

**Money and booking**
- Credit is checked at booking, not reserved at quoting. The lock covers one machine; a
  shared database would need a transaction.
- Resubmitting the same order is a new request and books again.
- Quotes do not expire, and rates are not refreshed before an approved override.

**Compliance and approval**
- Screening covers party names only (the customer by its ID); no country or goods
  embargo checks. Matching ignores case, accents, extra spaces and common invisible characters,
  and is otherwise exact: punctuation, word spacing, spelling variants and aliases are not
  matched.
- A name with any character outside printable ASCII once accents are removed (another
  script, "ø", a curly apostrophe) is a possible match, even when legitimate. A reviewer can clear it,
  including a deliberate look-alike of a denied name. Look-alikes within ASCII, such as a
  zero for an "O", are not detected.
- Lane acceptance of dangerous goods is taken from the routing tool.
- `reviewer` is free text. There are no approval authority levels, so anyone who can
  resume a run can approve an override or clear a possible match.
- `reroute` and `terminate` are not tied to a particular quote.
- The audit trail covers accepted decisions for bookings; a terminated order's trail
  exists only in its checkpoints.
- The customer account is whatever the request text claims; it is not authenticated. An
  unrecognised spelling of a name gets no credit and can only be terminated. In production
  it would come from the signed-in caller, not from the text.

**Operations**
- The web view has no login and listens on `localhost` only; do not expose it.
- The mock covers ten countries. An unsupported code cannot be changed by a reroute.
- Every tool-reported error is treated as permanent, including ones a real server might
  report for a passing problem.
- No transport backoff, tracing or CI workflow. SQLite and local files would be replaced
  by Postgres and object storage.
