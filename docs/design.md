# Technical design

Cross-border freight orchestration with LangGraph and MCP. See the
[requirements](requirements.md). MCP tools, watchlists, rates, the credit ledger and
booking are **mocks with invented data**.

## 1. Design principle

A model may *interpret*; code *decides*. Screening verdicts, arithmetic, limits, routing
and approvals are deterministic.

Only Node 1 calls a model, through the `Extractor` seam in
[`parser.py`](../freight/parser.py):

- `openai_extractor` (`gpt-6-luna`, chosen by [measurement](model-selection.md)) and
  `claude_extractor` (`claude-opus-5-6`) read free-form text with structured output. They
  share one prompt, schema and set of rules. Every value may be left empty, so a missing
  one reaches a human instead of being invented. Refusals, cut-off replies and dangerous
  goods without a UN number also go to a human.
- `rule_extractor` reads structured `key: value;` text offline, for the tests and for
  `demo.py start --offline`. The demo uses OpenAI by default; `build_graph` takes the
  extractor as an argument.

The OpenAI path has been run against the live API. The Claude path is tested only against a
fake HTTP transport. Every other node is deterministic. Extracted figures (budget, value,
weight, countries) are only checked for format; UN numbers are the one value cross-checked
against the text.

**Questions that are not freight requests.** The same model call labels the message as a
freight request, a question about the assistant, or off topic. The last two end the run
with a fixed reply: nothing is screened, paused or booked, and the model writes none of the
text. Shipment details outrank the label, so a real request is not waved away. The offline
parser does not do this.

**Why the other agents are not model-driven.** Each is an agent in the graph sense: it owns
one responsibility, its own tool and its own slice of state, and runs independently (3A and
3B in parallel). Their decisions are screening verdicts, money and limits, where the same
input must give the same answer and an auditor must be able to say why. A model there would
add cost, latency and an injection surface without improving the decision. Natural next
uses for a model, always with code keeping the final say: explaining a violation to the
reviewer, or ranking lanes when the trade-off is not numeric.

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
| 3A Logistics | choose a lane | `find_routes` |
| 3B Compliance | duties, surcharge, documents | `assess_customs` |
| 4 Auditor | fan-in barrier; credit, budget, deadline | none |
| 5 Human | pause, check the decision, replan | none |
| dispatch | book once; screen again after an override | `screen_entities` |

## 3. AgentState

Definition: [`state.py`](../freight/state.py).

```python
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
    retry_counts: Annotated[dict[str, int], add_counts]
    errors: Annotated[list[ErrorRecord], bounded_errors]
    reroute_count: int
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
  starts the count again). Each screening makes up to 3 attempts of its own. A refused
  human decision repeats only when a human sends new input.
- Node 1 resets the results derived from the previous request on the same thread. The
  bounded `messages` and `errors` histories carry over.

## 4. Routing after Node 4

The auditor writes `route`; the edge only reads it, so the choice is checkpointed.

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

**What the retry does.** It repeats the call; it does not rewrite the request from the
error. It covers schema mismatches and transport failures. A permanent schema change uses
up the attempts and goes to a human. An error reported by the tool itself, such as an
unsupported country, is not retried.

## 5. Human-in-the-loop

`interrupt()` pauses the run and the checkpointer stores it. The demo uses SQLite, so a
different process can resume.

| Violation | `approve_override` | `reroute` | `terminate` |
|---|---|---|---|
| `BUDGET_BREACHED`, `DEADLINE_MISSED` | yes | yes | yes |
| `CREDIT_EXCEEDED`, `NO_VALID_LANE`, `MCP_RETRIES_EXHAUSTED` | no | yes | yes |
| `SANCTIONS_REVIEW` (also `clear_match`) | no | yes | yes |
| `SCREENING_UNAVAILABLE` | no | yes | yes |
| `INVALID_REQUEST`, `INCOMPLETE_REQUEST`, `HAZMAT_UNRESOLVED` | no | yes | yes |
| `EXTRACTION_FAILED` (also `retry_extraction`) | no | yes | yes |

`reroute` is offered only while fewer than 2 have been used, except after a screening
outage. `approve_override` needs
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
- A UN number written in the request (`UN1234`, `UN/ID No. 1234`, `UN numbers 1234 plus
  5678` and similar) must be accounted for, whatever read the request. This pattern check
  is a backstop for a model mistake, not the reader, and cannot cover every wording.
- A screening outage can be retried with `reroute` without using up the reroute limit.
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
6. **Scope model input.** The extractor sees only the request text. A model node added
   later should receive the fields it needs, not the whole state.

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

- **Command line:** `start` runs to the end or to a pause, and `resume` sends the decision
  from a new process. Only the default request has a routing fault injected.
- **Web view:** shows the graph, what each node wrote, MCP calls, raw replies, logs and the
  booking. It takes the decision at a pause, offers to continue a run that stopped part-way,
  and runs one request at a time. Request-derived text is shown literally.
- **Logs:** every MCP call is logged on `freight.mcp` with the tool, arguments, duration and
  artifact ref, or the failure code. The arguments include party names, so production logs
  need the same access control and retention as the data.

## 9. Requirement traceability

| Requirement | Code | Tests |
|---|---|---|
| FR-1 parse request | `parser.py`, `make_router` | `test_parser.py`, `test_router.py` |
| FR-2 screen first | `sanctions_agent`, `after_sanctions` | `test_sanctions.py`, `test_graph.py` |
| FR-3 transit lanes | `logistics_agent` | `test_logistics.py` |
| FR-4 duties and dangerous goods | `compliance_agent` | `test_compliance.py` |
| FR-5 parallel, then audit | `graph.py` | `test_graph.py` |
| FR-6 credit and budget | `financial_auditor` | `test_auditor.py` |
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
- Listing every named party and reading figures correctly depends on the model, and only a
  small [smoke test](model-selection.md) measures it.
- Hazmat is detected from written UN numbers only. A description without a number is
  missed, and text such as "UN 2030" is wrongly read as one (which stops for a human).
- One UN number per shipment. A request with two can only be terminated.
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
  embargo checks. Matching is exact after normalisation.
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
