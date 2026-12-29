# Technical design

Cross-border freight orchestration with LangGraph and MCP. See the
[requirements](requirements.md). MCP tools, watchlists, rates, the credit ledger and
booking are **mocks with invented data**.

## 1. Design principle

A model may *interpret*; code *decides*. Screening verdicts, arithmetic, limits, routing
and approvals are deterministic.

Only Node 1 can call a model, through the `Extractor` seam in
[`parser.py`](../freight/parser.py). `llm_extractor` wraps any LangChain chat model with
structured output; it is tested with a stand-in and **has not been run against a real
model**. The default `rule_extractor` reads `key: value;` text, not free prose. The other
"agents" are deterministic nodes that call MCP tools.

## 2. Graph topology

```mermaid
flowchart TD
    S([START]) --> R[1 Input Router & Segmenter]
    R -->|parsed| G[2 Global Sanctions Agent]
    R -->|rejected| H[5 Human-in-the-Loop]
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
    H -->|reroute| G
    H -->|terminate| X([END])
    H -->|refused input| H
    D -->|booked or denied| Y([END])
    D -->|final screening not clear| H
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
- Loops are bounded: 3 attempts per MCP call site, 2 reroutes per request. A refused
  human decision repeats only when a human sends new input.
- Node 1 resets everything derived from the previous request on the same thread.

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
error. It is taken for any tool failure, not only schema mismatches. That handles transient
faults. A permanent schema change uses up the attempts and goes to a human.

## 5. Human-in-the-loop

`interrupt()` pauses the run and the checkpointer stores it. The demo uses SQLite, so a
different process can resume.

| Violation | `approve_override` | `reroute` | `terminate` |
|---|---|---|---|
| `BUDGET_BREACHED`, `DEADLINE_MISSED` | yes | yes | yes |
| `CREDIT_EXCEEDED`, `NO_VALID_LANE`, `MCP_RETRIES_EXHAUSTED` | no | yes | yes |
| `SANCTIONS_REVIEW`, `SCREENING_UNAVAILABLE` | no | yes | yes |
| `INVALID_REQUEST`, `INCOMPLETE_REQUEST`, `EXTRACTION_FAILED`, `HAZMAT_UNRESOLVED` | no | yes | yes |

A denied party ends the run and never reaches a human.

- An approval must carry the current `quote_hash`, which is unique to the request.
- On a parsed shipment a reroute may change only budget, deadline and transport modes.
  It is screened again and re-quoted.
- A UN number seen in the request cannot be dropped by completing the request by hand.
- An override is screened once more before booking.
- The node has no side effects before `interrupt()`, because it re-runs on resume.
- The booking record is written to a temporary file and hard-linked into place, so a
  replay cannot book twice and a partial write is not a booking.

## 6. State memory lifecycle

1. **Offload at the boundary.** [`call_tool`](../freight/mcp_client.py) stores the raw
   reply by content hash and returns a validated projection plus a `sha256:` ref.
2. **Allow-list by schema.** Fields outside the Pydantic model, such as lane telemetry and
   tariff schedules, never enter state. Lists and names in replies are size-limited.
3. **Reduce early.** 3A keeps one lane and an option count.
4. **Consume and clear.** Node 1 empties `raw_request` once parsed. A rejected request is
   kept, capped at 4,000 characters, for the reviewer.
5. **Bound histories.** Messages and errors are windowed.
6. **Scope model input.** The extractor sees only the request text. A model node added
   later should receive the fields it needs, not the whole state.

Measured in [`test_memory.py`](../tests/test_memory.py) on the demo request: about 2,100
characters of state for about 106,000 characters of raw replies.

**Not solved by this:** earlier checkpoints still hold the original request, and artifacts
are never deleted. Production needs a retention policy for both.

## 7. MCP integration

[`mcp_server.py`](../freight/mcp_server.py) is an MCP server with mock tools. By default
the client connects to it in memory; `mcp_client.TARGET` can be a URL or stdio parameters
(stdio is tested).

## 8. Requirement traceability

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
| NFR-1 fail closed | `screen_parties`, `sanctions_agent` | `test_sanctions.py`, `test_mcp.py` |
| NFR-2 bounded loops | `state.py` limits | `test_graph.py`, `test_human.py` |
| NFR-3 small state | `call_tool` | `test_memory.py` |
| NFR-4 deterministic decisions | `financial_auditor` | `test_auditor.py` |
| NFR-5 no double booking | `dispatch` | `test_dispatch.py` |

## 9. Known limitations

- Credit is checked but not reserved, so concurrent orders could together exceed a limit.
- Watchlist matching is exact after normalisation; no fuzzy or transliteration matching.
- With a model extractor, listing every named party depends on the model.
- A hazmat mention without a UN number is not detected.
- A reviewer completing an unparsed request is trusted to enter the right parties.
- `reroute` and `terminate` are not tied to a particular quote.
- Quotes do not expire, and rates are not refreshed before an approved override.
- `reviewer` is free text, not an authenticated identity.
- Lane acceptance of dangerous goods is taken from the routing tool.
- No transport backoff, tracing or CI workflow. SQLite and local files would be replaced
  by Postgres and object storage.
