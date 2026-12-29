# Requirements

## Problem
Corporate clients send unformatted, natural-language freight requests, for example
hazardous goods crossing borders on a tight budget and deadline. The system moves real
money and works under legal constraints, so LLM reasoning must sit inside deterministic
guardrails.

## Functional requirements
| ID | Requirement |
|---|---|
| FR-1 | Parse a raw request into structured state |
| FR-2 | Screen parties against sanctions watchlists, via an MCP tool, before any logistics work |
| FR-3 | Find transit lanes via an MCP freight routing tool |
| FR-4 | Calculate duties and dangerous-goods obligations via an MCP customs tool |
| FR-5 | Run FR-3 and FR-4 in parallel; audit only after both resolve |
| FR-6 | Check total cost against the corporate credit ledger and the customer budget |
| FR-7 | On a constraint violation, pause, persist state and wait for a human |
| FR-8 | Route after the audit to `dispatch_approved`, `trigger_mcp_schema_retry` or `interrupt_for_human_override` |
| FR-9 | Accept a request typed by the user (CLI or web view); answer questions about the system and decline unrelated ones |

## Non-functional requirements
| ID | Requirement |
|---|---|
| NFR-1 | Screening fails closed |
| NFR-2 | Every loop has an upper bound |
| NFR-3 | Raw MCP payloads do not accumulate in graph state |
| NFR-4 | Screening, limits and approvals are deterministic and testable; code verifies any model proposal |
| NFR-5 | A replayed step cannot book a shipment twice |

## Deliverables
1. The `AgentState` schema, with message reducers, loop counters and error history.
2. Graph topology and the conditional routing logic after the audit.
3. A state memory lifecycle strategy against context-window bloat.

## Assumptions and scope
- MCP tools, watchlists, rates and the credit ledger are mocks with invented data.
- No real carrier, customs or payment integration.
