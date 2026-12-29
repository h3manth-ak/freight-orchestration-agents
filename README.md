# Freight orchestration agents

A multi-agent system for cross-border freight orchestration, built with LangGraph and the
Model Context Protocol (MCP). A client writes a request in plain English; the system screens
the parties, finds a lane, works out customs duties and documents, checks credit and budget,
and then books it or pauses for a human.

**Status:** the pipeline runs end to end. The MCP tools, watchlists, rates, credit ledger and
booking are **mocks with invented data**. Models read the request, propose a lane and brief
the reviewer; code verifies the lane and makes every screening, limit and approval decision.

## How it works

```mermaid
flowchart LR
    R[1 Router] --> S[2 Sanctions]
    S --> L[3A Logistics]
    S --> C[3B Compliance]
    L --> A[4 Auditor]
    C --> A
    A -->|dispatch_approved| D[Dispatch]
    A -->|trigger_mcp_schema_retry| L
    A -->|trigger_mcp_schema_retry| C
    A -->|interrupt_for_human_override| H[5 Human]
    H --> S
    H --> D
```

This is the main path. [The design](docs/design.md) has the full graph, including blocked,
refused and answered requests.

- **Three model-driven agents:** the router reads the request, the logistics agent calls the
  routing tool and picks a lane, and the synthesizer explains a failed audit. Code checks
  each result, and the pipeline still works if a model is unavailable.
- **Screening comes first** and fails closed: a denied party ends the run.
- **3A and 3B run in parallel** and the auditor waits for both.
- **State stays small.** Raw MCP replies are stored outside the graph; state keeps validated
  fields and a content hash.
- **Loops are bounded**, and a paused run is checkpointed, so it can be resumed later.
- **A booking happens once**, after a screening and credit check.

## Run it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
pytest -q                                  # no key needed
```

To read plain English, put `OPENAI_API_KEY=...` in `.env` (ignored by git) or in the
environment. Calls are billed to your account. Without a key, use `--offline` or the
offline parser in the web view.

### Web view

```bash
streamlit run ui.py
```

Type your own request or question, or keep the sample. The page shows each node, MCP call,
log line and state change, and takes the human decision when a run pauses. The sidebar picks
which models run (or rules alone), can break one routing reply to show the retry, shows the credit left
and resets the mock bookings. It has no login and listens on `localhost` only.

### Command line

```bash
python demo.py start                       # over-budget hazmat shipment, pauses
python demo.py start "<your request or question>"
python demo.py resume approve_override <quote_hash>   # new process, resumes from SQLite
python demo.py start --json                           # also print the full pause payload
```

Other decisions at a pause:

```bash
python demo.py resume reroute budget_usd=50000     # also deadline_days=, mode=sea|any
python demo.py resume clear_match <clear_token> "<reason>"   # possible sanctions match
python demo.py resume retry_extraction             # after a model outage
python demo.py resume terminate
```

Other ways to read the request:

```bash
python demo.py start --claude     # ant auth login, or set ANTHROPIC_API_KEY
python demo.py start --offline    # no key: a structured `key: value;` request
```

OpenAI uses `gpt-6-luna` ([why](docs/model-selection.md)). The Claude path uses
`claude-opus-5-6`, needs 30-day data retention, and has not been run against the live API.
The `ant` CLI:
https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

### What you can type

| Input | Result |
|---|---|
| A shipment in plain English | Runs the pipeline |
| "What can you do?", "Hello" | A fixed reply describing the system |
| An unrelated question | Politely declined |

The mock accounts are `ACME` ($100,000 credit) and `SMALLCO` ($20,000); any other name has
no credit. The mock covers AE, CN, DE, FR, GB, IN, JP, NL, SG and US.

## Layout

| Path | Contents |
|---|---|
| `freight/` | state and reducers, parser, model-driven agents, routing, graph, MCP client and server, artifact store |
| `demo.py`, `ui.py` | command-line and web front ends |
| `tests/` | tests that need no key or network |
| `evals/` | live extraction evaluation (billed) |
| `docs/` | design, requirements, model selection, process |

## Limitations

This is a case study, not a production system. Customers and reviewers are not
authenticated, sanctions matching is not fuzzy, quotes do not expire and dangerous-goods rules
are minimal. The [full list](docs/design.md#10-known-limitations) is in the design.

## Documents

- [Technical design](docs/design.md): state schema, topology, routing, memory lifecycle
- [Requirements](docs/requirements.md)
- [Model selection](docs/model-selection.md)
- [Development process](docs/process.md)
