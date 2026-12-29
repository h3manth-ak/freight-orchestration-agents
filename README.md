# Freight orchestration agents

A multi-agent system for cross-border freight orchestration, built with LangGraph and
the Model Context Protocol (MCP).

**Status:** the pipeline runs end to end against mock tools and data. A model reads the
natural-language request; code makes every decision.

## Run it

Tested with Python 3.13. The demo needs `OPENAI_API_KEY` in the environment or in `.env`.

```bash
pip install -r requirements.txt
pytest -q                                  # no key needed
python demo.py start                       # over-budget hazmat shipment, pauses
python demo.py resume approve_override <quote_hash>   # new process, resumes from SQLite
# or, after another `start`, replan with a higher budget:
python demo.py resume reroute budget_usd=50000
```

For a web view of each node, MCP call, log line and state change, where you can type your
own request or question:

```bash
streamlit run ui.py
```

Type your own request, or ask what the system can do:

```bash
python demo.py start "What can you do?"
```

The demo's accounts are `ACME` ($100,000 credit) and `SMALLCO` ($20,000); any other name has
no credit. The mock covers AE, CN, DE, FR, GB, IN, JP, NL, SG and US.

Other ways to read the request:

```bash
python demo.py start --claude     # ant auth login, or set ANTHROPIC_API_KEY
python demo.py start --offline    # no key: a structured `key: value;` request
```

Calls are billed to your account. OpenAI uses `gpt-6-luna`
([why](docs/model-selection.md)). The Claude path uses `claude-opus-5-6`, needs 30-day
data retention, and has not been run against the live API. The `ant` CLI:
https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

- [Technical design](docs/design.md): state schema, topology, routing, memory lifecycle
- [Requirements](docs/requirements.md)
- [Development process](docs/process.md)
