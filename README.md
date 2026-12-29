# Freight orchestration agents

A multi-agent system for cross-border freight orchestration, built with LangGraph and
the Model Context Protocol (MCP).

**Status:** the pipeline runs end to end against mock tools and data. The default parser reads
`key: value;` requests offline. **Natural-language requests need `--openai` or `--claude`.**

## Run it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
pytest -q
python demo.py start                      # over-budget hazmat shipment, pauses
python demo.py resume approve_override <quote_hash>   # new process, resumes from SQLite
# or, after another `start`, replan with a higher budget:
python demo.py resume reroute budget_usd=50000
```

### Free-form requests with a model

```bash
python demo.py start --openai    # OPENAI_API_KEY in the environment or .env
python demo.py start --claude    # ant auth login, or set ANTHROPIC_API_KEY
```

Calls are billed to your account. OpenAI uses `gpt-6-luna`
([why](docs/model-selection.md)). The Claude path uses `claude-opus-5-6`, needs 30-day
data retention, and has not been run against the live API. The `ant` CLI:
https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

- [Technical design](docs/design.md): state schema, topology, routing, memory lifecycle
- [Requirements](docs/requirements.md)
- [Development process](docs/process.md)
