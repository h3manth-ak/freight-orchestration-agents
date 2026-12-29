# Freight orchestration agents

A multi-agent system for cross-border freight orchestration, built with LangGraph and
the Model Context Protocol (MCP).

**Status:** the pipeline runs end to end against mock tools and data. The default parser reads
`key: value;` requests offline; Claude can be used for free-form text.

## Run it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
pytest -q
python demo.py start                      # over-budget hazmat shipment, pauses
python demo.py resume approve_override <quote_hash>   # new process, resumes from SQLite
```

### Free-form requests with Claude

```bash
ant auth login   # or set ANTHROPIC_API_KEY (environment or .env)
python demo.py start --claude
```

The `ant` CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart.
Calls are billed to your account. The default model, `claude-opus-5-6`, needs 30-day
data retention. `FREIGHT_MODEL` can select another Claude model that supports `effort`
and server-side fallbacks, such as `claude-sonnet-5-6`.

- [Technical design](docs/design.md): state schema, topology, routing, memory lifecycle
- [Requirements](docs/requirements.md)
- [Development process](docs/process.md)
