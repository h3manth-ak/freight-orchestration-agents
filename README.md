# Freight orchestration agents

A multi-agent system for cross-border freight orchestration, built with LangGraph and
the Model Context Protocol (MCP).

**Status:** the pipeline runs end to end against mock tools and data. No real model has
been connected; the default parser reads `key: value;` requests.

## Run it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
pytest -q
python demo.py start                      # over-budget hazmat shipment, pauses
python demo.py resume approve_override <quote_hash>   # new process, resumes from SQLite
```

- [Technical design](docs/design.md): state schema, topology, routing, memory lifecycle
- [Requirements](docs/requirements.md)
- [Development process](docs/process.md)
