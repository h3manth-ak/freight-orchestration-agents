# Freight orchestration agents

A multi-agent system for cross-border freight orchestration, built with LangGraph and
the Model Context Protocol (MCP).

**Status:** the pipeline runs end to end against mock tools and data.

## Run it

```bash
pip install -r requirements.txt
pytest -q
python demo.py start                      # over-budget hazmat shipment, pauses
python demo.py resume approve_override <quote_hash>   # new process, resumes from SQLite
```

- [Requirements](docs/requirements.md)
- [Development process](docs/process.md)
