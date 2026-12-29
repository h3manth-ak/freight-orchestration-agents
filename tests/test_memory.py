"""NFR-3: tool replies are large, checkpointed state must stay small."""
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from demo import REQUEST
from freight import artifacts, mcp_server
from freight.graph import build_graph


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    mcp_server.FAULTS.clear()


def test_raw_payloads_stay_out_of_state():
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke({"raw_request": REQUEST}, config)
    state = graph.get_state(config).values
    size = len(json.dumps(state, default=str))
    raw = sum(len(json.dumps(artifacts.get(state[k]["ref"])))
              for k in ("screening", "logistics", "compliance"))
    print(f"state={size} raw={raw}")
    assert size < 6_000 and raw > 80_000
    assert "telemetry" not in str(state) and "tariff_schedule" not in str(state)
