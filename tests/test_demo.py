import re

import pytest

from demo import main
from freight import mcp_server


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    mcp_server.FAULTS.clear()


def test_pause_survives_a_new_connection(tmp_path, capsys):
    database = str(tmp_path / "c.sqlite")
    main(["start"], database)
    quote = re.search(r'"quote_hash": "(\w+)"', capsys.readouterr().out).group(1)
    main(["resume", "approve_override", "stale"], database)
    assert "PAUSED" in capsys.readouterr().out
    main(["resume", "approve_override", quote], database)   # new saver and graph
    assert "status: DISPATCHED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["resume", "terminate"], database)
