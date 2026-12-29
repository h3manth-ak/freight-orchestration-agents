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
    assert "PAUSED" in capsys.readouterr().out
    main(["resume", "approve_override"], database)   # new saver and graph
    assert "status: DISPATCHED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["resume", "terminate"], database)
