import pytest


@pytest.fixture(autouse=True)
def private_artifacts(tmp_path, monkeypatch):
    """No test may read or write the project's own artifacts and bookings."""
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
