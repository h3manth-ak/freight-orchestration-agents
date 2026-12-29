import pytest

from freight import artifacts


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))


def test_round_trip_is_content_addressed():
    ref = artifacts.put({"b": 2, "a": 1})
    assert ref == artifacts.put({"a": 1, "b": 2}) and ref.startswith("sha256:")
    assert artifacts.get(ref) == {"a": 1, "b": 2}


def test_tampering_is_detected():
    ref = artifacts.put({"a": 1})
    (artifacts.root() / ref.split(":")[1]).write_text('{"a": 2}')
    with pytest.raises(ValueError):
        artifacts.get(ref)


@pytest.mark.parametrize("ref", ["abc", "sha256:../../etc/passwd", "sha256:" + "A" * 64])
def test_malformed_refs_are_refused(ref):
    with pytest.raises(ValueError):
        artifacts.get(ref)


def test_default_directory_does_not_depend_on_the_working_directory():
    assert artifacts.DEFAULT_DIR.is_absolute()
    assert (artifacts.DEFAULT_DIR.parent / "freight").is_dir()
