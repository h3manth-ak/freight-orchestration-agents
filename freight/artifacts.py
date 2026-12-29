"""Content-addressed store for raw MCP payloads. State keeps only the ref."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


# fixed to the project, so the booking ledger does not depend on where you start from
DEFAULT_DIR = Path(__file__).resolve().parent.parent / ".artifacts"


def root() -> Path:
    path = Path(os.environ.get("ARTIFACT_DIR") or DEFAULT_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path(ref: str) -> Path:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", ref):
        raise ValueError(f"not an artifact ref: {ref[:80]!r}")
    return root() / ref.split(":")[1]


def put(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True).encode()
    ref = "sha256:" + hashlib.sha256(blob).hexdigest()
    # write then rename, so a reader never sees a half-written file
    handle, temp = tempfile.mkstemp(dir=root())
    with os.fdopen(handle, "wb") as file:
        file.write(blob)
    os.replace(temp, _path(ref))
    return ref


def get(ref: str) -> dict:
    blob = _path(ref).read_bytes()
    if hashlib.sha256(blob).hexdigest() != ref.split(":")[1]:
        raise ValueError(f"artifact {ref} failed integrity check")
    return json.loads(blob)
