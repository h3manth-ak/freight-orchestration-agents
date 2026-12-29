"""Content-addressed store for raw MCP payloads. State keeps only the ref."""
import hashlib
import json
import os
from pathlib import Path


def root() -> Path:
    path = Path(os.environ.get("ARTIFACT_DIR", ".artifacts"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def put(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True).encode()
    ref = "sha256:" + hashlib.sha256(blob).hexdigest()
    (root() / ref.split(":")[1]).write_bytes(blob)
    return ref


def get(ref: str) -> dict:
    blob = (root() / ref.split(":")[1]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != ref.split(":")[1]:
        raise ValueError(f"artifact {ref} failed integrity check")
    return json.loads(blob)
