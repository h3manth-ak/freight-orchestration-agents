"""Graph nodes. Money and compliance decisions are plain code, never LLM output."""
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from .parser import Extractor
from .state import AgentState, Shipment

MAX_REQUEST = 4000   # characters; longer input is refused before any model sees it


def say(text: str) -> list:
    return [AIMessage(content=text)]


def violation(code: str, detail: str, waivable: bool = False) -> dict:
    return {"code": code, "detail": detail[:200], "waivable": waivable}


# ---- Node 1 ----------------------------------------------------------------
def make_router(extract: Extractor):
    def reject(code: str, detail: str) -> dict:
        return {"shipment": None, "raw_request": "",
                "violations": [violation(code, detail)],
                "messages": say(f"Cannot parse request: {detail[:200]}")}

    def input_router(state: AgentState) -> dict:
        text = state.get("raw_request") or ""
        if not text.strip() or len(text) > MAX_REQUEST:
            return reject("INVALID_REQUEST", f"empty or over {MAX_REQUEST} characters")
        try:
            shipment = Shipment.model_validate(extract(text))
        except ValidationError as exc:
            fields = ", ".join(".".join(map(str, e["loc"])) or "request" for e in exc.errors())
            return reject("INCOMPLETE_REQUEST", f"missing/invalid: {fields}")
        except Exception as exc:   # model or parser boundary: fail to a human
            return reject("EXTRACTION_FAILED", f"{type(exc).__name__}: {exc}")
        return {"shipment": shipment.model_dump(), "raw_request": "", "violations": [],
                "messages": say(f"Parsed {shipment.origin}->{shipment.destination}")}

    return input_router
