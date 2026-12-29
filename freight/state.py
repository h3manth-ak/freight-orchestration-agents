"""AgentState: the only data that is checkpointed between nodes."""
import re
import unicodedata
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

MAX_MESSAGES = 12   # rolling window of conversational context
MAX_ERRORS = 10     # rolling window of error history
MAX_DETAIL = 200    # characters kept per error
MAX_RETRIES = 3     # per MCP-backed node
MAX_REROUTES = 2    # human-initiated replans per request
MAX_OUTAGE_RETRIES = 3       # replans after a screening outage, counted separately
MAX_EXTRACTION_RETRIES = 3   # re-reads after a model failure
RESET = "__reset__"
# characters that render as nothing but are not in category Cf
BLANK = re.compile("[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u3164"
                   "\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef]")


def visible(text: str) -> str:
    """NFKC form without invisible characters."""
    text = BLANK.sub("", unicodedata.normalize("NFKC", text))
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


# ---- reducers -------------------------------------------------------------
def bounded_messages(old: list, new: list) -> list:
    """add_messages semantics (id-based upsert/delete), then keep a window."""
    return add_messages(old, new)[-MAX_MESSAGES:]


def bounded_errors(old: list, new: list) -> list:
    capped = [{**e, "detail": e["detail"][:MAX_DETAIL]} for e in new]
    return (old + capped)[-MAX_ERRORS:]


def add_counts(old: dict, new: dict) -> dict:
    """Adds increments, so parallel branches can write in the same superstep.

    An update containing RESET clears every counter, so only a node that runs
    alone may send it.
    """
    if RESET in new:
        return {}
    return {k: old.get(k, 0) + new.get(k, 0) for k in old.keys() | new.keys()}


# ---- structured payloads --------------------------------------------------
class Shipment(BaseModel):
    """Node 1 output. Whatever produces it (LLM or rules), it must validate."""
    # forbid: a mistyped "hazmat_un" must fail, not ship as non-hazardous cargo.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_id: str = Field(min_length=1, max_length=200)
    shipper: str = Field(min_length=1, max_length=200)
    consignee: str = Field(min_length=1, max_length=200)
    # notify parties, agents, "care of": everyone named must be screened
    other_parties: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(
        default_factory=list, max_length=10)
    origin: str = Field(pattern=r"^[A-Z]{2}$")
    destination: str = Field(pattern=r"^[A-Z]{2}$")
    cargo: str = Field(min_length=1, max_length=200)
    weight_kg: int = Field(gt=0, le=100_000_000)
    cargo_value_usd: int = Field(gt=0, le=10_000_000_000)
    budget_usd: int = Field(gt=0, le=10_000_000_000)
    deadline_days: int = Field(gt=0, le=3650)
    hazmat_un_number: str | None = Field(default=None, pattern=r"^UN[0-9]{4}$")

    @field_validator("customer_id", "shipper", "consignee", "other_parties", mode="before")
    @classmethod
    def normalise_names(cls, value):
        """Stops doubled spaces or invisible characters dodging a watchlist.

        Look-alike letters are left as written: screening sends them to a human.
        """
        def clean(name):
            if not isinstance(name, str):
                return name
            return " ".join(visible(name).split())

        return [clean(v) for v in value] if isinstance(value, list) else clean(value)

    @field_validator("destination")
    @classmethod
    def crosses_a_border(cls, value, info: ValidationInfo):
        if value == info.data.get("origin"):
            raise ValueError("origin and destination are the same country")
        return value

    @field_validator("weight_kg", "cargo_value_usd", "budget_usd", "deadline_days",
                     mode="before")
    @classmethod
    def not_a_boolean(cls, value):
        if isinstance(value, bool):   # True would otherwise become 1
            raise ValueError("expected a number, not a boolean")
        return value


class ErrorRecord(TypedDict):
    node: str
    code: str
    detail: str   # truncated; never a raw payload or stack trace
    attempt: int


class Violation(TypedDict):
    code: str
    detail: str
    waivable: bool   # may a human approve past it?


Route = Literal["dispatch_approved", "trigger_mcp_schema_retry", "interrupt_for_human_override"]


class AgentState(TypedDict, total=False):
    # conversation
    messages: Annotated[list[AnyMessage], bounded_messages]
    raw_request: str                  # cleared by Node 1 once parsed
    # Node 1
    declared_un: list[str]            # every UN number in the full request text
    hazmat_required: bool             # hazardous, but not yet identified
    request_id: str                   # tells a repeat order from a replay
    shipment: dict | None             # Shipment.model_dump()
    # Node 2
    screening: dict | None            # {"status", "hits", "ref"}
    # Nodes 3A / 3B: one writer each, so no reducer is needed
    logistics: dict | None            # compact projection + artifact ref
    compliance: dict | None
    # Node 4
    violations: list[Violation]
    total_cost_usd: int | None
    quote_hash: str | None            # binds an approval to exact figures
    route: Route | None
    briefing: dict | None             # a model's advice to the reviewer, never acted on
    # control
    retry_counts: Annotated[dict[str, int], add_counts]
    errors: Annotated[list[ErrorRecord], bounded_errors]
    reroute_count: int
    outage_retries: int
    extraction_retries: int
    allowed_modes: list[str]
    # Node 5 / terminal
    human_decision: dict | None       # last accepted decision
    refusal: dict | None              # why the last decision was not accepted
    decisions: list[dict]             # every accepted decision, with what it changed
    cleared_parties: list[str]        # possible matches a reviewer cleared
    status: str                       # DISPATCHED | TERMINATED | BLOCKED_SANCTIONS | ANSWERED
    dispatch_id: str | None
