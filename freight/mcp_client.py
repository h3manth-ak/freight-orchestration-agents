"""MCP call boundary: call, validate, offload raw payload, return a projection."""
import asyncio
import logging
import time
from typing import Annotated, Literal, TypeVar

from mcp import Client
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import artifacts
from .mcp_server import server

log = logging.getLogger("freight.mcp")

# In-memory MCP session by default. Point this at a URL or StdioServerParameters
# to use a real server; nothing else changes.
TARGET = server


class ToolFailure(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail[:200]


class Reply(BaseModel):
    """No type coercion: false or "5" is not an amount. Extra fields are dropped."""
    model_config = ConfigDict(strict=True)


class ScreenHit(Reply):
    name: str = Field(max_length=200)
    verdict: Literal["CLEAR", "REVIEW", "DENIED"]


class ScreenResult(Reply):
    results: list[ScreenHit] = Field(min_length=1, max_length=20)


class Lane(Reply):
    lane_id: str = Field(max_length=40)
    mode: str = Field(max_length=20)
    cost_usd: int = Field(gt=0)
    transit_days: int = Field(gt=0)
    accepts_dg: bool   # required: silence does not mean dangerous goods are allowed


class Routes(Reply):
    lanes: list[Lane] = Field(max_length=50)


class Customs(Reply):
    duty_usd: int = Field(ge=0)
    hazmat_surcharge_usd: int = Field(ge=0)
    documents: list[Annotated[str, Field(max_length=80)]] = Field(max_length=30)


T = TypeVar("T", bound=BaseModel)


async def _call(tool: str, args: dict):
    # Our Pydantic models are the only validator, so drift is reported as drift.
    async with Client(TARGET, read_timeout_seconds=30,
                      validate_tool_results=False) as client:
        return await client.call_tool(tool, args)


def _checked_call(tool: str, args: dict, schema: type[T]) -> tuple[T, str]:
    """Unknown fields are dropped."""
    try:
        result = asyncio.run(_call(tool, args))
    except Exception as exc:  # transport boundary: every failure becomes typed
        raise ToolFailure("MCP_TRANSPORT", repr(exc)) from exc
    text = " ".join(getattr(c, "text", "") for c in result.content)
    if result.is_error:   # treated as permanent: the graph does not retry it
        raise ToolFailure("MCP_TOOL_ERROR", text)
    if result.structured_content is None:
        raise ToolFailure("MCP_SCHEMA_MISMATCH", f"no structured content: {text}")
    try:
        ref = artifacts.put(result.structured_content)
    except OSError as exc:
        raise ToolFailure("ARTIFACT_STORE", repr(exc)) from exc
    try:
        return schema.model_validate(result.structured_content), ref
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
        raise ToolFailure("MCP_SCHEMA_MISMATCH", f"{ref} invalid fields: {fields}") from exc


def call_tool(tool: str, args: dict, schema: type[T]) -> tuple[T, str]:
    """Return (validated projection, artifact ref), logging the call."""
    started = time.perf_counter()
    log.info("call %s", tool, extra={"mcp": {"tool": tool, "args": args}})
    try:
        reply, ref = _checked_call(tool, args, schema)
    except ToolFailure as exc:
        log.warning("%s failed: %s", tool, exc.code, extra={"mcp": {
            "tool": tool, "code": exc.code, "detail": exc.detail}})
        raise
    log.info("%s ok in %.0f ms", tool, (time.perf_counter() - started) * 1000,
             extra={"mcp": {"tool": tool, "ref": ref}})
    return reply, ref


def screen_parties(names: list[str]) -> tuple[ScreenResult, str]:
    """Screening fails closed: every requested party needs exactly one verdict."""
    result, ref = call_tool("screen_entities", {"names": names}, ScreenResult)
    if sorted(h.name for h in result.results) != sorted(names):
        raise ToolFailure("MCP_SCHEMA_MISMATCH", f"{ref}: not every party was screened")
    return result, ref
