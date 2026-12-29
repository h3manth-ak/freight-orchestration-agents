"""MCP call boundary: call, validate, offload raw payload, return a projection."""
import asyncio
from typing import Literal, TypeVar

from mcp import Client
from pydantic import BaseModel, Field, ValidationError

from . import artifacts
from .mcp_server import server

# In-memory MCP session by default. Point this at a URL or StdioServerParameters
# to use a real server; nothing else changes.
TARGET = server


class ToolFailure(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail[:200]


class ScreenHit(BaseModel):
    name: str
    verdict: Literal["CLEAR", "REVIEW", "DENIED"]


class ScreenResult(BaseModel):
    results: list[ScreenHit] = Field(min_length=1)


class Lane(BaseModel):
    lane_id: str
    mode: str
    cost_usd: int = Field(gt=0)
    transit_days: int = Field(gt=0)


class Routes(BaseModel):
    lanes: list[Lane]


class Customs(BaseModel):
    duty_usd: int = Field(ge=0)
    hazmat_surcharge_usd: int = Field(ge=0)
    documents: list[str]


T = TypeVar("T", bound=BaseModel)


async def _call(tool: str, args: dict):
    async with Client(TARGET, read_timeout_seconds=30) as client:
        return await client.call_tool(tool, args)


def call_tool(tool: str, args: dict, schema: type[T]) -> tuple[T, str]:
    """Return (validated projection, artifact ref). Unknown fields are dropped."""
    try:
        result = asyncio.run(_call(tool, args))
    except Exception as exc:  # transport boundary: every failure becomes typed
        raise ToolFailure("MCP_TRANSPORT", repr(exc)) from exc
    if result.is_error or result.structured_content is None:
        raise ToolFailure("MCP_TOOL_ERROR", str(result.content))
    try:
        ref = artifacts.put(result.structured_content)
    except OSError as exc:
        raise ToolFailure("ARTIFACT_STORE", repr(exc)) from exc
    try:
        return schema.model_validate(result.structured_content), ref
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
        raise ToolFailure("MCP_SCHEMA_MISMATCH", f"invalid fields: {fields} ({ref})") from exc


def screen_parties(names: list[str]) -> tuple[ScreenResult, str]:
    """Screening fails closed: every requested party needs exactly one verdict."""
    result, ref = call_tool("screen_entities", {"names": names}, ScreenResult)
    if sorted(h.name for h in result.results) != sorted(names):
        raise ToolFailure("MCP_SCHEMA_MISMATCH", f"{ref}: not every party was screened")
    return result, ref
