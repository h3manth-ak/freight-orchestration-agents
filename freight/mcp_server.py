"""Mock MCP server: sanctions, freight routing, customs. All data is invented.

Run over stdio with:  python -m freight.mcp_server
"""
import unicodedata
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("freight-tools")

DENIED = {"volkov arms trading"}
REVIEW = {"orion global holdings"}
FAULTS: dict[str, int] = {}   # tool name -> number of malformed replies to emit
COUNTRIES = {"AE", "CN", "DE", "FR", "GB", "IN", "JP", "NL", "SG", "US"}  # mock coverage


def _check_countries(*codes: str) -> None:
    unknown = [c for c in codes if c not in COUNTRIES]
    if unknown:
        raise ToolError(f"unsupported country code: {', '.join(unknown)}")


def _fold(name: str) -> str:
    """Comparable form of a name: no accents, invisible characters or case."""
    return "".join(c for c in unicodedata.normalize("NFKD", name)
                   if unicodedata.category(c) not in ("Mn", "Me", "Cf")).casefold()


def _verdict(name: str) -> str:
    folded = _fold(name)
    if folded in DENIED:
        return "DENIED"
    # The lists are plain ASCII. Anything else (a Cyrillic look-alike, a blank or
    # control character) cannot be compared with them, so a person has to.
    comparable = folded.isascii() and folded.isprintable()
    return "CLEAR" if comparable and folded not in REVIEW else "REVIEW"


def _faulty(tool: str) -> bool:
    if FAULTS.get(tool, 0) > 0:
        FAULTS[tool] -= 1
        return True
    return False


@server.tool()
def screen_entities(names: list[str]) -> dict[str, Any]:
    """Screen parties against (mock) global watchlists."""
    if _faulty("screen_entities"):
        return {"unexpected": "shape"}
    results = [{"name": n, "verdict": _verdict(n),
                "lists_checked": ["MOCK-SDN", "MOCK-EU", "MOCK-UN"]} for n in names]
    return {"results": results}


@server.tool()
def find_routes(origin: str, destination: str, weight_kg: int, hazmat: bool) -> dict[str, Any]:
    """Find transit lanes between two countries."""
    _check_countries(origin, destination)
    if _faulty("find_routes"):
        return {"lanes": "schema drift: expected a list"}
    lanes = [
        {"lane_id": "AIR-1", "mode": "air", "cost_usd": 61000, "transit_days": 4,
         "accepts_dg": False},
        {"lane_id": "SEA-7", "mode": "sea", "cost_usd": 38500, "transit_days": 19,
         "accepts_dg": True},
        {"lane_id": "RAIL-3", "mode": "rail", "cost_usd": 40100, "transit_days": 24,
         "accepts_dg": True},
    ]
    for lane in lanes:   # bulky telemetry that must never reach graph state
        lane["telemetry"] = [{"waypoint": i, "note": "x" * 80} for i in range(200)]
    return {"lanes": lanes}


@server.tool()
def assess_customs(origin: str, destination: str, cargo_value_usd: int,
                   hazmat_un_number: str | None = None) -> dict[str, Any]:
    """Calculate duties and dangerous-goods requirements."""
    _check_countries(origin, destination)
    if _faulty("assess_customs"):
        return {"duty": "n/a"}
    hazmat = hazmat_un_number is not None
    return {
        "duty_usd": cargo_value_usd * 52 // 1000,
        "hazmat_surcharge_usd": 3500 if hazmat else 0,
        "documents": ["commercial_invoice", "packing_list"]
        + (["dangerous_goods_declaration", "safety_data_sheet"] if hazmat else []),
        "tariff_schedule": [{"hs_line": i, "text": "y" * 100} for i in range(300)],
    }


if __name__ == "__main__":
    server.run()
