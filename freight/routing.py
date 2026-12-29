"""Conditional edges. Pure functions of state, so they can be unit tested."""
from .state import AgentState, Route


def after_router(state: AgentState) -> str:
    if state.get("status") == "ANSWERED":
        return "end"                     # not a freight request: nothing to do
    return "sanctions" if state.get("shipment") else "human"


def after_sanctions(state: AgentState) -> str:
    status = state["screening"]["status"]
    if status == "DENIED":
        return "blocked"                 # terminal: no human can override
    return "fanout" if status == "CLEAR" else "human"


def after_auditor(state: AgentState) -> Route:
    return state["route"]


def after_dispatch(state: AgentState) -> str:
    # no status means the final screening held the booking
    return "end" if state.get("status") else "human"


def after_human(state: AgentState) -> str:
    decision = state.get("human_decision")
    if not decision:
        return "human"                   # refused input: ask again
    return {"terminate": "end", "approve_override": "dispatch",
            "reroute": "sanctions", "clear_match": "sanctions",
            "retry_extraction": "router"}[decision["action"]]
