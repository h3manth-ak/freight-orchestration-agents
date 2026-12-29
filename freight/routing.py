"""Conditional edges. Pure functions of state, so they can be unit tested."""
from .state import AgentState, Route


def after_router(state: AgentState) -> str:
    return "sanctions" if state.get("shipment") else "human"


def after_sanctions(state: AgentState) -> str:
    status = state["screening"]["status"]
    if status == "DENIED":
        return "blocked"                 # terminal: no human can override
    return "fanout" if status == "CLEAR" else "human"


def after_auditor(state: AgentState) -> Route:
    return state["route"]
