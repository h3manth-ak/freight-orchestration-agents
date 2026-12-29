from langgraph.graph import END, START, StateGraph

from . import nodes, routing
from .parser import Extractor, rule_extractor
from .state import AgentState


def build_graph(checkpointer=None, extract: Extractor = rule_extractor):
    g = StateGraph(AgentState)
    g.add_node("router", nodes.make_router(extract))     # Node 1
    g.add_node("sanctions", nodes.sanctions_agent)       # Node 2
    g.add_node("fanout", nodes.fanout)
    g.add_node("logistics_3a", nodes.logistics_agent)    # Node 3A
    g.add_node("compliance_3b", nodes.compliance_agent)  # Node 3B
    g.add_node("auditor", nodes.financial_auditor)       # Node 4

    # "human" and "dispatch" paths end the run until Node 5 exists.
    g.add_edge(START, "router")
    g.add_conditional_edges("router", routing.after_router,
                            {"sanctions": "sanctions", "human": END})
    g.add_conditional_edges("sanctions", routing.after_sanctions,
                            {"fanout": "fanout", "human": END, "blocked": END})
    g.add_edge("fanout", "logistics_3a")
    g.add_edge("fanout", "compliance_3b")
    g.add_edge(["logistics_3a", "compliance_3b"], "auditor")   # barrier: waits for both
    # A retry re-enters at fanout: the barrier needs both parents to run again,
    # and the branch that already succeeded returns without calling its tool.
    g.add_conditional_edges("auditor", routing.after_auditor, {
        "dispatch_approved": END,
        "trigger_mcp_schema_retry": "fanout",
        "interrupt_for_human_override": END})
    return g.compile(checkpointer=checkpointer)
