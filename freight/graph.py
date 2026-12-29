from langgraph.graph import END, START, StateGraph

from . import nodes, routing
from .agents import LaneAdvisor, Synthesizer
from .parser import Extractor, rule_extractor
from .state import AgentState


def build_graph(checkpointer=None, extract: Extractor = rule_extractor,
                advise: LaneAdvisor | None = None, synthesize: Synthesizer | None = None):
    """A checkpointer is required for any run that may pause for a human.

    Without `advise` and `synthesize`, 3A and 4 use rules alone.
    """
    g = StateGraph(AgentState)
    g.add_node("router", nodes.make_router(extract))     # Node 1
    g.add_node("sanctions", nodes.sanctions_agent)       # Node 2
    g.add_node("fanout", nodes.fanout)
    g.add_node("logistics_3a", nodes.make_logistics(advise))   # Node 3A
    g.add_node("compliance_3b", nodes.compliance_agent)  # Node 3B
    g.add_node("auditor", nodes.make_auditor(synthesize))      # Node 4
    g.add_node("human", nodes.human_override)            # Node 5
    g.add_node("dispatch", nodes.dispatch)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", routing.after_router,
                            {"sanctions": "sanctions", "human": "human", "end": END})
    g.add_conditional_edges("sanctions", routing.after_sanctions,
                            {"fanout": "fanout", "human": "human", "blocked": END})
    g.add_edge("fanout", "logistics_3a")
    g.add_edge("fanout", "compliance_3b")
    g.add_edge(["logistics_3a", "compliance_3b"], "auditor")   # barrier: waits for both
    # A retry re-enters at fanout: the barrier needs both parents to run again,
    # and the branch that already succeeded returns without calling its tool.
    g.add_conditional_edges("auditor", routing.after_auditor, {
        "dispatch_approved": "dispatch",
        "trigger_mcp_schema_retry": "fanout",
        "interrupt_for_human_override": "human"})
    g.add_conditional_edges("human", routing.after_human,
                            {"human": "human", "sanctions": "sanctions", "router": "router",
                             "dispatch": "dispatch", "end": END})
    g.add_conditional_edges("dispatch", routing.after_dispatch,
                            {"human": "human", "end": END})
    return g.compile(checkpointer=checkpointer)
