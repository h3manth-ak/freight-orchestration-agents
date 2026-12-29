"""Web view of one freight request: each node, tool call, log line and state change.

    streamlit run ui.py

Type a shipment or a question, or keep the sample. A model reads free text when
OPENAI_API_KEY is set; otherwise the offline parser is selected.

It keeps its own checkpoints and mock ledger under .artifacts/ui.
"""
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import demo
from freight import artifacts, mcp_server, wording
from freight.graph import build_graph
from freight.nodes import CREDIT, MODES, available_credit, itemised_quote
from freight.parser import rule_extractor

UI_DIR = Path(os.environ.get("FREIGHT_UI_DIR") or demo.HERE / ".artifacts" / "ui")
OFFLINE = "Offline parser (no key)"
EXTRACTORS = {"OpenAI (billed)": "--openai", "Claude (billed)": "--claude", OFFLINE: None}
BASE = demo.REQUEST
SAMPLES = {
    "Over budget, hazardous (pauses)": BASE,
    "Within budget (dispatches)": BASE.replace("45000", "50000"),
    "Denied party (blocked)": BASE.replace("Rhine Coatings", "Volkov Arms Trading"),
    "Possible match (review)": BASE.replace("Rhine Coatings", "Orion Global Holdings"),
}
FREE_SAMPLES = {
    "Over budget, hazardous (pauses)": demo.FREE_REQUEST,
    "Within budget (dispatches)": demo.FREE_REQUEST.replace("$45,000", "$50,000"),
    "Denied party (blocked)": demo.FREE_REQUEST.replace("Rhine Coatings",
                                                        "Volkov Arms Trading"),
    "What can you do?": "What can you do?",
    "Unrelated question": "Who is the president of America?",
}
NODES = {"router": "1. Input router", "sanctions": "2. Sanctions screening",
         "fanout": "Fan-out", "logistics_3a": "3A. Logistics",
         "compliance_3b": "3B. Compliance", "auditor": "4. Financial auditor",
         "human": "5. Human decision", "dispatch": "Dispatch"}
EDGES = [("router", "sanctions"), ("router", "human"), ("sanctions", "fanout"),
         ("sanctions", "human"), ("fanout", "logistics_3a"), ("fanout", "compliance_3b"),
         ("logistics_3a", "auditor"), ("compliance_3b", "auditor"), ("auditor", "dispatch"),
         ("auditor", "fanout"), ("auditor", "human"), ("human", "sanctions"),
         ("human", "dispatch"), ("human", "router"), ("dispatch", "human")]


class Capture(logging.Handler):
    def __init__(self, lines: list):
        super().__init__()
        self.lines = lines

    def emit(self, record):
        self.lines.append({"time": time.strftime("%H:%M:%S", time.localtime(record.created)),
                           "level": record.levelname, "logger": record.name,
                           "message": record.getMessage(), **getattr(record, "mcp", {})})


def make_extractor(flag):
    if not flag:
        return rule_extractor
    factory, key, _ = demo.MODELS[flag]
    demo.load_model_key(key)
    return factory()


def make_agents(flag):
    """The logistics and synthesizer agents; rules alone when offline."""
    return demo.MODELS[flag][2]() if flag else (None, None)


@st.cache_resource
def run_lock():
    """Shared by every browser tab: the log capture and injected fault are process-wide."""
    return threading.Lock()


def run(payload, flag, fault=False):
    with run_lock():
        stream(payload, flag, fault)


def stream(payload, flag, fault):
    """Stream the graph, recording what every node wrote."""
    st.session_state.failure = None
    trace, logs = st.session_state.trace, st.session_state.logs
    handler, root = Capture(logs), logging.getLogger("freight")
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        graph = build_graph(saver(), make_extractor(flag), *make_agents(flag))
        if fault:
            mcp_server.FAULTS["find_routes"] = 1
        last = time.perf_counter()
        with st.status("Running the graph...") as status:
            for chunk in graph.stream(payload, config(), stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        logging.getLogger("freight.ui").info("paused for a human decision")
                        continue
                    now = time.perf_counter()
                    trace.append({"node": node, "ms": round((now - last) * 1000),
                                  "update": plain(update or {})})
                    last = now
                    logging.getLogger("freight.ui").info("node %s finished", node)
                    status.write(NODES.get(node, node))
    except Exception as exc:   # show it on the page; the checkpoint is still there
        st.session_state.failure = f"{type(exc).__name__}: {exc}"
    finally:
        mcp_server.FAULTS.clear()
        root.removeHandler(handler)
        root.setLevel(level)


def md(text) -> str:
    """Show request-derived text literally: no links, images or maths."""
    escaped = re.sub(r"([\\`*_\[\]()!<>#$|~])", r"\\\1", str(text))
    # bare addresses are linked after escaping, so a zero-width space breaks them up
    return re.sub(r"(?i)(?<=:)(?=//)|(?<=www)(?=\.)|(?<=@)", "\u200b", escaped)


def plain(value):
    """Messages and other objects, as JSON-safe values."""
    return json.loads(json.dumps(value, default=lambda o: getattr(o, "content", str(o))))


@st.cache_resource
def saver():
    UI_DIR.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(UI_DIR / "checkpoints.sqlite", check_same_thread=False))


def config():
    return {"configurable": {"thread_id": st.session_state.thread}}


def diagram(trace, paused):
    """Top to bottom, with the paths back dashed, so the labels stay readable."""
    seen = {step["node"] for step in trace}
    back = {("auditor", "fanout"), ("human", "sanctions"), ("human", "dispatch"),
            ("human", "router"), ("dispatch", "human")}
    lines = ["digraph {", "rankdir=TB; nodesep=0.3; ranksep=0.25;",
             'node [shape=box style="rounded,filled" fillcolor=white color=gray fontsize=13];',
             "edge [color=gray];"]
    for key, label in NODES.items():
        colour = "gold" if key == "human" and paused else "palegreen" if key in seen else "white"
        lines.append(f'{key} [label="{label}" fillcolor={colour}];')
    lines += [f"{a} -> {b}" + (" [style=dashed constraint=false];" if (a, b) in back else ";")
              for a, b in EDGES]
    return "\n".join(lines + ["}"])


def show_quote(quote):
    budget, total, over = st.columns(3)
    budget.metric("Budget", wording.money(quote["budget_usd"]))
    total.metric("Total cost", wording.money(quote["total_usd"]))
    over.metric("Over budget", wording.money(quote["over_budget_usd"]))
    st.dataframe([{"Cost": line["item"], "Amount": wording.money(line["usd"]),
                   "Worked out by": line["source"]} for line in quote["lines"]],
                 hide_index=True)
    st.write(md(wording.journey(quote)))
    st.write(md(f"Documents needed: {wording.documents(quote['documents'])}"))
    if quote.get("lane_reason"):
        st.write(md(f"Logistics agent: {quote['lane_reason']}"))
    with st.expander("Source references"):
        for line in quote["lines"]:
            st.caption(f"{line['item']}: {line['ref']}")


def decision_panel(pause, values, flag):
    st.subheader("Your decision is needed")
    for item in pause["violations"]:
        st.warning(md(wording.explain(item)))
    for item in pause["recent_errors"]:
        st.error(md(wording.trouble(item)))
    if pause.get("quote"):   # a pause saved by an older version has none
        show_quote(pause["quote"])
    brief = pause.get("briefing")
    if brief:
        st.caption("Advice written by a model. The figures and choices come from code.")
        st.write(md(brief["summary"]))
        for option in brief["options"]:
            st.write(f"- {md(option)}")
    key = f"{st.session_state.thread}-{len(st.session_state.trace)}"
    shipment = pause["shipment"]
    # nothing is preselected: a stray click must not cancel or approve an order
    action = st.radio("What should happen?", pause["allowed_actions"], index=None,
                      format_func=lambda a: wording.action_label(a, bool(shipment)),
                      horizontal=True, key="a" + key)
    if not action:
        return
    with st.form("decision" + key):
        reviewer = st.text_input("Your name or role", "ops-manager")
        decision = {"action": action}
        if action == "reroute":
            if shipment:
                for field in ("budget_usd", "deadline_days"):
                    new = st.number_input(wording.FIELDS[field].capitalize(), 1,
                                          value=shipment[field])
                    if new != shipment[field]:
                        decision.setdefault("updates", {})[field] = int(new)
            else:
                fields = st.text_area("Shipment fields (JSON)", "{}")
            decision["allowed_modes"] = st.multiselect(
                "Only these transport modes (empty means any)", MODES,
                values.get("allowed_modes") or [])
        elif action == "approve_override":
            decision["quote_hash"] = pause["quote_hash"]
            st.write(md(f"You are approving a total of {wording.money(pause['projected_usd'])}."))
        elif action == "clear_match":
            decision["clear_token"] = pause["clear_token"]
            decision["reason"] = st.text_input("Why is this a different party?")
        label = f"Confirm: {wording.action_label(action, bool(shipment))}"
        if st.form_submit_button(label, type="primary"):
            if action == "reroute" and not shipment:
                try:
                    decision["updates"] = json.loads(fields)
                except ValueError:
                    st.error("The shipment fields are not valid JSON")
                    return
            run(Command(resume={**decision, "reviewer": reviewer}), flag)
            st.rerun()


def outcome(values):
    """How a finished request ended, in words."""
    status = values.get("status")
    if status == "DISPATCHED":
        st.success(md(f"Booked: {values['dispatch_id']}"))
        quote = itemised_quote(values)
        if quote:
            show_quote(quote)
    elif status == "TERMINATED":
        st.info("The order was cancelled. Nothing was booked.")
    elif status == "BLOCKED_SANCTIONS":
        hits = ", ".join((values.get("screening") or {}).get("hits") or [])
        st.error(md(f"Blocked: {hits} is on a sanctions list. Nothing was booked, "
                    "and this cannot be overridden."))


def main():
    st.set_page_config(page_title="Freight orchestration", layout="wide")
    os.environ["ARTIFACT_DIR"] = str(UI_DIR)
    for name, empty in (("thread", None), ("trace", []), ("logs", []), ("failure", None)):
        st.session_state.setdefault(name, empty)

    with st.sidebar:
        demo.load_model_key("OPENAI_API_KEY")
        first = "OpenAI (billed)" if os.environ.get("OPENAI_API_KEY") else OFFLINE
        choice = st.selectbox("Who reads the request", list(EXTRACTORS),
                              index=list(EXTRACTORS).index(first))
        flag = EXTRACTORS[choice]
        fault = st.checkbox("Break one routing reply (shows the retry)", True)
        for account in CREDIT:
            st.metric(f"{account} credit left", f"${available_credit(account):,}")
        if st.button("Reset mock bookings"):
            shutil.rmtree(UI_DIR / "dispatch", ignore_errors=True)
            st.rerun()

    st.title("Cross-border freight orchestration")
    samples = FREE_SAMPLES if flag else SAMPLES
    sample = st.selectbox("Sample", list(samples))
    request = st.text_area("Your request or question (edit freely)", samples[sample],
                           height=110, key=f"request-{choice}-{sample}")
    if not flag:
        st.caption("The offline parser reads only `key: value;` text. Pick a model to type "
                   "plain English or ask a question.")
    if st.button("Run request", type="primary"):
        st.session_state.update(thread=uuid.uuid4().hex, trace=[], logs=[], failure=None,
                                flag=flag)   # later steps use the same models
        run({"raw_request": request}, flag, fault)
        st.rerun()
    if st.session_state.failure:
        st.error(md(st.session_state.failure))
    if not st.session_state.thread:
        st.info("Run a request to see what happens inside the graph.")
        return

    snapshot = build_graph(saver()).get_state(config())
    values = plain(snapshot.values)
    pause = snapshot.interrupts[0].value if snapshot.interrupts else None
    if snapshot.next and not pause:   # stopped mid-run by a click or an error
        st.warning("The run stopped before it finished.")
        if st.button("Continue the run", type="primary"):
            run(None, st.session_state.flag)   # carries on from the last checkpoint
            st.rerun()
    if values.get("status") == "ANSWERED":
        st.info(values["messages"][-1])
    for notice in wording.recovered(values):
        st.info(md(notice))
    if pause:
        decision_panel(pause, values, st.session_state.flag)
    else:
        outcome(values)
    with st.expander("How the request moved through the agents"):
        st.graphviz_chart(diagram(st.session_state.trace, pause), width="content")

    steps, state, tools, logs, booking = st.tabs(
        ["Steps", "State", "MCP calls", "Logs", "Booking"])
    with steps:
        for number, step in enumerate(st.session_state.trace, 1):
            notes = md(" | ".join(step["update"].get("messages") or []))
            with st.expander(f"Step {number}: {NODES.get(step['node'], step['node'])} "
                             f"({step['ms']} ms) {notes}"):
                st.caption("What this node wrote to state")
                st.json(step["update"])
    with state:
        st.caption("The checkpointed AgentState, as it is now")
        st.json(values)
        if values.get("errors"):
            st.caption("Error history, including failures that a retry recovered from")
            st.dataframe(values["errors"])
    with tools:
        calls = [line for line in st.session_state.logs if "tool" in line]
        for line in calls:
            st.write(f"`{line['time']}` {line['message']}")
            if "args" in line:
                st.json(line["args"], expanded=False)
            found = re.search(r"sha256:[0-9a-f]{64}", line.get("ref") or line.get("detail") or "")
            if found:
                raw = json.dumps(artifacts.get(found[0]), indent=1)
                with st.expander(f"Raw reply, {len(raw):,} characters, kept out of state"):
                    st.code(raw[:4000], language="json")
    with logs:
        st.code("\n".join(f"{x['time']} {x['level']:<7} {x['logger']}: {x['message']}"
                          for x in st.session_state.logs) or "no log lines", language="log")
    with booking:
        path = UI_DIR / "dispatch" / f"{values.get('dispatch_id')}.json"
        if path.exists():
            st.json(json.loads(path.read_text()))
        else:
            st.write("Nothing booked for this request.")


main()
