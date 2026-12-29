"""Over-budget hazmat shipment: run to the pause, then resume with a decision.

  python demo.py start                 # natural-language request read by OpenAI (billed)
  python demo.py start "<your request or question>"
  python demo.py start --claude        # the same, read by Claude (billed)
  python demo.py start --offline       # no key: a structured request and a fixed parser
  python demo.py resume approve_override <quote_hash shown at the pause>
  python demo.py resume reroute budget_usd=50000      # also deadline_days=, mode=sea|any
  python demo.py resume retry_extraction               # after a model outage (or --claude)
  python demo.py resume clear_match <clear_token> "<reason>"
  python demo.py resume terminate
Run the two commands separately: state survives in checkpoints.sqlite.
"""
import json
import os
import shutil
import sys
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from freight import artifacts, mcp_server
from freight.graph import build_graph
from freight.parser import claude_extractor, openai_extractor, rule_extractor

REQUEST = ("customer_id: ACME; shipper: Northwind Chemicals; consignee: Rhine Coatings; "
           "origin: US; destination: DE; cargo: lithium batteries; weight_kg: 12000; "
           "cargo_value_usd: 100000; budget_usd: 45000; deadline_days: 30; "
           "hazmat_un_number: UN3480")
FREE_REQUEST = (
    "Hi, this is ACME. We need Northwind Chemicals to send 12 tonnes of lithium-ion "
    "batteries (UN3480) from the US to Rhine Coatings in Germany. The cargo is worth "
    "$100,000, our freight budget is $45,000 and it has to arrive within 30 days.")
CONFIG = {"configurable": {"thread_id": "demo-1"}}
HERE = Path(__file__).resolve().parent
DEMO_DIR = HERE / ".artifacts" / "demo"   # the only ledger the demo may reset


# flag -> (extractor factory, the one variable it may read from .env)
MODELS = {"--openai": (openai_extractor, "OPENAI_API_KEY"),
          "--claude": (claude_extractor, "ANTHROPIC_API_KEY")}


def load_model_key(wanted: str, path: str = str(HERE / ".env")) -> None:
    """Take that one variable, and nothing else, from .env if it is not already set."""
    if wanted in os.environ or not os.path.exists(path):
        return
    with open(path) as file:
        for line in file:
            name, _, value = line.strip().partition("=")
            if name == wanted and value:
                os.environ[name] = value.strip("\"'")


def decision_from(argv: list[str]) -> dict:
    """The arguments after `resume`, as the decision the graph expects."""
    action, rest = (argv[0], argv[1:]) if argv else ("", [])
    decision = {"action": action, "reviewer": "ops-manager"}
    if action in ("terminate", "retry_extraction") and not rest:
        return decision
    if action == "approve_override" and len(rest) == 1:
        return {**decision, "quote_hash": rest[0]}   # what the operator saw
    if action == "clear_match" and len(rest) == 2:
        return {**decision, "clear_token": rest[0], "reason": rest[1]}
    if action == "reroute" and rest:
        updates, modes = {}, []
        if "mode=any" in rest:   # lift an earlier restriction
            if sum(item.startswith("mode=") for item in rest) > 1:
                sys.exit(__doc__)
            rest = [item for item in rest if item != "mode=any"]
            decision["allowed_modes"] = []
        for item in rest:
            name, _, value = item.partition("=")
            if name == "mode" and value:
                modes.append(value)
            elif name in ("budget_usd", "deadline_days") and value.isdecimal():
                updates[name] = int(value)
            else:
                sys.exit(__doc__)
        return {**decision, "updates": updates,
                **({"allowed_modes": modes} if modes else {})}
    sys.exit(__doc__)


def main(argv: list[str], database: str = str(HERE / "checkpoints.sqlite")) -> None:
    # the demo keeps its own mock ledger, so resetting it touches nothing else
    os.environ["ARTIFACT_DIR"] = str(DEMO_DIR)
    flag = argv[-1] if argv and argv[-1] in (*MODELS, "--offline") else None
    if flag:
        argv = argv[:-1]
    # only `start` and a retried extraction read text, so only they take a flag
    # a mistyped flag must not be sent to the model as a request
    starting = (argv[:1] == ["start"] and len(argv) <= 2
                and not argv[-1].startswith("-"))
    reads_text = starting or argv == ["resume", "retry_extraction"]
    if flag and (not reads_text or flag == "--offline" and not starting):
        sys.exit(__doc__)
    model = (flag or "--openai") if reads_text and flag != "--offline" else None
    extract = rule_extractor
    if model:
        factory, key = MODELS[model]
        load_model_key(key)
        if key == "OPENAI_API_KEY" and not os.environ.get(key):
            sys.exit("OPENAI_API_KEY is not set: add it to .env, or run "
                     "python demo.py start --offline")
        extract = factory()
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver, extract)
        if starting:
            saver.delete_thread("demo-1")
            # mock bookings use up credit, so each demo starts with an empty ledger
            shutil.rmtree(artifacts.root() / "dispatch", ignore_errors=True)
            default = FREE_REQUEST if model else REQUEST
            request = argv[1] if len(argv) == 2 else default
            if request == default:
                mcp_server.FAULTS["find_routes"] = 1      # show one schema retry
            print("request:", request)
            out = graph.invoke({"raw_request": request}, CONFIG)
        elif argv[:1] == ["resume"]:
            decision = decision_from(argv[1:])
            if not graph.get_state(CONFIG).interrupts:
                sys.exit("nothing is waiting for a decision; run: python demo.py start")
            out = graph.invoke(Command(resume=decision), CONFIG)
        else:
            sys.exit(__doc__)
        for message in out["messages"]:
            print("-", message.content)
        for error in out.get("errors", []):
            print("error:", error["node"], error["code"], error["detail"][:90])
        if "__interrupt__" in out:
            print("PAUSED:", json.dumps(out["__interrupt__"][0].value, indent=2))
        else:
            print("status:", out.get("status"), out.get("dispatch_id") or "")


if __name__ == "__main__":
    main(sys.argv[1:])
