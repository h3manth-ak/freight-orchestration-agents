"""Over-budget hazmat shipment: run to the pause, then resume with a decision.

  python demo.py start
  python demo.py resume approve_override <quote_hash shown at the pause>
  python demo.py resume terminate
Run the two commands separately: state survives in checkpoints.sqlite.
"""
import json
import os
import shutil
import sys

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from freight import artifacts, mcp_server
from freight.graph import build_graph

REQUEST = ("customer_id: ACME; shipper: Northwind Chemicals; consignee: Rhine Coatings; "
           "origin: US; destination: DE; cargo: lithium batteries; weight_kg: 12000; "
           "cargo_value_usd: 100000; budget_usd: 45000; deadline_days: 30; "
           "hazmat_un_number: UN3480")
CONFIG = {"configurable": {"thread_id": "demo-1"}}


def main(argv: list[str], database: str = "checkpoints.sqlite") -> None:
    # the demo keeps its own mock ledger, so resetting it touches nothing else
    os.environ.setdefault("ARTIFACT_DIR", ".artifacts/demo")
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver)
        if argv == ["start"]:
            saver.delete_thread("demo-1")
            # mock bookings use up credit, so each demo starts with an empty ledger
            shutil.rmtree(artifacts.root() / "dispatch", ignore_errors=True)
            mcp_server.FAULTS["find_routes"] = 1          # show one schema retry
            out = graph.invoke({"raw_request": REQUEST}, CONFIG)
        elif argv[:1] == ["resume"] and (
                argv[1:] == ["terminate"]
                or (len(argv) == 3 and argv[1] == "approve_override")):
            snapshot = graph.get_state(CONFIG)
            if not snapshot.interrupts:
                sys.exit("nothing is waiting for a decision; run: python demo.py start")
            out = graph.invoke(Command(resume={
                "action": argv[1], "reviewer": "ops-manager",
                # what the operator saw, not whatever is current
                "quote_hash": argv[2] if len(argv) == 3 else None}), CONFIG)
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
