"""
CLI runner for the OpsGraph agent.

Usage:
  python -m opsgraph.agent "Which invoices have no goods receipt?"
  python -m opsgraph.agent --verbose "Run three-way match on PO-2024-0005."
  python -m opsgraph.agent --audit  "Find duplicate invoices."
"""

from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="OpsGraph agent CLI")
    parser.add_argument("question", help="Natural-language question")
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show INFO-level logs",
    )
    parser.add_argument(
        "--audit", "-a", action="store_true",
        help="Print the full audit trail after the answer",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s  %(message)s",
    )

    from opsgraph.agent.graph_agent import run_agent

    result = run_agent(args.question)

    print()
    print("══════════════════════════════════════════")
    print(f" Query class : {result['query_class']}")
    print(f" Router note : {result['router_reason']}")
    print("══════════════════════════════════════════")
    print()
    print(result["answer"])
    print()

    if result["error"]:
        print(f"⚠️  Error: {result['error']}")

    if args.audit:
        print("── Audit trail ──────────────────────────")
        for i, step in enumerate(result["audit_trail"], 1):
            print(f"\n[{i}] {step['type']}")
            for k, v in step.items():
                if k != "type":
                    v_str = json.dumps(v, default=str) if isinstance(v, (dict, list)) else str(v)
                    print(f"    {k}: {v_str[:200]}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
