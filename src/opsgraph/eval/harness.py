"""
Evaluation harness — measures every layer honestly.

Layers evaluated:
  1. Routing accuracy        — does classify_query() route to the right class?
  2. Discrepancy P/R         — does three_way_match find the seeded discrepancies?
  3. Entity resolution       — how accurately are aliases merged?
  4. Retrieval recall@k      — do relational templates return the expected node types?

Output: JSON report written to eval/results.json (machine-readable)
        and a human-readable summary to stdout.

CLI: python -m opsgraph.eval.harness
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from neo4j import GraphDatabase

from opsgraph.agent.router import classify_query
from opsgraph.reconcile.three_way_match import run_three_way_match

load_dotenv()
logger = logging.getLogger(__name__)

QUESTIONS_FILE = Path(__file__).parent / "questions.yaml"
GROUND_TRUTH_FILE = Path("data/ground_truth.json")
RESULTS_FILE = Path("eval/results.json")


def _driver():
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )


# ── Layer 1: Routing accuracy ──────────────────────────────────────────────────

def eval_routing(questions: list[dict]) -> dict[str, Any]:
    correct = 0
    wrong = []
    for q in questions:
        predicted, reason = classify_query(q["question"])
        expected = q["query_class"]
        if predicted == expected:
            correct += 1
        else:
            wrong.append({
                "id": q["id"],
                "question": q["question"],
                "expected": expected,
                "predicted": predicted,
                "reason": reason,
            })
    accuracy = correct / len(questions) if questions else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": len(questions),
        "errors": wrong,
    }


# ── Layer 2: Discrepancy P/R ───────────────────────────────────────────────────

def eval_discrepancy(driver, ground_truth: dict) -> dict[str, Any]:
    """
    Evaluate discrepancy detection precision / recall / F1.

    Granularity: (invoice_number, type) pairs.

    Previous implementation counted FP at the *invoice* level — any detected
    type on an invoice that was not the invoice's single seeded type was
    counted as FP.  This was too coarse:

      - An invoice seeded for duplicate_invoice could also correctly inherit a
        missing_grn, but the old code would not count that as FP since the
        invoice was in the seeded dict.  Conversely, a genuinely wrong extra
        detection on a seeded invoice was silently ignored.
      - The old seeded_by_invoice dict stored only ONE type per invoice, so
        invoices with multiple ground-truth discrepancy types (e.g. INV-0055
        has both quantity_mismatch and billed_before_received) could not be
        fully evaluated.

    New approach:
      seeded_pairs  = set of (invoice_number, type) from ground_truth.json
      detected_pairs = set of (invoice_number, type) from this run
      TP = intersection
      FP = detected_pairs − seeded_pairs  (detected but not expected)
      FN = seeded_pairs − detected_pairs  (expected but not detected)

    ground_truth.json entries with no "invoice_number" key or with
    "_REMOVED" / "_type" keys (voided entries) are skipped.
    """
    seeded = ground_truth.get("discrepancies", [])

    # Skip voided / annotation-only entries (those with _REMOVED or no type field)
    seeded_pairs: set[tuple[str, str]] = set()
    for d in seeded:
        inv = d.get("invoice_number")
        typ = d.get("type")
        if inv and typ and not typ.endswith("_VOIDED"):
            seeded_pairs.add((inv, typ))

    detected = run_three_way_match(driver)

    detected_pairs: set[tuple[str, str]] = set()
    for d in detected:
        inv = d.get("invoice_number") or d.get("inv_number", "")
        typ = d.get("type", "")
        if inv and typ:
            detected_pairs.add((inv, typ))

    tp_pairs = seeded_pairs & detected_pairs
    fp_pairs = detected_pairs - seeded_pairs
    fn_pairs = seeded_pairs - detected_pairs

    tp = len(tp_pairs)
    fp = len(fp_pairs)
    fn = len(fn_pairs)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    # Surface missed detections for the human-readable report
    fn_errors = [
        {"invoice": inv, "expected_type": typ,
         "detected_types": [t for i, t in detected_pairs if i == inv]}
        for inv, typ in sorted(fn_pairs)
    ]
    # Surface unexpected detections (FP) for auditability
    fp_errors = [
        {"invoice": inv, "unexpected_type": typ}
        for inv, typ in sorted(fp_pairs)
    ]

    return {
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1":        round(f1, 4),
        "true_positives":  tp,
        "false_positives": fp,
        "false_negatives": fn,
        "seeded_pairs":    len(seeded_pairs),
        "detected_pairs":  len(detected_pairs),
        "raw_detected_events": len(detected),
        "false_negatives_detail": fn_errors,
        "false_positives_detail": fp_errors,
    }


# ── Layer 3: Entity resolution ─────────────────────────────────────────────────

def eval_entity_resolution(driver, ground_truth: dict) -> dict[str, Any]:
    gt_map: dict[str, str] = ground_truth.get("vendor_identity_map", {})

    with driver.session() as session:
        rows = session.run("""
            MATCH (v:Vendor)
            UNWIND v.aliases AS alias
            RETURN alias, v.canonical_name AS canonical
        """).data()

    resolved_map = {r["alias"]: r["canonical"] for r in rows}
    from opsgraph.graph.resolve import evaluate_resolution
    return evaluate_resolution(resolved_map, gt_map)


# ── Layer 4: Template query coverage ──────────────────────────────────────────

def eval_template_queries(driver) -> dict[str, Any]:
    from opsgraph.retrieve.cypher import TEMPLATES, run_template
    results = {}
    for name in TEMPLATES:
        try:
            rows = run_template(name, driver)
            results[name] = {"status": "ok", "row_count": len(rows)}
        except Exception as e:
            results[name] = {"status": "error", "error": str(e)}
    all_ok = all(v["status"] == "ok" for v in results.values())
    return {"all_ok": all_ok, "templates": results}


# ── Main ───────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    questions = yaml.safe_load(QUESTIONS_FILE.read_text()).get("questions", [])
    ground_truth = json.loads(GROUND_TRUTH_FILE.read_text()) if GROUND_TRUTH_FILE.exists() else {}
    driver = _driver()

    report: dict[str, Any] = {
        "generated_at": datetime.utcnow().isoformat(),
        "layers": {},
    }

    print("\n══════════════════════════════════════")
    print(" OpsGraph — Evaluation Report")
    print("══════════════════════════════════════")

    print("\n[1/4] Routing accuracy …")
    routing = eval_routing(questions)
    report["layers"]["routing"] = routing
    print(f"  Accuracy: {routing['accuracy']:.1%}  ({routing['correct']}/{routing['total']})")
    if routing["errors"]:
        for e in routing["errors"][:3]:
            print(f"  ✗ {e['id']}: expected={e['expected']} predicted={e['predicted']}")

    print("\n[2/4] Discrepancy detection …")
    disc = eval_discrepancy(driver, ground_truth)
    report["layers"]["discrepancy"] = disc
    print(f"  Precision: {disc['precision']:.1%} | Recall: {disc['recall']:.1%} | F1: {disc['f1']:.1%}")
    print(f"  TP={disc['true_positives']} FP={disc['false_positives']} FN={disc['false_negatives']}")
    print(f"  Seeded (invoice,type) pairs: {disc['seeded_pairs']} | Detected pairs: {disc['detected_pairs']}")
    if disc["false_negatives_detail"]:
        print("  Missed detections (FN):")
        for e in disc["false_negatives_detail"]:
            print(f"    ✗ {e['invoice']}: expected {e['expected_type']}, got {e['detected_types']}")
    if disc["false_positives_detail"]:
        print(f"  Unexpected detections (FP): {disc['false_positives']} pair(s)")
        for e in disc["false_positives_detail"][:5]:
            print(f"    + {e['invoice']}: {e['unexpected_type']}")

    print("\n[3/4] Entity resolution …")
    if ground_truth.get("vendor_identity_map"):
        er = eval_entity_resolution(driver, ground_truth)
        report["layers"]["entity_resolution"] = er
        print(f"  Precision: {er['precision']:.1%} | Recall: {er['recall']:.1%} | F1: {er['f1']:.1%}")
    else:
        print("  Skipped (no ground truth loaded)")
        report["layers"]["entity_resolution"] = {"skipped": True}

    print("\n[4/4] Template query smoke test …")
    tq = eval_template_queries(driver)
    report["layers"]["template_queries"] = tq
    status = "✓ all ok" if tq["all_ok"] else "✗ some failed"
    print(f"  {status}")
    for name, res in tq["templates"].items():
        if res["status"] == "error":
            print(f"  ✗ {name}: {res['error']}")

    driver.close()

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2))
    print(f"\nFull report → {RESULTS_FILE}")
    print("══════════════════════════════════════\n")


if __name__ == "__main__":
    main(sys.argv[1:])
