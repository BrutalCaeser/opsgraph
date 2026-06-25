# OpsGraph

**Operational Intelligence Graph for Procure-to-Pay three-way match reconciliation.**

A compact, honest implementation of the enterprise **cost-leakage / spend-reconciliation** pattern: an agentic-RAG system (knowledge graph + retrieval + deterministic checks + audit trail) built end-to-end at one-person scale.

---

## What it does

OpsGraph ingests Purchase Orders, Goods Receipts, and Invoices, extracts entities and relationships into a Neo4j knowledge graph, and deploys an adaptive agentic-RAG layer that:

- Answers **multi-hop operational questions** ("Which invoices bill against POs with no goods receipt?")
- Runs **deterministic three-way match reconciliation** and flags financial discrepancies
- Produces a complete **audit trail** — what was queried, what data was used, why a flag was raised
- Reports **honest eval numbers** at every layer, including the bad ones

## Architecture

```
PDF documents (PO / GRN / Invoice)
        │
        ▼
  INGESTION:  parse → schema-guided extract → verify → entity-resolve → load
        │
        ▼
  Neo4j  (property graph + native vector index)
        │
        ▼
  AGENT (LangGraph)
  router ─┬─ vector_search    (semantic)
           ├─ graph_query      (relational / Cypher)
           ├─ three_way_match  (deterministic Python)
           └─ get_document     (source drill-down)
        │
        ▼
  answer + evidence + audit trail
```

## Tech stack

| Layer | Choice | Why |
|-------|--------|-----|
| Inference | OpenRouter (primary) → Google AI Studio (fallback) | Free tiers, OpenAI-compatible |
| Extraction model | `nvidia/nemotron-nano-9b-v2:free` | Small + fast for narrow JSON extraction |
| Agent model | `nvidia/nemotron-3-super-120b-a12b:free` | Real capability for routing + explanation |
| Embeddings + rerank | `sentence-transformers` (local) | Zero cost, no rate limits |
| Graph + vector store | Neo4j 5.x Community (Docker) | Native vector index; Cypher is a real skill |
| Agent framework | LangGraph | Production-grade router + tool-calling |
| Demo UI | Streamlit + pyvis | Fastest path to a showable graph + dashboard |

## Discrepancy types detected

| Type | Definition |
|------|-----------|
| `price_mismatch` | Invoice unit price ≠ PO unit price |
| `quantity_mismatch` | Invoice quantity ≠ GRN received quantity |
| `duplicate_invoice` | Same vendor + amount, different invoice numbers |
| `missing_grn` | Invoice + PO with no corresponding goods receipt |
| `billed_before_received` | Invoice date earlier than GRN receipt date |

---

## Setup

### 1. Prerequisites

- Python ≥ 3.11
- Docker + Docker Compose
- API keys: [OpenRouter](https://openrouter.ai/keys) and [Google AI Studio](https://aistudio.google.com/app/apikey)

### 2. Install

```bash
git clone <repo>
cd opsgraph
cp .env.example .env        # fill in your API keys
pip install -e ".[dev]"
```

### 3. Start Neo4j

```bash
docker-compose up -d
# wait ~10s, then open http://localhost:7474 to verify
```

### 4. Smoke test (Phase 0)

```bash
python scripts/smoke_test.py
# should print: chat ✓ | embed ✓ | rerank ✓ | neo4j ✓
```

### 5. Generate data

```bash
python -m opsgraph.datagen.generate --seed 42
# produces data/raw/ (~170 PDFs) and data/ground_truth.json
```

### 6. Run the full ingest pipeline

```bash
python -m opsgraph.ingest.extract   # extract all PDFs
python -m opsgraph.graph.schema     # create Neo4j constraints + vector index
python -m opsgraph.graph.resolve    # entity resolution
python -m opsgraph.graph.load       # load graph + embeddings
```

### 7. Run the demo

```bash
streamlit run app/streamlit_app.py
```

### 8. Run eval

```bash
python -m opsgraph.eval.harness     # outputs eval/results.json
```

---

## Evaluation (honest numbers go here)

| Layer | Metric | Target | Actual |
|-------|--------|--------|--------|
| Discrepancy detection | Precision | ≥ 90% | **94.1%** |
| Discrepancy detection | Recall | ≥ 85% | **100%** |
| Discrepancy detection | F1 | — | **97%** (TP/FP/FN = 32/2/0) |
| Query routing | Accuracy | ≥ 90% | **100%** (13/13) |
| Entity resolution | Precision | ≥ 85% | **94.5%** |
| Entity resolution | Recall | — | 66.7% (bounded by extraction coverage) |
| Template queries | Pass | all | **7/7** |

_Honest notes: the 2 remaining discrepancy FPs are LLM price-scaling extraction artifacts (not logic bugs); entity-resolution recall is bounded by extraction coverage, not resolver accuracy. Full per-phase results and every bug are in [docs/logs.md](docs/logs.md)._

---

## Build phases

| Phase | Days | Status |
|-------|------|--------|
| 0 — Setup & smoke test | 1 | ✅ |
| 1 — Synthetic data | 2–4 | ✅ |
| 2 — Extraction pipeline | 5–7 | ✅ |
| 3 — Entity resolution + graph | 8–10 | ✅ |
| 4 — Hybrid retrieval | 11–13 | ✅ |
| 5 — Agentic layer | 14–16 | ✅ |
| 6 — Demo UI + eval | 17–19 | ✅ |
| 7 — Polish + writeup | 20–21 | ◐ in progress |

---

## Non-goals

- OCR on scanned documents
- Multi-tenancy / ACL-aware traversal
- Temporal edge versioning
- Incremental graph updates
- Fine-tuned model (optional stretch, Phase 7+)

---

## Project context

A solo, end-to-end build demonstrating the full enterprise agentic-RAG pattern: ontology-first knowledge graph, schema-guided extraction with verification, hybrid (vector + graph) retrieval, an adaptive LangGraph router with deterministic reconciliation, and honest layer-by-layer evaluation. The architecture is **re-skinnable** — swap the ontology and the same pipeline serves IT-incident reconciliation, claims processing, or contract compliance.

See [docs/logs.md](docs/logs.md) for the full build log: every phase, every bug, every measured result.
