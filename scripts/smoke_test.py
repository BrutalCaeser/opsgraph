"""
Phase 0 smoke test.

Verifies that the end-to-end plumbing works before any real code is written:
  ✓ OpenRouter chat call
  ✓ Local embedding (nomic-embed-text-v1.5)
  ✓ Local reranking (ms-marco-MiniLM-L-6-v2)
  ✓ Neo4j: write a node, read it back, delete it

Run: python scripts/smoke_test.py
Expected output: chat ✓ | embed ✓ | rerank ✓ | neo4j ✓
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def test_chat() -> bool:
    try:
        from opsgraph.llm_client import chat
        result = chat(
            [{"role": "user", "content": "Say 'smoke test ok' and nothing else."}],
            max_tokens=20,
        )
        ok = bool(result)
        print(f"  chat: {'✓' if ok else '✗'} — {result[:50]!r}")
        return ok
    except Exception as e:
        print(f"  chat: ✗ — {e}")
        return False


def test_embed() -> bool:
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
        emb = model.encode("smoke test", normalize_embeddings=True)
        ok = len(emb) == 768
        print(f"  embed: {'✓' if ok else '✗'} — dim={len(emb)}")
        return ok
    except Exception as e:
        print(f"  embed: ✗ — {e}")
        return False


def test_rerank() -> bool:
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        scores = model.predict([("smoke test query", "smoke test document")])
        ok = len(scores) == 1
        print(f"  rerank: {'✓' if ok else '✗'} — score={scores[0]:.4f}")
        return ok
    except Exception as e:
        print(f"  rerank: ✗ — {e}")
        return False


def test_neo4j() -> bool:
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        )
        with driver.session() as session:
            session.run("CREATE (n:_SmokeTest {id: 'smoke'}) RETURN n")
            result = session.run("MATCH (n:_SmokeTest {id: 'smoke'}) RETURN n.id AS id").single()
            found = result["id"] == "smoke"
            session.run("MATCH (n:_SmokeTest) DELETE n")
        driver.close()
        print(f"  neo4j: {'✓' if found else '✗'} — write/read/delete ok")
        return found
    except Exception as e:
        print(f"  neo4j: ✗ — {e}")
        return False


if __name__ == "__main__":
    print("\nOpsGraph — Phase 0 smoke test")
    print("─" * 40)
    results = [
        test_chat(),
        test_embed(),
        test_rerank(),
        test_neo4j(),
    ]
    print("─" * 40)
    if all(results):
        print("All checks passed. Phase 0 complete.\n")
        sys.exit(0)
    else:
        n_fail = results.count(False)
        print(f"{n_fail} check(s) failed. Fix before proceeding to Phase 1.\n")
        sys.exit(1)
