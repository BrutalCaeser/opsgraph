"""
Entity resolution for Vendor nodes.

Pipeline:
  1. Block: group vendor name strings into candidate pairs cheaply
     (shared first token, sorted-token Jaro-Winkler above a low threshold).
  2. Score: compute RapidFuzz token_sort_ratio + embedding cosine similarity.
  3. Decide:
     - score ≥ HIGH_THRESHOLD  → same entity (merge)
     - score ≤ LOW_THRESHOLD   → different entities (keep separate)
     - in between              → LLM tie-break (one call per ambiguous pair)
  4. Output: a canonical-alias map: alias → canonical_name

The canonical name is the longest variant (most informative) unless the LLM
explicitly returns a different one.

Measured against ground_truth.json.vendor_identity_map.
Target: ≥ 85% merge accuracy before Phase 4.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import Any

import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer

from opsgraph import llm_client

logger = logging.getLogger(__name__)

_EMBED_MODEL: SentenceTransformer | None = None

HIGH_THRESHOLD = 88.0   # auto-merge above this score
LOW_THRESHOLD = 55.0    # auto-split below this score
# between LOW and HIGH → LLM tie-break


def _get_embedder() -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        logger.info("Loading embedding model (nomic-embed-text-v1.5) …")
        _EMBED_MODEL = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
    return _EMBED_MODEL


def _block(names: list[str]) -> list[tuple[str, str]]:
    """
    Produce candidate pairs to compare. Two strategies:
      a) Shared first token (case-insensitive)
      b) Low-bar similarity pass to catch mismatches the first-token block misses
    """
    by_first_token: dict[str, list[str]] = defaultdict(list)
    for name in names:
        token = name.upper().split()[0] if name.strip() else ""
        by_first_token[token].append(name)

    candidates: set[tuple[str, str]] = set()
    for group in by_first_token.values():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                candidates.add((a, b) if a <= b else (b, a))

    # Low-bar global scan: avoid O(n²) by only scanning pairs with score > 50
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a, b) not in candidates and (b, a) not in candidates:
                if fuzz.token_sort_ratio(a.upper(), b.upper()) > 50:
                    candidates.add((a, b) if a <= b else (b, a))

    return list(candidates)


def _score_pair(a: str, b: str, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Combine string similarity and embedding cosine into a single [0, 100] score."""
    string_sim = fuzz.token_sort_ratio(a.upper(), b.upper())  # 0–100
    cos_sim = float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))
    cos_scaled = (cos_sim + 1) / 2 * 100  # map [-1,1] → [0,100]
    return 0.6 * string_sim + 0.4 * cos_scaled


def _llm_are_same_entity(a: str, b: str) -> bool:
    """Ask the LLM whether two vendor name strings refer to the same real-world vendor."""
    prompt = f"""Two vendor names appear in procurement documents:
  Name A: "{a}"
  Name B: "{b}"

Are these the same real-world vendor (different formatting / abbreviation of the same company)?
Answer with JSON: {{"same_entity": true}} or {{"same_entity": false}}
"""
    try:
        raw = llm_client.chat(
            [{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
            use_cache=True,
        )
        return bool(json.loads(raw).get("same_entity", False))
    except Exception as e:
        logger.warning("LLM tie-break failed for ('%s', '%s'): %s", a, b, e)
        return False  # fail conservative: keep them separate


def resolve_vendors(vendor_names: list[str]) -> dict[str, str]:
    """
    Resolve a list of vendor name strings to a canonical→alias mapping.

    Returns:
        alias → canonical_name  (canonical names map to themselves)
    """
    if not vendor_names:
        return {}

    names = list(set(vendor_names))  # deduplicate
    embedder = _get_embedder()
    embeddings: np.ndarray = embedder.encode(
        names, normalize_embeddings=True, show_progress_bar=False
    )
    emb_by_name = dict(zip(names, embeddings))

    candidates = _block(names)
    logger.info("Blocking: %d names → %d candidate pairs", len(names), len(candidates))

    # Union-Find for cluster assignment
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        px, py = find(x), find(y)
        if px != py:
            # canonical = longer name (more informative)
            if len(py) > len(px):
                px, py = py, px
            parent[py] = px

    llm_calls = 0
    for a, b in candidates:
        score = _score_pair(a, b, emb_by_name[a], emb_by_name[b])
        if score >= HIGH_THRESHOLD:
            union(a, b)
        elif score > LOW_THRESHOLD:
            llm_calls += 1
            if _llm_are_same_entity(a, b):
                union(a, b)

    logger.info("Entity resolution: %d LLM tie-break calls", llm_calls)

    # Build alias → canonical map
    alias_map: dict[str, str] = {}
    for name in names:
        canonical = find(name)
        alias_map[name] = canonical

    n_unique = len(set(alias_map.values()))
    logger.info("Resolved %d name variants → %d canonical vendors", len(names), n_unique)
    return alias_map


def evaluate_resolution(
    alias_map: dict[str, str],
    ground_truth_map: dict[str, str],
) -> dict[str, Any]:
    """
    Measure entity resolution accuracy against ground truth.
    Returns a dict with precision, recall, f1, and per-error details.

    Normalization: entity resolution may pick a different representative name
    from the correct cluster (e.g. "Acme Industrial" instead of "Acme Industrial
    Supplies"). We normalize the predicted canonical through ground_truth_map so
    that intra-cluster name differences still score as TP — what matters is that
    the alias was assigned to the right cluster, not which name was chosen as
    the cluster representative.
    """
    tp = fp = fn = 0
    errors = []

    for alias, predicted_canonical in alias_map.items():
        true_canonical = ground_truth_map.get(alias)
        if true_canonical is None:
            continue
        # Normalize: look up predicted_canonical in ground_truth_map too, so that
        # picking a different-but-correct representative still counts as TP.
        normalized_predicted = ground_truth_map.get(predicted_canonical, predicted_canonical)
        if normalized_predicted == true_canonical:
            tp += 1
        else:
            fp += 1
            errors.append({
                "alias": alias,
                "predicted": predicted_canonical,
                "predicted_normalized": normalized_predicted,
                "true": true_canonical,
            })

    for alias, true_canonical in ground_truth_map.items():
        if alias not in alias_map:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "errors": errors}
