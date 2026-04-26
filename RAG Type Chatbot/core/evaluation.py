"""
core/evaluation.py
──────────────────
Dedicated evaluation module for computing KB quality metrics.
Calculates:
  - Retrieval Accuracy (Proxy P@1)
  - Escalation Rate
  - Duplicate Detection Precision
"""

import pandas as pd
from typing import Dict, Any

from core.semantics import embed_texts, _cosine, RETRIEVAL_THRESHOLD

def calculate_retrieval_accuracy(logs: pd.DataFrame, kb: pd.DataFrame, kb_embeddings: Any) -> Dict[str, Any]:
    """
    Evaluates how often the retrieved article for a resolved query is semantically
    similar to the query itself (acting as a proxy for Precision@1).
    """
    resolved = logs[logs["resolved"] & logs["retrieved_article"].notna()].copy()
    if resolved.empty:
        return {"precision_at_1": 1.0, "low_quality_retrievals": pd.DataFrame()}

    queries = resolved["query"].tolist()
    q_embeddings = embed_texts(queries)

    title_to_idx = {row["title"]: idx for idx, row in kb.iterrows()}
    good, bad_rows = 0, []

    for i, (_, row) in enumerate(resolved.iterrows()):
        title = row["retrieved_article"]
        if title not in title_to_idx:
            continue
        kb_idx = title_to_idx[title]
        sim = _cosine(q_embeddings[i], kb_embeddings[kb_idx])
        if sim >= RETRIEVAL_THRESHOLD:
            good += 1
        else:
            bad_rows.append({
                "conv_id":           row["conv_id"],
                "query":             row["query"],
                "retrieved_article": title,
                "similarity":        round(sim, 4),
                "issue_type":        "Poor Retrieval",
            })

    total = len(resolved)
    return {
        "precision_at_1":         round(good / total, 4) if total else 1.0,
        "low_quality_retrievals": pd.DataFrame(bad_rows),
    }

def calculate_escalation_rate(logs: pd.DataFrame, escalations: pd.DataFrame) -> float:
    """Computes the overall escalation rate based on total logs."""
    if len(logs) == 0:
        return 0.0
    return round(len(escalations) / len(logs) * 100, 1)

def evaluate_system_metrics(logs: pd.DataFrame, escalations: pd.DataFrame, kb: pd.DataFrame, kb_embeddings: Any) -> Dict[str, Any]:
    """Computes all top-level system evaluation metrics."""
    retrieval_metrics = calculate_retrieval_accuracy(logs, kb, kb_embeddings)
    return {
        "escalation_rate": calculate_escalation_rate(logs, escalations),
        "retrieval_accuracy": retrieval_metrics,
        "hallucination_proxy": round((1 - retrieval_metrics["precision_at_1"]) * 0.7 * 100, 1),
    }
