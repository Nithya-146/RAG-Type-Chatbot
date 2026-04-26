"""
core/detectors.py
──────────────────
Quality detection modules (Agnostic to underlying Semantic Engine)

  1. Duplicate & Near-Duplicate Detection
  2. Outdated Content Detection (Time-based changelog comparison)
  3. Coverage Gap Analysis (Explicit Gap Detection via Clustering)
"""

from typing import Dict, List

import pandas as pd

from core.semantics import (
    _SparseMatrix,
    _dense_cosine,
    _get_kb_dense,
    cosine_rows,
    embed_texts,
    kmeans,
    similarity_matrix,
    DUPLICATE_THRESHOLD,
    OUTDATED_THRESHOLD,
    GAP_COVERAGE_THRESHOLD,
)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Duplicate & Near-Duplicate Detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_duplicates(
    kb: pd.DataFrame,
    kb_embeddings: "_SparseMatrix",
) -> pd.DataFrame:
    n = len(kb)
    sim_mat = similarity_matrix(kb_embeddings)
    pairs = []

    for i in range(n):
        for j in range(i + 1, n):
            sim = sim_mat[i][j]
            if sim >= DUPLICATE_THRESHOLD:
                pairs.append({
                    "article_id_a": kb.iloc[i]["article_id"],
                    "title_a":      kb.iloc[i]["title"],
                    "article_id_b": kb.iloc[j]["article_id"],
                    "title_b":      kb.iloc[j]["title"],
                    "similarity":   round(sim, 4),
                    "issue_type":   "Duplicate" if sim >= DUPLICATE_THRESHOLD + 0.15 else "Near-Duplicate",
                })

    return pd.DataFrame(pairs) if pairs else pd.DataFrame(
        columns=["article_id_a","title_a","article_id_b","title_b","similarity","issue_type"]
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Outdated Content Detection (Time-based)
# ─────────────────────────────────────────────────────────────────────────────

def detect_outdated(
    kb: pd.DataFrame,
    kb_embeddings: "_SparseMatrix",
    changelogs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Time-based outdated detection:
    Ingests changelogs with timestamps and compares them to KB articles with timestamps.
    If an article is highly similar to a changelog but was last updated BEFORE the changelog,
    it is flagged as outdated.
    """
    changelog_texts = changelogs["clean_change"].tolist()
    cl_embeddings = embed_texts(changelog_texts)

    sim_mat = cosine_rows(cl_embeddings, kb_embeddings)   # (n_cl, n_kb)
    flagged = []

    for cl_idx, row in changelogs.iterrows():
        for kb_idx in range(len(kb)):
            sim = sim_mat[cl_idx][kb_idx]
            if sim < OUTDATED_THRESHOLD:
                continue
            article = kb.iloc[kb_idx]
            try:
                art_date = pd.to_datetime(article["last_updated"])
                cl_date  = pd.to_datetime(row["date"])
                # TIMESTAMPS COMPARISON
                if art_date < cl_date:
                    flagged.append({
                        "article_id":          article["article_id"],
                        "title":               article["title"],
                        "article_last_updated": article["last_updated"],
                        "changelog_version":   row["version"],
                        "changelog_date":      row["date"],
                        "changelog_snippet":   row["change"][:120] + "…",
                        "similarity":          round(sim, 4),
                        "issue_type":          "Outdated",
                    })
            except Exception:
                pass

    if flagged:
        df = pd.DataFrame(flagged)
        df = df.sort_values("similarity", ascending=False).drop_duplicates("article_id")
        return df.reset_index(drop=True)

    return pd.DataFrame(columns=[
        "article_id","title","article_last_updated",
        "changelog_version","changelog_date","changelog_snippet",
        "similarity","issue_type",
    ])


# ─────────────────────────────────────────────────────────────────────────────
# 3. Explicit Gap Detection Analysis
# ─────────────────────────────────────────────────────────────────────────────

def _infer_topic(query: str) -> str:
    q = query.lower()
    for keyword, label in [
        ("transfer",     "Account Transfer"),
        ("share",        "Account Sharing / Multi-user"),
        ("downgrade",    "Plan Downgrade & Data Retention"),
        ("custom domain","Custom Domain Setup"),
        ("offline",      "Offline Mode"),
        ("bulk",         "Bulk User Import"),
        ("file size",    "Upload File Size Limits"),
        ("report",       "Scheduled Reports"),
        ("audit log",    "Audit Logs"),
        ("sla",          "SLA / Uptime Guarantees"),
        ("uptime",       "SLA / Uptime Guarantees"),
    ]:
        if keyword in q:
            return label
    return "New Topic"


def detect_coverage_gaps(
    gap_queries: List[str],
    kb: pd.DataFrame,
    kb_embeddings: "_SparseMatrix",
    n_clusters: int = 4,
) -> pd.DataFrame:
    """
    Explicit Gap Detection Step:
    1. Cluster all failed queries (unresolved escalations) using K-Means.
    2. Compute centroid of each cluster.
    3. Compare centroid embeddings with KB embeddings.
    4. Flag clusters that have low similarity to all existing KB articles.
    """
    if not gap_queries:
        return pd.DataFrame()

    query_embeddings = embed_texts(gap_queries)
    k = min(n_clusters, len(gap_queries))
    labels, centroids = kmeans(query_embeddings, k=k)

    rows = []
    for cluster_id in range(k):
        cluster_queries = [gap_queries[i] for i, lbl in enumerate(labels) if lbl == cluster_id]
        if not cluster_queries:
            continue

        centroid = centroids[cluster_id]
        # Max cosine sim from centroid to any KB article
        max_sim = max(
            _dense_cosine(centroid, _get_kb_dense(kb_embeddings, j))
            for j in range(len(kb_embeddings))
        )

        if max_sim < GAP_COVERAGE_THRESHOLD:
            rep_query = cluster_queries[0]
            rows.append({
                "cluster_id":           f"GAP-{cluster_id+1:02d}",
                "representative_query": rep_query,
                "query_count":          len(cluster_queries),
                "max_kb_similarity":    round(max_sim, 4),
                "issue_type":           "Coverage Gap",
                "suggested_topic":      _infer_topic(rep_query),
            })

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
        "cluster_id","representative_query","query_count",
        "max_kb_similarity","issue_type","suggested_topic",
    ])


# ── Master runner ─────────────────────────────────────────────────────────────

def run_all_detectors(data: dict, kb_embeddings: "_SparseMatrix") -> dict:
    kb         = data["kb"]
    changelogs = data["changelogs"]
    gap_queries = data["gap_queries"]

    return {
        "duplicates": detect_duplicates(kb, kb_embeddings),
        "outdated":   detect_outdated(kb, kb_embeddings, changelogs),
        "gaps":       detect_coverage_gaps(gap_queries, kb, kb_embeddings),
    }
