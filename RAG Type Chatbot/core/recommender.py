"""
core/recommender.py
────────────────────
Rule-based recommendation engine.

Maps detected quality issues to concrete, actionable fixes:
  - Duplicate / Near-Duplicate  → Merge articles
  - Outdated                    → Update article
  - Coverage Gap                → Create new article
  - Poor Retrieval              → Review article relevance / improve metadata
  - High Impact Score (generic) → Prioritise for editorial review
"""

from typing import Dict, List

import pandas as pd


# ── Action catalogue ──────────────────────────────────────────────────────────
ACTIONS = {
    "Duplicate":       {"action": "Merge",   "priority": "High",   "icon": "🔗"},
    "Near-Duplicate":  {"action": "Review & Merge", "priority": "Medium", "icon": "🔗"},
    "Outdated":        {"action": "Update",  "priority": "High",   "icon": "✏️"},
    "Coverage Gap":    {"action": "Create",  "priority": "Medium", "icon": "➕"},
    "Poor Retrieval":  {"action": "Improve Metadata", "priority": "Low", "icon": "🔍"},
}


def _make_recommendation(issue_type: str, detail: str = "") -> Dict:
    template = ACTIONS.get(issue_type, {"action": "Review", "priority": "Low", "icon": "⚠️"})
    return {
        "issue_type": issue_type,
        "recommended_action": template["action"],
        "priority": template["priority"],
        "icon": template["icon"],
        "detail": detail,
    }


def build_recommendations(
    duplicates: pd.DataFrame,
    outdated: pd.DataFrame,
    gaps: pd.DataFrame,
    retrieval: dict,
    scores: pd.DataFrame,
) -> pd.DataFrame:
    """
    Consolidate all detected issues into a single recommendations DataFrame.

    Columns
    -------
    article_id, title, issue_type, recommended_action, priority,
    quality_impact_score, detail, icon
    """
    rows: List[Dict] = []

    # ── Duplicates ────────────────────────────────────────────────────────────
    for _, r in duplicates.iterrows():
        for which in ("a", "b"):
            aid = r[f"article_id_{which}"]
            title = r[f"title_{which}"]
            other = r[f"title_{'b' if which == 'a' else 'a'}"]
            rec = _make_recommendation(
                r["issue_type"],
                f"Similarity {r['similarity']:.0%} with '{other}'",
            )
            score_row = scores[scores["article_id"] == aid]
            qis = float(score_row["quality_impact_score"].iloc[0]) if not score_row.empty else 0.0
            rows.append({"article_id": aid, "title": title, "quality_impact_score": qis, **rec})

    # ── Outdated ──────────────────────────────────────────────────────────────
    for _, r in outdated.iterrows():
        rec = _make_recommendation(
            "Outdated",
            f"Changelog {r['changelog_version']} ({r['changelog_date']}): {r['changelog_snippet']}",
        )
        score_row = scores[scores["article_id"] == r["article_id"]]
        qis = float(score_row["quality_impact_score"].iloc[0]) if not score_row.empty else 0.0
        rows.append(
            {"article_id": r["article_id"], "title": r["title"], "quality_impact_score": qis, **rec}
        )

    # ── Coverage Gaps ─────────────────────────────────────────────────────────
    for _, r in gaps.iterrows():
        rec = _make_recommendation(
            "Coverage Gap",
            f"Suggested topic: '{r['suggested_topic']}' — {r['query_count']} unresolved queries",
        )
        rows.append(
            {
                "article_id": r["cluster_id"],
                "title": r["representative_query"],
                "quality_impact_score": round((1 - r["max_kb_similarity"]) * 100, 1),
                **rec,
            }
        )

    # ── Poor Retrieval ────────────────────────────────────────────────────────
    poor = retrieval.get("low_quality_retrievals", pd.DataFrame())
    for _, r in poor.iterrows():
        rec = _make_recommendation(
            "Poor Retrieval",
            f"Query–article similarity only {r['similarity']:.0%}",
        )
        score_row = scores[scores["title"] == r["retrieved_article"]]
        qis = float(score_row["quality_impact_score"].iloc[0]) if not score_row.empty else 0.0
        rows.append(
            {
                "article_id": score_row["article_id"].iloc[0] if not score_row.empty else "—",
                "title": r["retrieved_article"],
                "quality_impact_score": qis,
                **rec,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "article_id", "title", "issue_type", "recommended_action",
                "priority", "quality_impact_score", "detail", "icon",
            ]
        )

    df = pd.DataFrame(rows).drop_duplicates(subset=["article_id", "issue_type"])
    # Sort by priority then quality impact score
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    df["_pri_order"] = df["priority"].map(priority_order)
    df = df.sort_values(["_pri_order", "quality_impact_score"], ascending=[True, False])
    df = df.drop(columns=["_pri_order"]).reset_index(drop=True)
    return df
