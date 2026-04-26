"""
core/scoring.py  —  pure-Python Quality Impact Score calculator
"""

from typing import Dict
import pandas as pd


WEIGHT_USAGE      = 0.20
WEIGHT_ESCALATION = 0.40
WEIGHT_FEEDBACK   = 0.40


def _minmax(vals: Dict[str, float]) -> Dict[str, float]:
    if not vals:
        return vals
    mn = min(vals.values())
    mx = max(vals.values())
    rng = mx - mn
    if rng == 0:
        return {k: 0.0 for k in vals}
    return {k: (v - mn) / rng for k, v in vals.items()}


def compute_quality_scores(
    kb: pd.DataFrame,
    logs: pd.DataFrame,
    escalations: pd.DataFrame,
    feedback: pd.DataFrame,
) -> pd.DataFrame:
    article_ids = kb["article_id"].tolist()
    title_to_id = dict(zip(kb["title"], kb["article_id"]))

    # ── Usage counts ──────────────────────────────────────────────────────────
    usage: Dict[str, int] = {a: 0 for a in article_ids}
    for title in logs["retrieved_article"].dropna():
        aid = title_to_id.get(title)
        if aid:
            usage[aid] = usage.get(aid, 0) + 1

    # ── Escalation counts per article ─────────────────────────────────────────
    esc_counts: Dict[str, int] = {a: 0 for a in article_ids}
    for query in escalations["query"]:
        q_lower = query.lower()
        best_aid, best_overlap = None, 0
        for title, aid in title_to_id.items():
            overlap = sum(1 for w in title.lower().split() if w in q_lower)
            if overlap > best_overlap:
                best_overlap, best_aid = overlap, aid
        if best_aid and best_overlap > 0:
            esc_counts[best_aid] = esc_counts.get(best_aid, 0) + 1

    esc_rate = {a: esc_counts[a] / (usage[a] + 1) for a in article_ids}

    # ── Negative feedback rate ────────────────────────────────────────────────
    neg: Dict[str, int]   = {a: 0 for a in article_ids}
    total: Dict[str, int] = {a: 0 for a in article_ids}
    for _, row in feedback.iterrows():
        aid = row["article_id"]
        if aid not in total:
            continue
        total[aid] += 1
        if row["rating"] <= 2:
            neg[aid] += 1
    neg_rate = {a: neg[a] / max(total[a], 1) for a in article_ids}

    # ── Normalise ─────────────────────────────────────────────────────────────
    usage_inv = {a: 1.0 - v for a, v in _minmax(usage).items()}
    esc_norm  = _minmax(esc_rate)
    neg_norm  = _minmax(neg_rate)

    rows = []
    for a in article_ids:
        score = round(
            (WEIGHT_USAGE * usage_inv.get(a, 0)
             + WEIGHT_ESCALATION * esc_norm.get(a, 0)
             + WEIGHT_FEEDBACK   * neg_norm.get(a, 0)) * 100,
            1,
        )
        meta = kb[kb["article_id"] == a].iloc[0]
        rows.append({
            "article_id":           a,
            "title":                meta["title"],
            "category":             meta["category"],
            "last_updated":         meta["last_updated"],
            "usage_count":          usage[a],
            "escalation_count":     esc_counts[a],
            "escalation_rate":      round(esc_rate[a], 4),
            "neg_feedback_rate":    round(neg_rate[a], 4),
            "quality_impact_score": score,
        })

    df = pd.DataFrame(rows).sort_values("quality_impact_score", ascending=False)
    df["urgency_rank"] = range(1, len(df) + 1)
    return df.reset_index(drop=True)
