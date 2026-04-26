"""
app.py  —  RAG Knowledge Base Quality Auditor
Pure-Python + Streamlit + Plotly  (zero compiled-extension dependencies)
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KB Quality Auditor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e2e8f0;
}
section[data-testid="stSidebar"] {
    background: rgba(15,12,41,0.95);
    border-right: 1px solid rgba(255,255,255,0.08);
}
.metric-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 22px 20px;
    backdrop-filter: blur(12px);
    text-align: center;
    transition: transform 0.2s;
    margin-bottom: 4px;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-value { font-size: 2.2rem; font-weight: 700; margin: 6px 0; }
.metric-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.09em; }
.section-title {
    font-size: 1.25rem; font-weight: 700;
    background: linear-gradient(90deg,#a78bfa,#38bdf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 14px;
}
</style>
""", unsafe_allow_html=True)


# ── Pipeline (cached) ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⚙️  Running AI pipeline…")
def run_pipeline():
    from core.data_gen      import load_all_data
    from core.preprocessing import preprocess_kb, preprocess_changelogs
    from core.semantics     import embed_texts, embed_kb, reset_pipeline
    from core.detectors     import run_all_detectors
    from core.scoring       import compute_quality_scores
    from core.recommender   import build_recommendations
    from core.evaluation    import evaluate_system_metrics

    data = load_all_data()
    data["kb"]         = preprocess_kb(data["kb"])
    data["changelogs"] = preprocess_changelogs(data["changelogs"])

    # Fit TF-IDF vocabulary on the full combined corpus first
    reset_pipeline()
    combined = (
        data["kb"]["embed_text"].tolist()
        + data["changelogs"]["clean_change"].tolist()
        + data["gap_queries"]
        + data["logs"]["query"].tolist()
    )
    embed_texts(combined)                        # fits IDF on combined vocab
    kb_emb = embed_kb(data["kb"])               # embed KB using fitted vocabulary

    detections = run_all_detectors(data, kb_emb)
    eval_metrics = evaluate_system_metrics(data["logs"], data["escalations"], data["kb"], kb_emb)
    detections["retrieval"] = eval_metrics["retrieval_accuracy"] # inject back into detections dict for recommender

    scores     = compute_quality_scores(data["kb"], data["logs"],
                                        data["escalations"], data["feedback"])
    recs       = build_recommendations(
        detections["duplicates"], detections["outdated"],
        detections["gaps"],       detections["retrieval"], scores,
    )
    return data, detections, eval_metrics, scores, recs


data, detections, eval_metrics, scores, recs = run_pipeline()

kb          = data["kb"]
logs        = data["logs"]
escalations = data["escalations"]
feedback    = data["feedback"]
duplicates  = detections["duplicates"]
outdated    = detections["outdated"]
gaps        = detections["gaps"]
retrieval   = eval_metrics["retrieval_accuracy"]


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 KB Quality Auditor")
    st.markdown("*AI-powered knowledge base health monitor*")
    st.divider()
    st.markdown("### 📊 Dataset Summary")
    st.metric("KB Articles",        len(kb))
    st.metric("Conversation Logs",  len(logs))
    st.metric("Escalations",        len(escalations))
    st.metric("Feedback Records",   len(feedback))
    st.metric("Changelog Entries",  len(data["changelogs"]))
    st.divider()
    st.markdown("**Engine:** TF-IDF + Cosine Similarity  \n**Clustering:** Pure-Python K-Means  \n**Stack:** Streamlit · Plotly · Pandas")


# ── KPI cards ─────────────────────────────────────────────────────────────────
total_issues    = len(duplicates) + len(outdated) + len(gaps)
escalation_pct  = eval_metrics["escalation_rate"]
p1              = retrieval["precision_at_1"]
precision_pct   = round(p1 * 100, 1)
avg_rating      = round(feedback["rating"].mean(), 2)
hallucination_p = eval_metrics["hallucination_proxy"]

cols = st.columns(5)
cards = [
    (total_issues,         "Total Issues Found",    "#f87171"),
    (f"{escalation_pct}%", "Escalation Rate",       "#fb923c"),
    (f"{precision_pct}%",  "Retrieval Precision@1", "#34d399"),
    (f"{avg_rating}★",     "Avg. User Rating",      "#fbbf24"),
    (f"{hallucination_p}%","Hallucination Proxy",   "#f87171"),
]
for col, (val, label, color) in zip(cols, cards):
    col.markdown(
        f'<div class="metric-card"><div class="metric-value" style="color:{color}">{val}</div>'
        f'<div class="metric-label">{label}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5 = st.tabs([
    "📈 Overview",
    "🛠️ Audit & Recommendations",
    "🔭 Coverage Gaps",
    "🔗 Duplicates & Contradictions",
    "🎯 Retrieval Quality",
])


# ════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════
with t1:
    st.markdown('<p class="section-title">Knowledge Base Health Overview</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    # Issue donut
    with c1:
        poor_ret = retrieval.get("low_quality_retrievals", pd.DataFrame())
        fig = go.Figure(go.Pie(
            labels=["Duplicates","Outdated","Coverage Gaps","Poor Retrieval"],
            values=[len(duplicates), len(outdated), len(gaps), len(poor_ret)],
            hole=0.55,
            marker_colors=["#f87171","#fb923c","#a78bfa","#38bdf8"],
            textinfo="label+percent",
            hovertemplate="%{label}: %{value}<extra></extra>",
        ))
        fig.update_layout(title="Issue Distribution", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
                          legend=dict(orientation="h", y=-0.15), height=360)
        st.plotly_chart(fig, use_container_width=True)

    # Top-10 quality impact bar
    with c2:
        top10 = scores.nlargest(10, "quality_impact_score")
        fig2 = go.Figure(go.Bar(
            x=top10["quality_impact_score"], y=top10["title"],
            orientation="h",
            marker=dict(color=top10["quality_impact_score"].tolist(),
                        colorscale="RdYlGn_r", showscale=True,
                        colorbar=dict(title="Score")),
            hovertemplate="<b>%{y}</b><br>Score: %{x:.1f}<extra></extra>",
        ))
        fig2.update_layout(title="Top 10 Articles by Quality Impact Score",
                           xaxis_title="Impact Score",
                           yaxis=dict(autorange="reversed"),
                           paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=360)
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)

    # Rating distribution
    with c3:
        rc = feedback["rating"].value_counts().sort_index()
        fig3 = go.Figure(go.Bar(
            x=[f"{r}★" for r in rc.index], y=rc.values,
            marker_color=["#ef4444","#f97316","#facc15","#4ade80","#22d3ee"],
            hovertemplate="Rating %{x}: %{y}<extra></extra>",
        ))
        fig3.update_layout(title="User Feedback Distribution",
                           paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=300)
        st.plotly_chart(fig3, use_container_width=True)

    # Escalation reasons
    with c4:
        er = escalations["escalation_reason"].value_counts()
        fig4 = go.Figure(go.Bar(
            x=er.values, y=er.index, orientation="h",
            marker_color="#f87171",
            hovertemplate="%{y}: %{x}<extra></extra>",
        ))
        fig4.update_layout(title="Escalation Reasons",
                           paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=300)
        st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════════════════════════════
# TAB 2 — AUDIT & RECOMMENDATIONS
# ════════════════════════════════════════════════════════════════════
with t2:
    st.markdown('<p class="section-title">Prioritised Recommendations</p>', unsafe_allow_html=True)

    fc1, fc2, fc3 = st.columns(3)
    pri_filter   = fc1.multiselect("Priority", ["High","Medium","Low"],
                                   default=["High","Medium","Low"])
    issue_filter = fc2.multiselect("Issue Type", recs["issue_type"].unique().tolist(),
                                   default=recs["issue_type"].unique().tolist())
    filtered = recs[recs["priority"].isin(pri_filter) & recs["issue_type"].isin(issue_filter)]
    fc3.metric("Filtered Issues", len(filtered))

    disp = filtered[["icon","article_id","title","issue_type",
                      "recommended_action","quality_impact_score","priority","detail"]].rename(columns={
        "icon":"","article_id":"ID","title":"Article / Topic",
        "issue_type":"Issue","recommended_action":"Action",
        "quality_impact_score":"Impact Score","priority":"Priority","detail":"Details"
    })
    html_table = disp.to_html(index=False, escape=False, classes="custom-table")
    st.markdown(f'<style>.custom-table {{width: 100%; border-collapse: collapse; margin-top: 10px; color: #e2e8f0; font-size: 0.9em;}} .custom-table th, .custom-table td {{border: 1px solid rgba(255,255,255,0.1); padding: 8px; text-align: left;}} .custom-table th {{background-color: rgba(255,255,255,0.05);}}</style>{html_table}', unsafe_allow_html=True)
    st.download_button("⬇️ Download Recommendations CSV",
                       data=filtered.to_csv(index=False),
                       file_name="kb_recommendations.csv", mime="text/csv")


# ════════════════════════════════════════════════════════════════════
# TAB 3 — COVERAGE GAPS
# ════════════════════════════════════════════════════════════════════
with t3:
    st.markdown('<p class="section-title">Coverage Gap Analysis</p>', unsafe_allow_html=True)
    if gaps.empty:
        st.success("✅ No significant coverage gaps detected.")
    else:
        st.info(f"**{len(gaps)} topic cluster(s)** with insufficient KB coverage.")
        for _, row in gaps.iterrows():
            with st.expander(f"🔭 {row['cluster_id']} — {row['suggested_topic']} ({row['query_count']} queries)"):
                gc1, gc2 = st.columns(2)
                gc1.metric("Unresolved Queries", row["query_count"])
                gc2.metric("Max KB Similarity", f"{row['max_kb_similarity']:.0%}")
                st.markdown(f"**Representative Query:** *{row['representative_query']}*")
                st.markdown(f"**Suggested Topic:** `{row['suggested_topic']}`")
                st.info("✅ Recommended Action: **Create a new KB article** on this topic.")

        fig5 = go.Figure(go.Scatter(
            x=gaps["max_kb_similarity"].tolist(),
            y=gaps["query_count"].tolist(),
            mode="markers+text",
            text=gaps["suggested_topic"].tolist(),
            textposition="top center",
            marker=dict(
                size=[q * 8 for q in gaps["query_count"].tolist()],
                color=gaps["max_kb_similarity"].tolist(),
                colorscale="RdBu", showscale=True,
                colorbar=dict(title="KB Sim"),
                line=dict(color="#fff", width=1),
            ),
            hovertemplate="<b>%{text}</b><br>KB Similarity: %{x:.2f}<br>Queries: %{y}<extra></extra>",
        ))
        fig5.update_layout(title="Gap Clusters — size ∝ query volume",
                           xaxis_title="Max Similarity to KB",
                           yaxis_title="Unresolved Queries",
                           paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0", height=360)
        st.plotly_chart(fig5, use_container_width=True)


# ════════════════════════════════════════════════════════════════════
# TAB 4 — DUPLICATES & CONTRADICTIONS
# ════════════════════════════════════════════════════════════════════
with t4:
    st.markdown('<p class="section-title">Duplicate & Outdated Content</p>', unsafe_allow_html=True)
    dup_sub, out_sub = st.tabs(["🔗 Duplicates", "⏰ Outdated Content"])

    with dup_sub:
        if duplicates.empty:
            st.success("✅ No duplicate articles detected.")
        else:
            st.warning(f"**{len(duplicates)} duplicate pair(s)** found.")
            for _, row in duplicates.iterrows():
                with st.expander(f"{row['issue_type']} — Similarity: {row['similarity']:.0%}"):
                    d1, d2 = st.columns(2)
                    with d1:
                        st.markdown(f"**`{row['article_id_a']}`** — {row['title_a']}")
                        art = kb[kb["article_id"] == row["article_id_a"]]
                        if not art.empty:
                            st.caption(art.iloc[0]["content"][:280] + "…")
                    with d2:
                        st.markdown(f"**`{row['article_id_b']}`** — {row['title_b']}")
                        art = kb[kb["article_id"] == row["article_id_b"]]
                        if not art.empty:
                            st.caption(art.iloc[0]["content"][:280] + "…")
                    st.success("✅ Action: Merge into one canonical article.")

    with out_sub:
        if outdated.empty:
            st.success("✅ No outdated articles detected.")
        else:
            st.warning(f"**{len(outdated)} article(s)** may conflict with recent changelogs.")
            for _, row in outdated.iterrows():
                with st.expander(f"✏️ {row['title']} — conflicts with {row['changelog_version']}"):
                    o1, o2 = st.columns(2)
                    o1.markdown(f"**Article:** `{row['article_id']}`")
                    o1.markdown(f"**Last Updated:** {row['article_last_updated']}")
                    o2.markdown(f"**Changelog:** {row['changelog_version']} ({row['changelog_date']})")
                    o2.metric("Semantic Overlap", f"{row['similarity']:.0%}")
                    st.markdown(f"**Changelog excerpt:** _{row['changelog_snippet']}_")
                    art = kb[kb["article_id"] == row["article_id"]]
                    if not art.empty:
                        st.caption("Current content: " + art.iloc[0]["content"])


# ════════════════════════════════════════════════════════════════════
# TAB 5 — RETRIEVAL QUALITY
# ════════════════════════════════════════════════════════════════════
with t5:
    st.markdown('<p class="section-title">Retrieval Quality Evaluation</p>', unsafe_allow_html=True)
    poor = retrieval.get("low_quality_retrievals", pd.DataFrame())

    fig6 = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=precision_pct,
        delta={"reference": 80, "valueformat": ".1f"},
        title={"text": "Retrieval Precision@1", "font": {"size": 20}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#34d399" if p1 >= 0.80 else "#f87171"},
            "steps": [
                {"range": [0, 50],  "color": "rgba(239,68,68,0.15)"},
                {"range": [50, 80], "color": "rgba(251,191,36,0.15)"},
                {"range": [80,100], "color": "rgba(52,211,153,0.15)"},
            ],
            "threshold": {"line": {"color":"#a78bfa","width":3}, "thickness":0.75, "value":80},
        },
        number={"suffix": "%"},
    ))
    fig6.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=300)

    g1, g2 = st.columns([1, 1])
    with g1:
        st.plotly_chart(fig6, use_container_width=True)
    with g2:
        st.markdown("### Summary")
        total_resolved = int(logs["resolved"].sum())
        st.metric("Resolved Conversations", total_resolved)
        st.metric("Precision@1", f"{precision_pct}%",
                  delta=f"{(p1 - 0.80)*100:+.1f}% vs target")
        st.metric("Poor Retrievals", len(poor))
        st.metric("Escalation Rate", f"{escalation_pct}%")

    if not poor.empty:
        st.markdown("### 🔍 Low-Quality Retrieval Examples")
        poor_disp = poor[["conv_id","query","retrieved_article","similarity"]].rename(columns={
                "conv_id":"Conv ID","query":"Query",
                "retrieved_article":"Retrieved Article","similarity":"Sim Score"
            })
        html_table = poor_disp.to_html(index=False, escape=False, classes="custom-table")
        st.markdown(f'<style>.custom-table {{width: 100%; border-collapse: collapse; margin-top: 10px; color: #e2e8f0; font-size: 0.9em;}} .custom-table th, .custom-table td {{border: 1px solid rgba(255,255,255,0.1); padding: 8px; text-align: left;}} .custom-table th {{background-color: rgba(255,255,255,0.05);}}</style>{html_table}', unsafe_allow_html=True)
    else:
        st.success("✅ All retrievals met the quality threshold.")
