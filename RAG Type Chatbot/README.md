# AI-Powered RAG Knowledge Base Quality Auditor

An intelligent, data-driven system designed to audit, analyze, and automatically recommend fixes for Knowledge Bases (KB) used in Retrieval-Augmented Generation (RAG) chatbots.

## The Problem
RAG systems rely heavily on the quality of their underlying documents. If a KB contains outdated, duplicate, or contradictory information—or if it simply lacks coverage for what users are asking—the chatbot will inevitably hallucinate or escalate to human agents.

## The Solution
This system ingests KB articles, system changelogs, user queries, escalations, and feedback, and runs them through a Semantic AI Engine to detect structural and content-based issues. 

It provides an interactive **Streamlit Dashboard** that ranks articles by a calculated **Quality Impact Score** and recommends specific, actionable fixes (e.g., "Merge", "Update", "Create New").

---

## 🏗️ Architecture & Features

### 1. Hybrid Semantic Engine (`core/semantics.py`)
- **Primary**: Uses `sentence-transformers/all-MiniLM-L6-v2` to capture deep semantic embeddings.
- **Fallback**: Gracefully falls back to a pure-Python TF-IDF + Cosine Similarity engine if the environment blocks compiled C-extensions (like `torch` or `scikit-learn` DLLs).

### 2. Explicit Quality Detection Modules (`core/detectors.py`)
- **Duplicate & Contradiction Detection**: Generates a pairwise semantic similarity matrix to flag redundant or conflicting articles.
- **Time-based Outdated Detection**: Embeds system changelogs and compares them to the KB corpus. If an article is semantically similar to a changelog but its `last_updated` timestamp is older than the changelog, it is flagged for an update.
- **Explicit Coverage Gap Detection**: 
  1. Clusters failed/escalated user queries using K-Means.
  2. Computes the centroid of each cluster.
  3. Compares the centroid to existing KB embeddings to identify missing topics.

### 4. Metrics & Evaluation (`core/evaluation.py`)
Calculates critical RAG system metrics:
- **Retrieval Accuracy (Precision@1 proxy)**
- **System Escalation Rate**
- **Hallucination Proxy Rate**

---

## 🚀 How to Run

**Using the Setup Script (Windows):**
1. Double click `setup.bat`. This will automatically create a virtual environment, install the dependencies, and launch the dashboard.

**Manual Installation:**
```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the dashboard
streamlit run app.py
```

## 📸 Dashboard Preview

*The app runs on localhost:8501 and provides a rich, dark-themed UI featuring Plotly visualizations and actionable data tables.*

1. **Overview Tab**: High-level KPIs and charts showing the distribution of issues.
2. **Audit & Recommendations**: A prioritized to-do list for content editors based on Quality Impact Scores.
3. **Coverage Gaps**: Bubble charts visualizing clusters of missing topics based on user demand.
4. **Duplicates & Outdated**: Side-by-side semantic comparisons for quick resolution.
5. **Retrieval Quality**: Deep-dives into specific queries where the retrieval engine failed.
