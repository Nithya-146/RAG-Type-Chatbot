"""
core/data_gen.py
────────────────
Synthetic data generator for the RAG KB Quality Auditor.

Generates realistic mock data with deliberately planted issues:
  - Duplicate / near-duplicate KB articles
  - Outdated articles whose content conflicts with a recent changelog
  - Coverage gaps (user queries that no article can answer)
  - Low / high user-feedback signals
  - Escalation records
"""

import random
import uuid
from datetime import datetime, timedelta
from typing import Dict, List

import pandas as pd

random.seed(42)

# ─────────────────────────────────────────────
# Article topic templates
# ─────────────────────────────────────────────
TOPICS = [
    {
        "topic": "Password Reset",
        "category": "Account Management",
        "content": (
            "To reset your password, navigate to the login page and click 'Forgot Password'. "
            "Enter your registered email address. You will receive a reset link within 5 minutes. "
            "The link expires after 24 hours. After resetting, you must log out of all active sessions."
        ),
    },
    {
        "topic": "Password Recovery",          # intentional duplicate of above
        "category": "Account Management",
        "content": (
            "If you have forgotten your password, go to the login screen and select 'Forgot Password'. "
            "Provide your email and a password reset link will arrive in your inbox shortly. "
            "The reset link is valid for 24 hours. Please sign out from all devices after completion."
        ),
    },
    {
        "topic": "Billing & Invoice Download",
        "category": "Billing",
        "content": (
            "Invoices can be downloaded from the Billing section of your account dashboard. "
            "Go to Settings → Billing → Invoice History. Click the download icon next to any invoice. "
            "Invoices are available for the past 12 months."
        ),
    },
    {
        "topic": "Subscription Plans",
        "category": "Billing",
        "content": (
            "We offer three plans: Free, Pro ($19/month), and Enterprise ($99/month). "      # ← outdated price
            "The Pro plan includes 50 GB storage and priority support. "
            "Enterprise includes unlimited storage, SSO, and a dedicated account manager."
        ),
    },
    {
        "topic": "Two-Factor Authentication Setup",
        "category": "Security",
        "content": (
            "Enable 2FA by going to Settings → Security → Two-Factor Authentication. "
            "We support authenticator apps (Google Authenticator, Authy) and SMS. "
            "Once enabled, you will be prompted for a 6-digit code at every login."
        ),
    },
    {
        "topic": "API Rate Limits",
        "category": "Developer",
        "content": (
            "The default API rate limit is 100 requests per minute per API key. "
            "Enterprise accounts receive 1,000 requests per minute. "
            "Exceeding the rate limit returns a 429 Too Many Requests response."
        ),
    },
    {
        "topic": "Data Export",
        "category": "Data Management",
        "content": (
            "You can export your data in CSV or JSON format from Settings → Data → Export. "
            "Large exports are queued and you will receive an email with a download link. "
            "Export links expire after 48 hours."
        ),
    },
    {
        "topic": "Webhook Configuration",
        "category": "Developer",
        "content": (
            "Webhooks can be configured under Settings → Integrations → Webhooks. "
            "Provide a valid HTTPS endpoint URL. Supported events include user.created, "
            "order.completed, and payment.failed. Retry logic will attempt delivery 3 times."
        ),
    },
    {
        "topic": "Refund Policy",
        "category": "Billing",
        "content": (
            "Refunds are available within 30 days of purchase for annual subscriptions. "
            "Monthly subscriptions are non-refundable. To request a refund, contact support "
            "with your order ID. Processing takes 5–10 business days."
        ),
    },
    {
        "topic": "Single Sign-On (SSO) Configuration",
        "category": "Security",
        "content": (
            "SSO is available on the Enterprise plan. We support SAML 2.0 and OAuth 2.0 providers. "
            "To configure, go to Settings → Security → SSO and upload your IdP metadata XML. "
            "Test the connection before enabling SSO to avoid lockouts."
        ),
    },
]

# Changelog entries — some deliberately conflict with existing articles
CHANGELOGS = [
    {
        "date": "2024-03-01",
        "version": "v4.2.0",
        "change": (
            "Updated subscription pricing: Pro plan is now $29/month (was $19/month). "
            "Enterprise plan remains at $99/month. Grandfathered users retain old pricing until 2025-01-01."
        ),
    },
    {
        "date": "2024-02-15",
        "version": "v4.1.5",
        "change": (
            "API rate limits increased: Free tier now 200 req/min, Pro tier 500 req/min, "
            "Enterprise tier 2,000 req/min."
        ),
    },
    {
        "date": "2024-01-20",
        "version": "v4.1.0",
        "change": (
            "Password reset links now expire after 1 hour instead of 24 hours for security compliance."
        ),
    },
    {
        "date": "2024-04-01",
        "version": "v4.3.0",
        "change": (
            "Added support for hardware security keys (FIDO2/WebAuthn) as a 2FA option alongside "
            "authenticator apps and SMS."
        ),
    },
]

# User queries that have no corresponding KB article (coverage gaps)
GAP_QUERIES = [
    "How do I transfer my account to another email address?",
    "Can I share my account with a team member?",
    "What happens to my data when I downgrade my plan?",
    "How do I set up a custom domain for my account?",
    "Is there an offline mode available?",
    "How can I bulk-import users via CSV?",
    "What is the maximum file size for uploads?",
    "Can I schedule automated reports?",
    "How do I enable audit logs for my organisation?",
    "What SLA uptime guarantee does the Enterprise plan provide?",
]

# ─────────────────────────────────────────────
# Generator functions
# ─────────────────────────────────────────────

def _random_date(start_days_ago: int = 180, end_days_ago: int = 0) -> str:
    base = datetime.now()
    delta = random.randint(end_days_ago, start_days_ago)
    return (base - timedelta(days=delta)).strftime("%Y-%m-%d")


def generate_kb_articles() -> pd.DataFrame:
    """Return a DataFrame of knowledge-base articles with planted issues."""
    rows = []
    for i, t in enumerate(TOPICS):
        rows.append(
            {
                "article_id": f"KB-{1000 + i:04d}",
                "title": t["topic"],
                "category": t["category"],
                "content": t["content"],
                "created_date": _random_date(365, 90),
                "last_updated": _random_date(90, 0),
                "author": random.choice(
                    ["alice@company.com", "bob@company.com", "carol@company.com"]
                ),
            }
        )
    return pd.DataFrame(rows)


def generate_conversation_logs(n: int = 200) -> pd.DataFrame:
    """Simulate chatbot conversation logs with user queries and outcomes."""
    article_titles = [t["topic"] for t in TOPICS]
    rows = []
    for _ in range(n):
        topic = random.choice(article_titles + GAP_QUERIES)
        resolved = random.random() > 0.35  # 35 % unresolved
        rows.append(
            {
                "conv_id": str(uuid.uuid4())[:8],
                "query": f"How do I {topic.lower()}?" if "?" not in topic else topic,
                "retrieved_article": random.choice(article_titles) if resolved else None,
                "resolved": resolved,
                "timestamp": _random_date(60, 0),
                "session_duration_s": random.randint(20, 300),
            }
        )
    return pd.DataFrame(rows)


def generate_escalation_records(logs: pd.DataFrame) -> pd.DataFrame:
    """Derive escalation records from unresolved conversation logs."""
    unresolved = logs[~logs["resolved"]].copy()
    unresolved = unresolved.rename(columns={"conv_id": "escalation_id"})
    unresolved["escalation_reason"] = unresolved["query"].apply(
        lambda q: random.choice(
            ["No relevant article found", "Article outdated", "Contradictory information", "Incomplete answer"]
        )
    )
    unresolved["priority"] = unresolved["query"].apply(
        lambda _: random.choices(["Low", "Medium", "High"], weights=[30, 50, 20])[0]
    )
    return unresolved[["escalation_id", "query", "escalation_reason", "priority", "timestamp"]]


def generate_user_feedback(n: int = 150) -> pd.DataFrame:
    """Simulate user ratings (1–5) and comments for KB articles."""
    article_ids = [f"KB-{1000 + i:04d}" for i in range(len(TOPICS))]
    comments_pos = [
        "Very helpful!", "Solved my issue quickly.", "Clear and concise.", "Great article."
    ]
    comments_neg = [
        "This information seems outdated.", "The steps don't work anymore.",
        "Very confusing, didn't help.", "Prices mentioned are wrong.",
        "The link is broken.", "Missing important steps."
    ]
    rows = []
    for _ in range(n):
        rating = random.choices([1, 2, 3, 4, 5], weights=[15, 20, 15, 30, 20])[0]
        rows.append(
            {
                "feedback_id": str(uuid.uuid4())[:8],
                "article_id": random.choice(article_ids),
                "rating": rating,
                "comment": random.choice(comments_neg if rating <= 2 else comments_pos),
                "timestamp": _random_date(30, 0),
            }
        )
    return pd.DataFrame(rows)


def generate_changelogs() -> pd.DataFrame:
    """Return structured changelog entries."""
    return pd.DataFrame(CHANGELOGS)


def generate_gap_queries() -> List[str]:
    """Return the list of queries with no KB coverage."""
    return GAP_QUERIES


def load_all_data() -> Dict[str, object]:
    """Convenience: generate and return all data sources at once."""
    kb = generate_kb_articles()
    logs = generate_conversation_logs(200)
    escalations = generate_escalation_records(logs)
    feedback = generate_user_feedback(150)
    changelogs = generate_changelogs()
    gap_queries = generate_gap_queries()

    return {
        "kb": kb,
        "logs": logs,
        "escalations": escalations,
        "feedback": feedback,
        "changelogs": changelogs,
        "gap_queries": gap_queries,
    }
