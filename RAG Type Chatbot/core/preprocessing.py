"""
core/preprocessing.py  —  pure-Python text cleaning utilities
"""

import re
import string
import unicodedata
from typing import List

import pandas as pd


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: str) -> str:
    text = clean_text(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def preprocess_kb(kb: pd.DataFrame) -> pd.DataFrame:
    kb = kb.copy()
    kb["clean_content"] = kb["content"].apply(clean_text)
    kb["clean_title"]   = kb["title"].apply(clean_text)
    kb["embed_text"]    = kb["clean_title"] + ". " + kb["clean_content"]
    return kb


def preprocess_queries(queries: List[str]) -> List[str]:
    return [clean_text(q) for q in queries]


def preprocess_changelogs(changelogs: pd.DataFrame) -> pd.DataFrame:
    cl = changelogs.copy()
    cl["clean_change"] = cl["change"].apply(clean_text)
    return cl
