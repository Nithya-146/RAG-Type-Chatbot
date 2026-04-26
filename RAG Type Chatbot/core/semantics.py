"""
core/semantics.py
──────────────────
Semantic Engine (Hybrid)

Primary:  sentence-transformers/all-MiniLM-L6-v2 (Dense semantic embeddings)
Fallback: Pure-Python TF-IDF + K-Means (If native extensions are blocked)
"""

import math
import re
import string
import logging
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd

# ── Feature Flag ──────────────────────────────────────────────────────────────
# We attempt to import PyTorch and sentence-transformers.
# If blocked by Application Control or missing, we gracefully fall back.
ENGINE_MODE = "TF-IDF (Fallback)"
_st_model = None

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.cluster import KMeans as SKKMeans
    
    ENGINE_MODE = "Sentence Transformers (Primary)"
except ImportError:
    pass


# ═════════════════════════════════════════════════════════════════════════════
# ENGINE 1: SENTENCE TRANSFORMERS (PRIMARY)
# ═════════════════════════════════════════════════════════════════════════════

def _get_st_model():
    global _st_model
    if _st_model is None:
        _st_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _st_model

if ENGINE_MODE == "Sentence Transformers (Primary)":

    class MatrixWrapper:
        """Lightweight wrapper around a numpy array to unify the API."""
        def __init__(self, arr: np.ndarray):
            self.arr = arr
        def __len__(self):
            return len(self.arr)
        def __getitem__(self, idx):
            return self.arr[idx]

    # Type aliases for external modules
    _SparseMatrix = MatrixWrapper

    def reset_pipeline() -> None:
        pass  # No-op for transformers, model is pre-trained

    def embed_texts(texts: List[str], **kwargs) -> _SparseMatrix:
        if not texts:
            return MatrixWrapper(np.array([]))
        model = _get_st_model()
        embs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return MatrixWrapper(embs)

    def similarity_matrix(embeddings: _SparseMatrix) -> List[List[float]]:
        mat = cosine_similarity(embeddings.arr)
        return mat.tolist()

    def cosine_rows(A: _SparseMatrix, B: _SparseMatrix) -> List[List[float]]:
        mat = cosine_similarity(A.arr, B.arr)
        return mat.tolist()

    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def _dense_cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def embed_kb(kb: pd.DataFrame) -> _SparseMatrix:
        texts = kb["embed_text"].tolist()
        return embed_texts(texts)

    def embed_queries(queries: List[str]) -> _SparseMatrix:
        return embed_texts(queries)

    def kmeans(embeddings: _SparseMatrix, k: int, **kwargs) -> Tuple[List[int], List[Any]]:
        n = len(embeddings)
        k = min(k, n)
        if k == 0:
            return [], []
        km = SKKMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = km.fit_predict(embeddings.arr)
        centroids = km.cluster_centers_
        return labels.tolist(), list(centroids)

    # For external threshold access
    DUPLICATE_THRESHOLD = 0.85
    OUTDATED_THRESHOLD = 0.65
    GAP_COVERAGE_THRESHOLD = 0.45
    RETRIEVAL_THRESHOLD = 0.55


# ═════════════════════════════════════════════════════════════════════════════
# ENGINE 2: PURE-PYTHON TF-IDF (FALLBACK)
# ═════════════════════════════════════════════════════════════════════════════
else:
    Vector = Dict[str, float]
    DenseVec = List[float]

    _idf: Dict[str, float] = {}
    _vocab: List[str] = []
    _fitted: bool = False

    def reset_pipeline() -> None:
        global _idf, _vocab, _fitted
        _idf, _vocab, _fitted = {}, [], False

    _STOP = {"a","an","the","and","or","but","in","on","at","to","for","of","with",
             "is","it","be","as","by","from","that","this","was","are","have","has",
             "not","can","will","do","if","we","you","your","my","our","their","i",
             "he","she","they","so","its","all","been","had","me","him","her","us"}

    def _tokenise(text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        tokens = [t for t in text.split() if t not in _STOP and len(t) > 1]
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
        return tokens + bigrams

    def _fit_idf(corpus: List[str]) -> None:
        global _idf, _vocab, _fitted
        N = len(corpus)
        df: Dict[str, int] = defaultdict(int)
        for doc in corpus:
            for t in set(_tokenise(doc)): df[t] += 1
        _idf = {t: math.log((N + 1) / (cnt + 1)) + 1.0 for t, cnt in df.items()}
        _vocab = sorted(_idf.keys())
        _fitted = True

    def _tf_idf_vector(text: str) -> Vector:
        tokens = _tokenise(text)
        if not tokens: return {}
        tf = Counter(tokens)
        max_tf = max(tf.values())
        vec: Vector = {}
        for t, cnt in tf.items():
            if t in _idf: vec[t] = (cnt / max_tf) * _idf[t]
        return vec

    def _l2_norm(vec: Vector) -> float:
        return math.sqrt(sum(v * v for v in vec.values())) or 1.0

    def _normalise(vec: Vector) -> Vector:
        norm = _l2_norm(vec)
        return {t: v / norm for t, v in vec.items()}

    def _cosine(a: Vector, b: Vector) -> float:
        if not a or not b: return 0.0
        if len(a) > len(b): a, b = b, a
        return sum(a[t] * b[t] for t in a if t in b)

    class _SparseMatrix:
        def __init__(self, sparse_vecs: List[Vector]):
            self.vecs = sparse_vecs
        def __len__(self): return len(self.vecs)
        def __getitem__(self, idx): return self.vecs[idx]

    def embed_texts(texts: List[str], **kwargs) -> _SparseMatrix:
        global _fitted
        if not _fitted and texts: _fit_idf(texts)
        return _SparseMatrix([_normalise(_tf_idf_vector(t)) for t in texts])

    def similarity_matrix(embeddings: _SparseMatrix) -> List[List[float]]:
        n = len(embeddings)
        mat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            mat[i][i] = 1.0
            for j in range(i + 1, n):
                s = _cosine(embeddings[i], embeddings[j])
                mat[i][j], mat[j][i] = s, s
        return mat

    def cosine_rows(A: _SparseMatrix, B: _SparseMatrix) -> List[List[float]]:
        return [[_cosine(a, b) for b in B.vecs] for a in A.vecs]

    def embed_kb(kb: pd.DataFrame) -> _SparseMatrix:
        return embed_texts(kb["embed_text"].tolist())

    def embed_queries(queries: List[str]) -> _SparseMatrix:
        return embed_texts(queries)

    def _to_dense(vec: Vector, vocab: List[str]) -> DenseVec:
        return [vec.get(t, 0.0) for t in vocab]

    def _dense_cosine(a: DenseVec, b: DenseVec) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        n1 = math.sqrt(sum(x * x for x in a)) or 1.0
        n2 = math.sqrt(sum(x * x for x in b)) or 1.0
        return dot / (n1 * n2)

    def kmeans(embeddings: _SparseMatrix, k: int, **kwargs) -> Tuple[List[int], List[DenseVec]]:
        import random
        random.seed(42)
        n = len(embeddings)
        k = min(k, n)
        if k == 0: return [], []
        
        vocab = _vocab
        dense = [_to_dense(embeddings[i], vocab) for i in range(n)]
        dim = len(vocab)
        centroids = [list(dense[i]) for i in random.sample(range(n), k)]
        labels = [0] * n
        
        for _ in range(30):
            new_labels = []
            for i in range(n):
                sims = [_dense_cosine(dense[i], c) for c in centroids]
                new_labels.append(sims.index(max(sims)))
            if new_labels == labels: break
            labels = new_labels

            new_cents = [[0.0] * dim for _ in range(k)]
            counts = [0] * k
            for i, lbl in enumerate(labels):
                new_cents[lbl] = [a + b for a, b in zip(new_cents[lbl], dense[i])]
                counts[lbl] += 1
            for c in range(k):
                if counts[c] > 0:
                    centroids[c] = [x / counts[c] for x in new_cents[c]]
        return labels, centroids

    # For external threshold access
    DUPLICATE_THRESHOLD = 0.70
    OUTDATED_THRESHOLD = 0.35
    GAP_COVERAGE_THRESHOLD = 0.25
    RETRIEVAL_THRESHOLD = 0.30

# Expose a helper to extract vocab indices for dense cosine inside gap analysis
def _get_kb_dense(kb_embeddings, j):
    if ENGINE_MODE == "Sentence Transformers (Primary)":
        return kb_embeddings[j]
    else:
        return _to_dense(kb_embeddings[j], _vocab)
