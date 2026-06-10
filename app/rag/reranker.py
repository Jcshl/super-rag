"""检索结果重排序：优先 Cross-Encoder，否则用现有向量模型二次打分。"""

from __future__ import annotations

import os
from pathlib import Path

from app.config import settings
from app.rag.embeddings import _is_valid_local_model

_cross_encoder = None
_cross_encoder_failed = False


def _resolve_rerank_model_dir() -> Path:
    raw = settings.rerank_model_dir
    if raw.is_absolute():
        return raw
    return settings.project_root / raw


def _load_cross_encoder():
    global _cross_encoder, _cross_encoder_failed
    if _cross_encoder is not None:
        return _cross_encoder
    if _cross_encoder_failed:
        return None

    local_dir = _resolve_rerank_model_dir()
    if not _is_valid_local_model(local_dir):
        _cross_encoder_failed = True
        return None

    try:
        from sentence_transformers import CrossEncoder

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        _cross_encoder = CrossEncoder(str(local_dir), local_files_only=True)
        return _cross_encoder
    except Exception:
        _cross_encoder_failed = True
        return None


def _rerank_cross_encoder(question: str, hits: list[dict], top_k: int) -> list[dict]:
    model = _load_cross_encoder()
    if model is None:
        return []

    max_len = settings.rerank_max_chunk_chars
    pairs = [[question, (h.get("text") or "")[:max_len]] for h in hits]
    scores = model.predict(pairs, show_progress_bar=False)

    ranked = []
    for hit, score in zip(hits, scores):
        item = dict(hit)
        item["vector_score"] = item.get("score")
        item["rerank_score"] = float(score)
        item["score"] = float(score)
        item["rerank_method"] = "cross_encoder"
        ranked.append(item)

    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def _rerank_bi_encoder(question: str, hits: list[dict], embedder, top_k: int) -> list[dict]:
    if not hits:
        return []

    texts = [h.get("text", "") for h in hits]
    q_emb = embedder.encode(question, normalize_embeddings=True, show_progress_bar=False)
    d_emb = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    import numpy as np

    scores = np.dot(d_emb, q_emb)

    ranked = []
    for hit, score in zip(hits, scores):
        item = dict(hit)
        item["vector_score"] = item.get("score")
        item["rerank_score"] = float(score)
        item["score"] = float(score)
        item["rerank_method"] = "bi_encoder"
        ranked.append(item)

    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def rerank_hits(
    question: str,
    hits: list[dict],
    *,
    top_k: int,
    embedder=None,
) -> list[dict]:
    """
    对向量召回候选重排并截断到 top_k。
    未启用 rerank 时原样截断。
    """
    if not hits:
        return []

    if not settings.rerank_enabled:
        return hits[:top_k]

    k = min(top_k, len(hits))

    if settings.rerank_use_cross_encoder:
        cross_ranked = _rerank_cross_encoder(question, hits, k)
        if cross_ranked:
            return cross_ranked

    if embedder is None:
        return hits[:k]

    return _rerank_bi_encoder(question, hits, embedder, k)
