"""基于关键词的 RAG 检索评测指标。"""

from __future__ import annotations


def _normalize(text: str) -> str:
    return text.lower().replace(" ", "")


def keyword_in_text(keyword: str, text: str) -> bool:
    return _normalize(keyword) in _normalize(text)


def keywords_in_text(keywords: list[str], text: str, *, match_any: bool = True) -> list[str]:
    matched = [kw for kw in keywords if keyword_in_text(kw, text)]
    if match_any:
        return matched
    return matched if len(matched) == len(keywords) else []


def hit_at_k(
    hits: list[dict],
    keywords: list[str],
    k: int,
) -> bool:
    """Hit@K：top-K 中是否至少有一个片段包含任一期望关键词。"""
    for hit in hits[:k]:
        if keywords_in_text(keywords, hit.get("text", "")):
            return True
    return False


def recall_at_k(
    hits: list[dict],
    keywords: list[str],
    k: int,
) -> float:
    """Recall@K（关键词版）：期望关键词中有多少比例在 top-K 并集中出现。"""
    if not keywords:
        return 0.0
    found: set[str] = set()
    for hit in hits[:k]:
        for kw in keywords:
            if keyword_in_text(kw, hit.get("text", "")):
                found.add(kw)
    return len(found) / len(keywords)


def reciprocal_rank(hits: list[dict], keywords: list[str]) -> float:
    """MRR：第一个命中关键词的片段的排名倒数。"""
    for i, hit in enumerate(hits, start=1):
        if keywords_in_text(keywords, hit.get("text", "")):
            return 1.0 / i
    return 0.0


def first_hit_rank(hits: list[dict], keywords: list[str]) -> int | None:
    for i, hit in enumerate(hits, start=1):
        if keywords_in_text(keywords, hit.get("text", "")):
            return i
    return None


def keyword_coverage_in_top_k(
    hits: list[dict],
    keywords: list[str],
    k: int,
) -> float:
    return recall_at_k(hits, keywords, k)


def source_hit_at_k(
    hits: list[dict],
    expected_sources: list[str],
    k: int,
) -> bool | None:
    """期望来源子串是否出现在 top-K 的 source 字段中。无期望来源时返回 None。"""
    if not expected_sources:
        return None
    for hit in hits[:k]:
        source = hit.get("source", "")
        if any(sub in source for sub in expected_sources):
            return True
    return False
