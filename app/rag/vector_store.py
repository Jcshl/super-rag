from __future__ import annotations

import hashlib
import re

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.rag.embeddings import load_embedding_model

# Chroma 元数据字段（值须为 str / int / float / bool）
CHUNK_METADATA_KEYS = (
    "source",
    "year",
    "subject",
    "doc_type",
    "material_id",
    "question_no",
    "parent_id",
    "chunk_index",
    "chunk_role",  # parent | child，为后续 Parent-Child 检索预留
    "section_index",
    "related_material_ids",
)


class ExamVectorStore:
    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self._embedder: SentenceTransformer | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = load_embedding_model()
        return self._embedder

    def _collection_name(self, collection_id: str) -> str:
        ascii_slug = re.sub(r"[^a-zA-Z0-9._-]", "_", collection_id).strip("._-")
        if len(ascii_slug) >= 3 and ascii_slug[0].isalnum():
            return f"exam_{ascii_slug[:120]}"
        digest = hashlib.sha256(collection_id.encode("utf-8")).hexdigest()[:24]
        return f"exam_{digest}"

    def get_collection(self, collection_id: str) -> Collection:
        return self._client.get_or_create_collection(
            name=self._collection_name(collection_id),
            metadata={"collection_id": collection_id},
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedder.encode(texts, show_progress_bar=False)
        return vectors.tolist()

    @staticmethod
    def _build_metadata(chunk: dict) -> dict:
        meta: dict = {}
        for key in CHUNK_METADATA_KEYS:
            value = chunk.get(key, "")
            if value is None or value == "":
                continue
            if key == "chunk_index":
                meta[key] = int(value)
            elif key == "section_index":
                meta[key] = int(value)
            else:
                meta[key] = str(value)
        return meta

    def upsert_chunks(
        self,
        collection_id: str,
        chunks: list[dict],
    ) -> int:
        if not chunks:
            return 0

        collection = self.get_collection(collection_id)
        try:
            self._client.delete_collection(collection.name)
        except Exception:
            pass
        collection = self.get_collection(collection_id)

        ids = [
            f"{collection_id}_{c['source']}_{c['chunk_index']}"
            for c in chunks
        ]
        texts = [c["text"] for c in chunks]
        metadatas = [self._build_metadata(c) for c in chunks]
        embeddings = self.embed(texts)

        batch_size = 64
        for i in range(0, len(ids), batch_size):
            collection.add(
                ids=ids[i : i + batch_size],
                documents=texts[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
            )
        return len(chunks)

    def query(
        self,
        collection_id: str,
        question: str,
        top_k: int,
        *,
        where: dict | None = None,
    ) -> list[dict]:
        collection = self.get_collection(collection_id)
        if collection.count() == 0:
            return []

        query_embedding = self.embed([question])[0]
        query_kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        result = collection.query(**query_kwargs)

        hits: list[dict] = []
        for doc, meta, dist in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hit = {
                "text": doc,
                "source": meta.get("source", ""),
                "score": 1 - dist,
            }
            for key in CHUNK_METADATA_KEYS:
                if key in meta:
                    hit[key] = meta[key]
            hits.append(hit)
        return hits

    def list_material_body_chunks(self, collection_id: str) -> list[dict]:
        """返回集合内全部阅读材料正文 chunk（含 material_id，不含题干块）。"""
        collection = self.get_collection(collection_id)
        if collection.count() == 0:
            return []

        result = collection.get(
            where={"doc_type": "material"},
            include=["documents", "metadatas"],
        )

        hits: list[dict] = []
        for doc, meta in zip(result["documents"], result["metadatas"]):
            if not meta.get("material_id"):
                continue
            hit = {
                "text": doc,
                "source": meta.get("source", ""),
                "score": 1.0,
            }
            for key in CHUNK_METADATA_KEYS:
                if key in meta:
                    hit[key] = meta[key]
            hits.append(hit)
        return hits
