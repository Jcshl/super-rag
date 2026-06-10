from pathlib import Path
import re

from app.config import settings
from app.rag.chunker import (
    chunk_documents,
    infer_related_material_ids,
    normalize_question_no,
    parse_related_material_ids,
)
from app.rag.document_loader import SUPPORTED_SUFFIXES, load_exam_documents
from app.rag.reranker import rerank_hits
from app.rag.vector_store import ExamVectorStore

_ANSWER_QUERY = re.compile(r"参考答案|标准答案|范文|答案解析|答案说明")
_MATERIAL_QUERY = re.compile(r"材料|给定资料|给定材料|阅读原文|阅读材料|资料原文")
_QUESTION_NO_QUERY = re.compile(r"第([一二三四五六七八九十百零\d]+)题")
_MATERIAL_ID_QUERY = re.compile(r"材料\s*([一二三四五六七八九十百零\d]+)")
_MATERIAL_RANGE_QUERY = re.compile(
    r"(?:材料|给定资料)\s*([一二三四五六七八九十百零\d]+)\s*[～~\-至到]\s*([一二三四五六七八九十百零\d]+)"
)


_ALL_MATERIALS_QUERY = re.compile(
    r"所有材料|全部材料|每一.?材料|各份材料|材料全文|所有.?材料|全部.?材料"
)


def extract_material_ids(search_query: str) -> list[str]:
    """从 query 中提取全部材料编号，如「材料3和材料4」→ ['3','4']，「材料1-7」→ ['1'…'7']。"""
    ids: list[str] = []

    for match in _MATERIAL_RANGE_QUERY.finditer(search_query):
        start = int(normalize_question_no(match.group(1)))
        end = int(normalize_question_no(match.group(2)))
        if start > end:
            start, end = end, start
        for num in range(start, end + 1):
            mid = str(num)
            if mid not in ids:
                ids.append(mid)

    for match in _MATERIAL_ID_QUERY.finditer(search_query):
        mid = normalize_question_no(match.group(1))
        if mid and mid not in ids:
            ids.append(mid)
    return ids


def is_all_materials_query(search_query: str) -> bool:
    """是否为「所有/全部材料」或未指定编号的全量材料原文请求。"""
    if _ALL_MATERIALS_QUERY.search(search_query):
        return True
    if not extract_material_ids(search_query) and not _QUESTION_NO_QUERY.search(
        search_query
    ):
        if re.search(r"材料.*原文|原文.*材料|阅读材料", search_query):
            return True
    return False


class RAGService:
    def __init__(self) -> None:
        self._store = ExamVectorStore()

    def list_collections(self) -> list[dict]:
        base = settings.exams_dir
        collections: list[dict] = []
        if not base.exists():
            return collections
        for path in sorted(base.iterdir()):
            if (
                not path.is_dir()
                or path.name.startswith(".")
                or path.name.startswith("_")
                or path.name == "raw"
            ):
                continue
            doc_count = sum(
                1
                for f in path.rglob("*")
                if f.is_file()
                and f.suffix.lower() in SUPPORTED_SUFFIXES
                and f.name != "meta.json"
            )
            collections.append(
                {
                    "id": path.name,
                    "name": path.name,
                    "doc_count": doc_count,
                }
            )
        return collections

    def collection_dir(self, collection_id: str) -> Path:
        return settings.exams_dir / collection_id

    def index_collection(self, collection_id: str) -> dict:
        coll_dir = self.collection_dir(collection_id)
        if not coll_dir.is_dir():
            return {
                "collection_id": collection_id,
                "chunks": 0,
                "error": "考题集合文件夹不存在",
            }

        docs = load_exam_documents(coll_dir)
        chunks = chunk_documents(
            docs,
            settings.chunk_size,
            settings.chunk_overlap,
        )
        count = self._store.upsert_chunks(collection_id, chunks)
        return {
            "collection_id": collection_id,
            "documents": len(docs),
            "chunks": count,
        }

    def index_all(self) -> list[dict]:
        return [self.index_collection(c["id"]) for c in self.list_collections()]

    def retrieve(
        self,
        collection_id: str,
        question: str,
        top_k: int | None = None,
        *,
        where: dict | None = None,
    ) -> list[dict]:
        k = top_k if top_k is not None else settings.top_k
        if settings.rerank_enabled:
            candidate_k = max(k, settings.retrieve_candidates)
        else:
            candidate_k = k

        hits = self._store.query(collection_id, question, candidate_k, where=where)
        if not hits or not settings.rerank_enabled:
            return hits[:k]

        return rerank_hits(
            question,
            hits,
            top_k=k,
            embedder=self._store.embedder,
        )

    def retrieve_for_chat(
        self,
        collection_id: str,
        search_query: str,
        top_k: int | None = None,
        *,
        raw_message: str = "",
    ) -> list[dict]:
        """面向对话的检索：答案/材料类 query 走专用召回策略。"""
        k = top_k if top_k is not None else settings.top_k
        route_text = (
            f"{raw_message}\n{search_query}" if raw_message else search_query
        )
        if _MATERIAL_QUERY.search(route_text):
            return self._retrieve_material(
                collection_id, search_query, k, route_text=route_text
            )
        if _ANSWER_QUERY.search(route_text):
            return self._retrieve_answer(collection_id, search_query, k)
        return self.retrieve(collection_id, search_query, top_k=k)

    def _retrieve_answer(
        self,
        collection_id: str,
        search_query: str,
        k: int,
    ) -> list[dict]:
        question_match = _QUESTION_NO_QUERY.search(search_query)
        answer_k = k if question_match else settings.answer_top_k
        where: dict = {"doc_type": "answer"}
        if question_match:
            question_no = normalize_question_no(question_match.group(1))
            where = {
                "$and": [
                    {"doc_type": "answer"},
                    {"question_no": question_no},
                ]
            }

        hits = self.retrieve(
            collection_id,
            search_query,
            top_k=answer_k,
            where=where,
        )
        if not hits and question_match:
            hits = self.retrieve(
                collection_id,
                search_query,
                top_k=answer_k,
                where={"doc_type": "answer"},
            )
        if not hits:
            hits = self.retrieve(collection_id, search_query, top_k=k)

        return self._order_hits(hits)

    def _retrieve_material(
        self,
        collection_id: str,
        search_query: str,
        k: int,
        *,
        route_text: str = "",
    ) -> list[dict]:
        routing = route_text or search_query
        if is_all_materials_query(routing):
            hits = self._store.list_material_body_chunks(collection_id)
            if hits:
                return self._order_hits(hits)

        material_ids = extract_material_ids(routing)
        question_match = _QUESTION_NO_QUERY.search(routing)

        if material_ids:
            where: dict
            if len(material_ids) == 1:
                where = {
                    "$and": [
                        {"doc_type": "material"},
                        {"material_id": material_ids[0]},
                    ]
                }
            else:
                where = {
                    "$and": [
                        {"doc_type": "material"},
                        {"material_id": {"$in": material_ids}},
                    ]
                }
            hits = self.retrieve(
                collection_id,
                search_query,
                top_k=max(len(material_ids), settings.material_top_k),
                where=where,
            )
            if hits:
                return self._order_hits(hits)

        if question_match:
            question_no = normalize_question_no(question_match.group(1))
            material_ids = self._material_ids_for_question(
                collection_id,
                question_no,
                search_query,
            )
            if material_ids:
                where = {
                    "$and": [
                        {"doc_type": "material"},
                        {"material_id": {"$in": material_ids}},
                    ]
                }
                hits = self.retrieve(
                    collection_id,
                    search_query,
                    top_k=settings.material_top_k,
                    where=where,
                )
                if hits:
                    return self._order_hits(hits)

        hits = self.retrieve(
            collection_id,
            search_query,
            top_k=settings.material_top_k,
            where={"doc_type": "material"},
        )
        hits = [h for h in hits if h.get("material_id")]
        if not hits:
            hits = self.retrieve(collection_id, search_query, top_k=k)
        return self._order_hits(hits)

    def _material_ids_for_question(
        self,
        collection_id: str,
        question_no: str,
        search_query: str,
    ) -> list[str]:
        hits = self.retrieve(
            collection_id,
            f"第{question_no}题",
            top_k=3,
            where={
                "$and": [
                    {"doc_type": "material"},
                    {"question_no": question_no},
                ]
            },
        )
        for hit in hits:
            related = parse_related_material_ids(hit.get("related_material_ids", ""))
            if related:
                return related

        related = infer_related_material_ids(question_no, search_query)
        return parse_related_material_ids(related)

    @staticmethod
    def _order_hits(hits: list[dict]) -> list[dict]:
        def sort_key(hit: dict) -> tuple:
            source = hit.get("source", "")

            material = hit.get("material_id", "")
            try:
                m_num = int(material) if material else 999
            except (TypeError, ValueError):
                m_num = 999

            question = hit.get("question_no", "")
            try:
                q_num = int(question) if question else 999
            except (TypeError, ValueError):
                q_num = 999

            section = int(hit.get("section_index", hit.get("chunk_index", 0)))
            chunk = int(hit.get("chunk_index", 0))
            return (source, m_num, q_num, section, chunk)

        return sorted(hits, key=sort_key)

    def build_context(self, hits: list[dict]) -> str:
        if not hits:
            return ""
        parts = []
        for i, hit in enumerate(hits, 1):
            meta_bits = []
            if hit.get("year"):
                meta_bits.append(f"年份: {hit['year']}")
            if hit.get("subject"):
                meta_bits.append(f"科目: {hit['subject']}")
            if hit.get("doc_type"):
                meta_bits.append(f"类型: {hit['doc_type']}")
            if hit.get("material_id"):
                meta_bits.append(f"材料: {hit['material_id']}")
            if hit.get("question_no"):
                meta_bits.append(f"题号: {hit['question_no']}")
            meta_line = " | ".join(meta_bits)
            header = f"[片段{i}] 来源: {hit['source']}"
            if meta_line:
                header += f" ({meta_line})"
            parts.append(f"{header}\n{hit['text']}")
        return "\n\n".join(parts)
