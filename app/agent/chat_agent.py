#http://127.0.0.1:8000
#uv run super-rag
import re

from openai import OpenAI

from app.agent.query_rewriter import QueryRewriter
from app.config import settings
from app.rag.rag_service import RAGService

SYSTEM_PROMPT = """你是江苏三支一扶考试辅导助手。你只能根据提供的「参考资料」回答用户关于历年真题、答案与解析的问题。
规则：
1. 若参考资料中没有相关信息，请明确说明「根据现有资料无法确认」，不要编造。
2. 回答简洁、条理清晰，可使用列表；涉及选项题时尽量还原选项与标准答案。
3. 引用事实时标注来源（年份、文件名或片段编号）。
4. 用户用中文提问则用中文回答。"""

_MATERIAL_VERBATIM = re.compile(r"材料|原文|给定资料|阅读材料")


class ChatAgent:
    def __init__(self, rag: RAGService) -> None:
        self._rag = rag
        self._rewriter = QueryRewriter(rag)
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI | None:
        if not settings.llm_api_key:
            return None
        if self._client is None:
            self._client = OpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url or None,
            )
        return self._client

    def answer(
        self,
        collection_id: str,
        message: str,
        history: list[dict] | None = None,
    ) -> dict:
        rewrite = self._rewriter.rewrite(collection_id, message, history)
        search_query = rewrite["search_query"]
        hits = self._rag.retrieve_for_chat(
            collection_id, search_query, raw_message=message
        )
        context = self._rag.build_context(hits)

        if self.client is None:
            result = self._fallback_answer(collection_id, message, context, hits)
            result["search_query"] = search_query
            result["query_rewritten"] = rewrite["rewritten"]
            return result

        user_content = self._build_user_message(
            collection_id, message, context, search_query
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history or []:
            role = turn.get("role")
            content = turn.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_content})

        response = self.client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0.3,
        )
        answer = response.choices[0].message.content or ""

        return {
            "answer": answer,
            "sources": [
                {"source": h["source"], "score": round(h["score"], 4)}
                for h in hits
            ],
            "mode": "llm",
            "search_query": search_query,
            "query_rewritten": rewrite["rewritten"],
        }

    def _build_user_message(
        self,
        collection_id: str,
        message: str,
        context: str,
        search_query: str = "",
    ) -> str:
        verbatim_hint = ""
        if _MATERIAL_VERBATIM.search(message) or _MATERIAL_VERBATIM.search(
            search_query
        ):
            verbatim_hint = (
                "\n\n【输出要求】用户需要材料原文：请按材料编号逐份完整引用参考资料中的全文，"
                "不要省略、概括或标注「部分」「截断」；仅当参考资料中确实没有该材料时才说明无法确认。"
            )

        if context:
            return (
                f"当前考题集合：{collection_id}\n\n"
                f"参考资料：\n{context}\n\n"
                f"用户问题：{message}"
                f"{verbatim_hint}"
            )
        return (
            f"当前考题集合：{collection_id}\n\n"
            "参考资料：（无检索到相关内容）\n\n"
            f"用户问题：{message}"
            f"{verbatim_hint}"
        )

    def _fallback_answer(
        self,
        collection_id: str,
        message: str,
        context: str,
        hits: list[dict],
    ) -> dict:
        """未配置 API Key 时，直接返回检索片段摘要。"""
        if not hits:
            answer = (
                f"【{collection_id}】未检索到与问题相关的资料。\n\n"
                "请在 `.env` 中配置 `SILICONFLOW_API_KEY` 或 `OPENAI_API_KEY` 以启用完整对话能力，"
                "或确认该考题集合下已有文档且已完成索引。"
            )
        else:
            answer = (
                f"【{collection_id}】检索模式（未配置 LLM API Key）\n\n"
                f"您的问题：{message}\n\n"
                "以下是与问题最相关的资料片段：\n\n"
                + context
                + "\n\n---\n"
                "配置 SILICONFLOW_API_KEY 或 OPENAI_API_KEY 后可获得自然语言总结回答。"
            )

        return {
            "answer": answer,
            "sources": [
                {"source": h["source"], "score": round(h["score"], 4)}
                for h in hits
            ],
            "mode": "retrieval_only",
        }
