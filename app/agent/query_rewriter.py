"""将用户自然语言问题改写为便于向量检索的规范 query。"""

from __future__ import annotations

import re

from openai import OpenAI

from app.config import settings
from app.rag.exam_meta import load_collection_meta
from app.rag.rag_service import RAGService

REWRITE_SYSTEM_PROMPT = """你是江苏三支一扶考题 RAG 系统的「检索 query 改写器」。
根据当前考题集合、对话历史与用户最新问题，输出一条用于向量检索的中文 query。

输出要求：
1. 只输出一条检索 query，不要解释、不要 markdown、不要引号包裹。
2. 若能确定年份与题号，必须写成：「{年份}年{科目（可选）}第{N}题{参考答案|题目|材料|解析}」。
   示例：2025年综合能力和素质第一题参考答案、2025年第四题材料、2025年材料3原文
3. 年份优先级：用户明确说的年份 > 考题集合 meta 中的 year > 集合文件夹名（如 2025）。
4. 结合对话历史补全指代（如上一轮提到「第二题」，本轮说「给我答案」应改写为对应题号的参考答案 query）。
5. 用户要答案/参考答案/解析时，query 中必须含「参考答案」或「解析」；要材料/给定资料/原文时 query 中必须含「材料」。
6. 指定材料编号时写成「材料N」；多个材料全部写出，如 2025年材料3材料4原文（不要只写第一个）。
7. 指定题号查材料时写成「第N题材料」，如 2025年第四题材料。
8. 用户要「所有/全部材料原文」时写成「{年份}年所有材料原文」，保留「所有」字样。
9. 无法确定题号时不要编造，可写「{年份}年{科目}参考答案」或保留核心检索词。
10. 科目名优先取自集合 meta；有助于区分多套试卷时可写入 query。"""


class QueryRewriter:
    def __init__(self, rag: RAGService) -> None:
        self._rag = rag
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

    @property
    def enabled(self) -> bool:
        return settings.query_rewrite_enabled

    @property
    def model(self) -> str:
        return settings.query_rewrite_model or settings.llm_model

    def rewrite(
        self,
        collection_id: str,
        message: str,
        history: list[dict] | None = None,
    ) -> dict:
        """
        返回 {"search_query": str, "rewritten": bool}。
        未启用改写或无 API Key 时 search_query 为原始 message。
        """
        if not self.enabled or self.client is None:
            return {"search_query": message, "rewritten": False}

        user_prompt = self._build_rewrite_prompt(collection_id, message, history)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
            )
            raw = response.choices[0].message.content or ""
            search_query = self._normalize_query(raw, message)
            if not search_query:
                return {"search_query": message, "rewritten": False}
            return {
                "search_query": search_query,
                "rewritten": search_query != message,
            }
        except Exception:
            return {"search_query": message, "rewritten": False}

    def _build_rewrite_prompt(
        self,
        collection_id: str,
        message: str,
        history: list[dict] | None,
    ) -> str:
        coll_dir = self._rag.collection_dir(collection_id)
        meta = load_collection_meta(coll_dir)

        meta_lines = [f"集合文件夹：{collection_id}"]
        if meta.year:
            meta_lines.append(f"年份：{meta.year}")
        if meta.subject:
            meta_lines.append(f"科目：{meta.subject}")
        if meta.description:
            meta_lines.append(f"说明：{meta.description}")

        history_text = self._format_history(history)
        parts = [
            "【当前考题集合】",
            "\n".join(meta_lines),
            "",
            "【对话历史】",
            history_text or "（无）",
            "",
            "【用户最新问题】",
            message.strip(),
            "",
            "请输出一条检索 query：",
        ]
        return "\n".join(parts)

    @staticmethod
    def _format_history(history: list[dict] | None, max_turns: int = 8) -> str:
        if not history:
            return ""
        lines: list[str] = []
        for turn in history[-max_turns:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role not in ("user", "assistant") or not content:
                continue
            label = "用户" if role == "user" else "助手"
            lines.append(f"{label}：{content}")
        return "\n".join(lines)

    @staticmethod
    def _normalize_query(raw: str, fallback: str) -> str:
        text = raw.strip()
        if not text:
            return fallback

        # 去掉常见包裹与多余说明
        text = re.sub(r"^```(?:\w*\n)?|```$", "", text, flags=re.MULTILINE).strip()
        text = text.strip("\"'「」『』")
        first_line = text.splitlines()[0].strip()
        first_line = re.sub(r"^(检索\s*query\s*[:：]\s*)", "", first_line, flags=re.I)
        first_line = re.sub(r"^(query\s*[:：]\s*)", "", first_line, flags=re.I)
        return first_line or fallback
