"""考题集合元数据：从 meta.json 或文件夹名推断年份、科目等。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field


class ExamCollectionMeta(BaseModel):
    year: str = ""
    subject: str = ""
    region: str = "江苏"
    exam_type: str = "三支一扶"
    description: str = ""


class DocumentMeta(BaseModel):
    """单份文档的元数据，导入后可逐步细化。"""

    doc_type: str = "other"  # material | question | answer | other
    material_id: str = ""
    question_no: str = ""
    parent_id: str = ""


def load_collection_meta(collection_dir: Path) -> ExamCollectionMeta:
    meta_path = collection_dir / "meta.json"
    if meta_path.is_file():
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return ExamCollectionMeta.model_validate(data)

    name = collection_dir.name
    year_match = re.match(r"^(\d{4})", name)
    if year_match:
        return ExamCollectionMeta(year=year_match.group(1))
    return ExamCollectionMeta()


def infer_doc_meta(filename: str) -> DocumentMeta:
    """根据文件名粗推断文档类型，详细解析留待后续实现。"""
    lower = filename.lower()
    if any(k in lower for k in ("答案", "解析", "answer", "key")):
        return DocumentMeta(doc_type="answer")
    if any(k in lower for k in ("材料", "material")):
        return DocumentMeta(doc_type="material")
    if any(k in lower for k in ("试题", "真题", "试卷", "考题", "question", "paper")):
        return DocumentMeta(doc_type="question")
    return DocumentMeta()
