import re

_QUESTION_HEADER = re.compile(
    r"^##\s*第([一二三四五六七八九十百零\d]+)题",
    re.MULTILINE,
)

_MATERIAL_HEADER = re.compile(
    r"^###\s*材料([一二三四五六七八九十百零\d]+)",
    re.MULTILINE,
)

_QUESTION_SUB_HEADER = re.compile(
    r"^###\s*第([一二三四五六七八九十百零\d]+)题(?!\s*参考)",
    re.MULTILINE,
)

_CN_DIGITS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_DEFAULT_QUESTION_MATERIALS: dict[str, list[str]] = {
    "1": ["1"],
    "2": ["2"],
    "3": ["2"],
}


def normalize_question_no(raw: str) -> str:
    """将「第一题 / 材料一」中的序号规范为阿拉伯数字字符串。"""
    raw = raw.strip()
    if raw.isdigit():
        return str(int(raw))

    if "十" in raw:
        if raw == "十":
            return "10"
        if raw.startswith("十"):
            tail = _cn_to_int(raw[1:]) if len(raw) > 1 else 0
            return str(10 + tail)
        if raw.endswith("十"):
            head = _cn_to_int(raw[:-1])
            return str(head * 10)
        left, _, right = raw.partition("十")
        head = _cn_to_int(left) if left else 1
        tail = _cn_to_int(right) if right else 0
        return str(head * 10 + tail)

    value = _cn_to_int(raw)
    return str(value) if value else raw


def _cn_to_int(text: str) -> int:
    if not text:
        return 0
    if text.isdigit():
        return int(text)
    total = 0
    for ch in text:
        if ch in _CN_DIGITS:
            total = total * 10 + _CN_DIGITS[ch]
    return total


def infer_related_material_ids(question_no: str, question_text: str) -> str:
    """从题干推断关联的材料编号，返回逗号分隔字符串如 3,4,5,6。"""
    range_match = re.search(
        r"给定资料\s*(\d+)\s*[～~\-至]\s*(\d+)",
        question_text,
    )
    if range_match:
        start, end = int(range_match.group(1)), int(range_match.group(2))
        return ",".join(str(i) for i in range(start, end + 1))

    single_match = re.search(r"给定资料\s*(\d+)", question_text)
    if single_match:
        return single_match.group(1)

    defaults = _DEFAULT_QUESTION_MATERIALS.get(question_no, [])
    return ",".join(defaults)


def parse_related_material_ids(raw: str) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """按字符数切分文本，保留重叠以提升检索连贯性。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def split_by_question_sections(text: str) -> list[tuple[str, str]]:
    """按「## 第N题」标题切分答案类 Markdown。"""
    matches = list(_QUESTION_HEADER.finditer(text))
    if not matches:
        return [("", text.strip())] if text.strip() else []

    sections: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("", preamble))

    for i, match in enumerate(matches):
        question_no = normalize_question_no(match.group(1))
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = text[start:end].strip()
        if section:
            sections.append((question_no, section))
    return sections


def split_by_material_sections(text: str) -> list[tuple[str, str]]:
    """按「### 材料N」标题切分阅读材料。"""
    matches = list(_MATERIAL_HEADER.finditer(text))
    if not matches:
        return []

    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        material_id = normalize_question_no(match.group(1))
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = text[start:end].strip()
        if section:
            sections.append((material_id, section))
    return sections


def split_by_question_subsections(text: str) -> list[tuple[str, str]]:
    """按「### 第N题」切分试题题干（不含参考答案标题）。"""
    matches = list(_QUESTION_SUB_HEADER.finditer(text))
    if not matches:
        return []

    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        question_no = normalize_question_no(match.group(1))
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = text[start:end].strip()
        if section:
            sections.append((question_no, section))
    return sections


_METADATA_KEYS = (
    "year",
    "subject",
    "doc_type",
    "material_id",
    "question_no",
    "parent_id",
)


def _append_chunks(
    chunks: list[dict],
    doc: dict,
    pieces: list[str],
    *,
    material_id: str = "",
    question_no: str = "",
    related_material_ids: str = "",
    section_index: int = 0,
) -> None:
    for piece in pieces:
        chunk: dict = {
            "source": doc["source"],
            "chunk_index": len(chunks),
            "text": piece,
            "chunk_role": "child",
        }
        if material_id:
            chunk["material_id"] = material_id
        if question_no:
            chunk["question_no"] = question_no
        if related_material_ids:
            chunk["related_material_ids"] = related_material_ids
        if section_index:
            chunk["section_index"] = section_index
        for key in _METADATA_KEYS:
            if key in ("question_no", "material_id"):
                continue
            if doc.get(key):
                chunk[key] = doc[key]
        chunks.append(chunk)


def _chunk_answer_document(
    chunks: list[dict],
    doc: dict,
    chunk_size: int,
    overlap: int,
) -> None:
    sections = split_by_question_sections(doc["content"])
    for section_index, (question_no, section) in enumerate(sections):
        pieces = split_text(section, chunk_size, overlap)
        _append_chunks(
            chunks,
            doc,
            pieces,
            question_no=question_no,
            section_index=section_index,
        )


def _chunk_material_document(
    chunks: list[dict],
    doc: dict,
    chunk_size: int,
    overlap: int,
) -> None:
    content = doc["content"]

    for section_index, (material_id, section) in enumerate(
        split_by_material_sections(content)
    ):
        pieces = split_text(section, chunk_size, overlap)
        _append_chunks(
            chunks,
            doc,
            pieces,
            material_id=material_id,
            section_index=section_index,
        )

    for section_index, (question_no, section) in enumerate(
        split_by_question_subsections(content)
    ):
        related = infer_related_material_ids(question_no, section)
        pieces = split_text(section, chunk_size, overlap)
        _append_chunks(
            chunks,
            doc,
            pieces,
            question_no=question_no,
            related_material_ids=related,
            section_index=100 + section_index,
        )


def chunk_documents(
    docs: list[dict],
    chunk_size: int,
    overlap: int,
) -> list[dict]:
    """将文档列表切分为带元数据的 chunk，元数据会透传到向量库。"""
    chunks: list[dict] = []
    for doc in docs:
        doc_type = doc.get("doc_type")
        if doc_type == "answer":
            _chunk_answer_document(chunks, doc, chunk_size, overlap)
            continue
        if doc_type == "material":
            _chunk_material_document(chunks, doc, chunk_size, overlap)
            continue

        pieces = split_text(doc["content"], chunk_size, overlap)
        _append_chunks(chunks, doc, pieces)
    return chunks
