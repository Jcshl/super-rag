"""PDF 加载：正文提取 + 图表/图片 OCR（可选）。"""

from __future__ import annotations

import re
from pathlib import Path

# 私有区字符、PDF 常见乱码符号
_PDF_NOISE_CHARS = re.compile(r"[\uf000-\uf8ff\u200b-\u200f\ufeff]")

# 页内正文过少时，对整页渲染 OCR（扫描件）
_MIN_PAGE_TEXT_FOR_FULL_OCR = 80


def _clean_pdf_text(text: str) -> str:
    text = _PDF_NOISE_CHARS.sub("", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _try_ocr_image_bytes(image_bytes: bytes) -> str:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return ""

    ocr = RapidOCR()
    result, _ = ocr(image_bytes)
    if not result:
        return ""
    lines = [line[1].strip() for line in result if line[1].strip()]
    return "\n".join(lines)


def _ocr_embedded_images(doc, page) -> list[str]:
    """对页内嵌入图片做 OCR，用于走势图、表格截图等。"""
    chunks: list[str] = []
    seen_xrefs: set[int] = set()

    for img in page.get_images():
        xref = img[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)

        try:
            base = doc.extract_image(xref)
        except Exception:
            continue

        ocr_text = _try_ocr_image_bytes(base["image"])
        if ocr_text:
            chunks.append(ocr_text)

    return chunks


def _ocr_full_page(page) -> str:
    """扫描页或几乎无文字页：整页渲染后 OCR。"""
    import fitz

    pix = page.get_pixmap(dpi=200, matrix=fitz.Matrix(2, 2))
    return _try_ocr_image_bytes(pix.tobytes("png"))


def parse_page_range(spec: str, total_pages: int) -> list[int]:
    """
    解析页码范围字符串，返回升序去重后的 1-based 页码列表。
    支持：5 | 1-10 | 1-3,7,10-12 | all
    """
    spec = spec.strip().lower()
    if not spec or spec in {"all", "*"}:
        return list(range(1, total_pages + 1))

    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            if len(bounds) != 2:
                raise ValueError(f"无效页码范围: {part}")
            start_s, end_s = bounds[0].strip(), bounds[1].strip()
            if not start_s.isdigit() or not end_s.isdigit():
                raise ValueError(f"无效页码范围: {part}")
            start, end = int(start_s), int(end_s)
            if start > end:
                start, end = end, start
            for p in range(start, end + 1):
                if 1 <= p <= total_pages:
                    pages.add(p)
        elif part.isdigit():
            p = int(part)
            if 1 <= p <= total_pages:
                pages.add(p)
        else:
            raise ValueError(f"无效页码: {part}")

    if not pages:
        raise ValueError(f"页码范围 {spec!r} 在共 {total_pages} 页的文档中无有效页")
    return sorted(pages)


def get_pdf_page_count(path: Path) -> int:
    try:
        import fitz

        doc = fitz.open(str(path))
        try:
            return doc.page_count
        finally:
            doc.close()
    except ImportError:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)


def format_page_range_label(pages: list[int]) -> str:
    """将 [1,2,3,7,8,10] 格式化为 1-3,7-8,10。"""
    if not pages:
        return ""
    ranges: list[str] = []
    start = prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = p
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def extract_pdf_text(
    path: Path,
    *,
    ocr_images: bool = True,
    pages: list[int] | None = None,
) -> str:
    """
    从 PDF 提取可检索文本。
    - 正文：PyMuPDF 按页提取
    - 图表：对嵌入图片 OCR；无文字页则整页 OCR
    - pages: 1-based 页码列表，None 表示全部页
    """
    try:
        import fitz
    except ImportError:
        return _extract_pdf_text_pypdf(path, pages=pages)

    doc = fitz.open(str(path))
    page_parts: list[str] = []
    selected = set(pages) if pages is not None else None

    try:
        for i, page in enumerate(doc):
            page_num = i + 1
            if selected is not None and page_num not in selected:
                continue
            body = _clean_pdf_text(page.get_text("text"))
            sections = [f"--- 第{page_num}页 ---"]

            if body:
                sections.append(body)

            image_texts: list[str] = []
            if ocr_images:
                image_texts = _ocr_embedded_images(doc, page)
                if not body and not image_texts:
                    full = _ocr_full_page(page)
                    if full:
                        image_texts = [full]
                elif not image_texts and page.get_images():
                    # 有图但未识别出文字时提示
                    image_texts = []

            if image_texts:
                sections.append(
                    "[图表/图片识别文字]\n" + "\n\n".join(image_texts)
                )
            elif ocr_images and page.get_images() and body:
                sections.append(
                    f"[本页含 {len(page.get_images())} 张图片/图表，"
                    "未能识别图中文字，请以正文为准]"
                )

            page_parts.append("\n".join(sections))
    finally:
        doc.close()

    return "\n\n".join(page_parts).strip()


def _extract_pdf_text_pypdf(path: Path, *, pages: list[int] | None = None) -> str:
    """PyMuPDF 不可用时的兜底。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    selected = set(pages) if pages is not None else None
    parts = []
    for i, page in enumerate(reader.pages):
        page_num = i + 1
        if selected is not None and page_num not in selected:
            continue
        text = _clean_pdf_text(page.extract_text() or "")
        if text:
            parts.append(f"--- 第{page_num}页 ---\n{text}")
    return "\n\n".join(parts).strip()
