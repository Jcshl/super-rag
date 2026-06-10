import re
from pathlib import Path

from bs4 import BeautifulSoup

from app.config import settings
from app.rag.exam_meta import infer_doc_meta, load_collection_meta
from app.rag.pdf_loader import extract_pdf_text

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".html", ".htm"}

_SKIP_DIR_NAMES = {"_files", "__MACOSX", "_template"}

_CONTENT_SELECTORS = (
    "article",
    "main",
    ".neirong",
    ".content",
    "#content",
    ".article-content",
    ".post-content",
)

_STRIP_TAGS = ("script", "style", "noscript", "iframe", "svg", "nav", "header", "footer")


def _should_skip_path(path: Path, collection_dir: Path) -> bool:
    rel_parts = path.relative_to(collection_dir).parts
    return any(part in _SKIP_DIR_NAMES or part.endswith("_files") for part in rel_parts)


def extract_text_from_html(html: str) -> str:
    """从 HTML 提取正文，优先 article/main 等区域。"""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()

    parts: list[str] = []

    title = soup.find("title")
    if title and title.get_text(strip=True):
        parts.append(title.get_text(strip=True))

    for meta_name in ("description", "keywords"):
        meta = soup.find("meta", attrs={"name": re.compile(meta_name, re.I)})
        if meta and meta.get("content", "").strip():
            parts.append(meta["content"].strip())

    root = None
    for selector in _CONTENT_SELECTORS:
        root = soup.select_one(selector)
        if root:
            break

    if root is None:
        root = soup.find("body") or soup

    body_text = root.get_text(separator="\n", strip=True)
    if body_text:
        parts.append(body_text)

    text = "\n".join(parts)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_text_from_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix in {".html", ".htm"}:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        return extract_text_from_html(raw)
    if suffix == ".pdf":
        return extract_pdf_text(path, ocr_images=settings.pdf_ocr_enabled)
    return ""


def load_exam_documents(collection_dir: Path) -> list[dict]:
    """从考题集合文件夹加载文档，附带年份、科目等元数据。"""
    docs: list[dict] = []
    if not collection_dir.is_dir():
        return docs

    collection_meta = load_collection_meta(collection_dir)

    for path in sorted(collection_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if _should_skip_path(path, collection_dir):
            continue
        if path.name == "meta.json":
            continue

        content = load_text_from_file(path).strip()
        if not content:
            continue

        source = str(path.relative_to(collection_dir))
        doc_meta = infer_doc_meta(path.name)
        docs.append(
            {
                "source": source,
                "content": content,
                "year": collection_meta.year,
                "subject": collection_meta.subject,
                "doc_type": doc_meta.doc_type,
                "material_id": doc_meta.material_id,
                "question_no": doc_meta.question_no,
                "parent_id": doc_meta.parent_id,
            }
        )
    return docs
