"""
从 PDF 提取文字并保存为可手动编辑的 Markdown，供 RAG 索引使用。

交互模式（推荐）：
  uv run python scripts/extract_pdf.py

命令行模式：
  uv run python scripts/extract_pdf.py --pdf data/exams/2024/试题.pdf --pages 1-15
  uv run python scripts/extract_pdf.py --pdf 试题.pdf --pages 3,5,7-10 --output 材料1.md
  uv run python scripts/extract_pdf.py --dir data/exams --no-ocr
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

# 保证可从项目根目录导入 app
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.pdf_loader import (  # noqa: E402
    extract_pdf_text,
    format_page_range_label,
    get_pdf_page_count,
    parse_page_range,
)

_SKIP_PARTS = {"_files", "__MACOSX", "_template", "_raw"}


def find_pdfs(root: Path) -> list[Path]:
    pdfs: list[Path] = []
    if not root.exists():
        return pdfs
    for path in sorted(root.rglob("*.pdf")):
        if not path.is_file():
            continue
        if any(part in _SKIP_PARTS or part.startswith("_") for part in path.parts):
            continue
        pdfs.append(path)
    return pdfs


def prompt_choice(prompt: str, options: list[str]) -> int:
    while True:
        print(prompt)
        for i, opt in enumerate(options, 1):
            print(f"  [{i}] {opt}")
        raw = input("请输入序号: ").strip()
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(options):
                return idx - 1
        print("无效输入，请重试。\n")


def prompt_text(prompt: str, default: str = "") -> str:
    hint = f" [{default}]" if default else ""
    raw = input(f"{prompt}{hint}: ").strip()
    return raw or default


def prompt_yes_no(prompt: str, default: bool = True) -> bool:
    default_hint = "Y/n" if default else "y/N"
    raw = input(f"{prompt} ({default_hint}): ").strip().lower()
    if not raw:
        return default
    return raw in {"y", "yes", "是", "1"}


def build_output_path(pdf_path: Path, pages: list[int], output: str | None) -> Path:
    if output:
        out = Path(output)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        return out

    label = format_page_range_label(pages)
    suffix = f"_p{label}" if label else "_extracted"
    return pdf_path.with_name(f"{pdf_path.stem}{suffix}.md")


def build_markdown(
    pdf_path: Path,
    pages: list[int],
    total_pages: int,
    body: str,
    *,
    ocr_enabled: bool,
) -> str:
    rel_pdf = pdf_path
    try:
        rel_pdf = pdf_path.relative_to(PROJECT_ROOT)
    except ValueError:
        pass

    page_label = format_page_range_label(pages)
    title = pdf_path.stem
    if page_label and page_label != f"1-{total_pages}":
        title = f"{title}（第 {page_label} 页）"

    front_matter = "\n".join(
        [
            "---",
            f'source_pdf: "{rel_pdf.as_posix()}"',
            f"pages: \"{page_label}\"",
            f"total_pages: {total_pages}",
            f"ocr_enabled: {str(ocr_enabled).lower()}",
            f'extracted_at: "{datetime.now().strftime("%Y-%m-%d %H:%M")}"',
            "---",
        ]
    )

    instructions = (
        "<!-- 以下为提取结果，可直接删改。保存后重启服务或点击「重新索引」即可入库。 -->\n"
        "<!-- 建议：删除广告/页眉页脚；按「材料一」「第1题」等加 ## 标题便于检索。 -->"
    )

    if not body.strip():
        body = "（未提取到文字，可尝试开启 OCR 或调整页码范围）"

    return f"{front_matter}\n\n# {title}\n\n{instructions}\n\n{body}\n"


def run_extract(
    pdf_path: Path,
    page_spec: str,
    *,
    output: str | None = None,
    ocr: bool = True,
    interactive: bool = True,
) -> Path:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF 不存在: {pdf_path}")

    total_pages = get_pdf_page_count(pdf_path)
    pages = parse_page_range(page_spec, total_pages)
    print(f"正在提取: {pdf_path.name}（共 {total_pages} 页，选定 {len(pages)} 页）…")

    body = extract_pdf_text(pdf_path, ocr_images=ocr, pages=pages)
    out_path = build_output_path(pdf_path, pages, output)

    if out_path.exists():
        if interactive and not prompt_yes_no(
            f"文件已存在 {out_path.name}，是否覆盖", default=False
        ):
            custom = prompt_text("请输入新文件名（相对或绝对路径）")
            out_path = build_output_path(pdf_path, pages, custom)
        elif not interactive:
            print(f"将覆盖已有文件: {out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_markdown(
        pdf_path,
        pages,
        total_pages,
        body,
        ocr_enabled=ocr,
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path


def interactive_flow(scan_dir: Path, ocr_default: bool) -> None:
    pdfs = find_pdfs(scan_dir)
    if not pdfs:
        print(f"在 {scan_dir} 下未找到 PDF。")
        custom = prompt_text("请输入 PDF 完整路径")
        if not custom:
            print("已取消。")
            return
        pdf_path = Path(custom)
        if not pdf_path.is_absolute():
            pdf_path = PROJECT_ROOT / pdf_path
        pdfs = [pdf_path]

    rel_options = []
    for p in pdfs:
        try:
            rel_options.append(str(p.relative_to(PROJECT_ROOT)))
        except ValueError:
            rel_options.append(str(p))

    idx = prompt_choice("请选择要解析的 PDF：", rel_options)
    pdf_path = pdfs[idx]

    total_pages = get_pdf_page_count(pdf_path)
    print(f"\n该 PDF 共 {total_pages} 页。")
    page_spec = prompt_text(
        "请输入页码范围（如 1-15、3,5,7-10，直接回车表示全部）",
        default="all",
    )

    ocr = prompt_yes_no("是否启用 OCR（扫描页/图片内文字）", default=ocr_default)

    default_out = build_output_path(
        pdf_path,
        parse_page_range(page_spec, total_pages),
        None,
    )
    try:
        default_out_display = str(default_out.relative_to(PROJECT_ROOT))
    except ValueError:
        default_out_display = str(default_out)

    output = prompt_text("输出 Markdown 路径（直接回车使用默认）", default_out_display)
    out_path = run_extract(
        pdf_path, page_spec, output=output, ocr=ocr, interactive=True
    )

    print(f"\n完成！已保存到:\n  {out_path}")
    print("\n下一步：")
    print("  1. 用编辑器打开 .md，删改杂乱内容、补充标题")
    print("  2. 确认文件在 data/exams/<集合>/ 目录下")
    print("  3. 启动服务或在页面点击「重新索引该集合」")


def main() -> None:
    parser = argparse.ArgumentParser(description="从 PDF 提取文字为可编辑 Markdown")
    parser.add_argument(
        "--dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "exams",
        help="扫描 PDF 的目录（默认 data/exams）",
    )
    parser.add_argument("--pdf", type=Path, default=None, help="直接指定 PDF 路径")
    parser.add_argument(
        "--pages",
        default="all",
        help="页码范围，如 1-15 / 3,5,7-10 / all",
    )
    parser.add_argument("--output", "-o", default=None, help="输出 .md 路径")
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="关闭 OCR（仅提取可选文字层，速度更快）",
    )
    args = parser.parse_args()

    scan_dir = args.dir if args.dir.is_absolute() else PROJECT_ROOT / args.dir
    ocr = not args.no_ocr

    if args.pdf is None:
        interactive_flow(scan_dir, ocr_default=ocr)
        return

    pdf_path = args.pdf if args.pdf.is_absolute() else PROJECT_ROOT / args.pdf
    try:
        out_path = run_extract(
            pdf_path,
            args.pages,
            output=args.output,
            ocr=ocr,
            interactive=False,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
