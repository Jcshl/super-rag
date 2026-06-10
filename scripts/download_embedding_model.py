"""
将 sentence-transformers 嵌入模型下载并保存到项目本地目录。

用法（在项目根目录）:
  uv run python scripts/download_embedding_model.py
  uv run python scripts/download_embedding_model.py --mirror   # 使用 hf-mirror.com
  uv run python scripts/download_embedding_model.py --output data/models/paraphrase-multilingual-MiniLM-L12-v2
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.embeddings import DEFAULT_HF_MODEL_ID  # noqa: E402

DEFAULT_OUTPUT = ROOT / "data" / "models" / "paraphrase-multilingual-MiniLM-L12-v2"


def main() -> None:
    parser = argparse.ArgumentParser(description="下载嵌入模型到本地")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"保存目录（默认: {DEFAULT_OUTPUT}）",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_HF_MODEL_ID,
        help="HuggingFace 模型 ID",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="使用国内镜像 https://hf-mirror.com",
    )
    args = parser.parse_args()

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("已设置 HF_ENDPOINT=https://hf-mirror.com")

    output: Path = args.output
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)

    print(f"正在下载: {args.model_id}")
    print(f"保存到: {output}")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model_id)
    model.save(str(output))

    has_config = (output / "config.json").is_file()
    has_modules = (output / "modules.json").is_file()
    if not (has_config or has_modules):
        print("警告: 保存后未检测到 config.json / modules.json，请检查目录是否完整")
        sys.exit(1)

    print("下载完成。请在 .env 中确认（或使用默认）:")
    try:
        rel = output.relative_to(ROOT)
        print(f"  EMBEDDING_MODEL_DIR={rel.as_posix()}")
    except ValueError:
        print(f"  EMBEDDING_MODEL_DIR={output}")
    print("之后启动服务将仅从本地加载，不再访问 HuggingFace。")


if __name__ == "__main__":
    main()
