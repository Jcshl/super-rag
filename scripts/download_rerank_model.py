"""
下载 BGE Reranker 到本地（可选，中文效果更好）。

用法:
  uv run python scripts/download_rerank_model.py --mirror
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "BAAI/bge-reranker-base"
DEFAULT_OUTPUT = ROOT / "data" / "models" / "bge-reranker-base"


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 Rerank 模型到本地")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("HF_ENDPOINT=https://hf-mirror.com")

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import CrossEncoder

    print(f"下载: {args.model_id} -> {output}")
    model = CrossEncoder(args.model_id)
    model.save(str(output))
    print("完成。请在 .env 设置:")
    print("  RERANK_ENABLED=true")
    print("  RERANK_USE_CROSS_ENCODER=true")
    print(f"  RERANK_MODEL_DIR={output.relative_to(ROOT) if output.is_relative_to(ROOT) else output}")


if __name__ == "__main__":
    main()
