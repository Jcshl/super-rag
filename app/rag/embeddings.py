from __future__ import annotations

import os
from pathlib import Path

from sentence_transformers import SentenceTransformer

from app.config import settings

# HuggingFace 上的完整模型 ID
DEFAULT_HF_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _is_valid_local_model(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (path / "config.json").is_file() or (path / "modules.json").is_file()


def resolve_embedding_model_dir() -> Path:
    raw = settings.embedding_model_dir
    if raw.is_absolute():
        return raw
    return settings.project_root / raw


def load_embedding_model() -> SentenceTransformer:
    """优先从本地目录加载，避免运行时访问 HuggingFace。"""
    local_dir = resolve_embedding_model_dir()
    if _is_valid_local_model(local_dir):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        return SentenceTransformer(str(local_dir), local_files_only=True)

    raise FileNotFoundError(
        f"未找到本地嵌入模型目录：{local_dir}\n"
        "请任选一种方式准备模型文件：\n"
        "  1. 在有网络的机器执行: uv run python scripts/download_embedding_model.py\n"
        "  2. 将已下载的模型文件夹复制到上述路径\n"
        "  3. 使用镜像下载: uv run python scripts/download_embedding_model.py --mirror\n"
        f"默认对应 HuggingFace 模型: {DEFAULT_HF_MODEL_ID}"
    )
