from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 硅基流动 SiliconFlow（优先）
    siliconflow_api_key: str = ""
    siliconflow_base_url: str = ""
    model_name: str = "deepseek-ai/DeepSeek-V4-Flash"

    # OpenAI 兼容 API（备选：DeepSeek、通义等）
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"

    @property
    def llm_api_key(self) -> str:
        return self.siliconflow_api_key or self.openai_api_key

    @property
    def llm_base_url(self) -> str:
        return self.siliconflow_base_url or self.openai_base_url

    @property
    def llm_model(self) -> str:
        return self.model_name or self.chat_model

    # 检索 query 改写（独立 LLM 调用，默认同 chat 模型）
    query_rewrite_enabled: bool = True
    query_rewrite_model: str = ""

    # 本地嵌入模型目录（相对项目根目录或绝对路径）
    embedding_model_dir: Path = Path("data/models/all-MiniLM-L6-v2")
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 5
    # 查询参考答案/解析时，从 answer 文档召回的片段数（覆盖多题、长范文）
    answer_top_k: int = 12
    # 查询材料/给定资料时，从 material 文档召回的片段数（一题可能跨多份材料）
    material_top_k: int = 12

    # Rerank：向量召回候选数，重排后保留 top_k
    rerank_enabled: bool = True
    retrieve_candidates: int = 20
    rerank_use_cross_encoder: bool = True
    rerank_model_dir: Path = Path("data/models/bge-reranker-base")
    rerank_max_chunk_chars: int = 512

    # PDF：是否对图表/扫描页做 OCR（需安装 rapidocr-onnxruntime）
    pdf_ocr_enabled: bool = True

    project_root: Path = Path(__file__).resolve().parent.parent
    exams_dir: Path = project_root / "data" / "exams"
    chroma_dir: Path = project_root / "data" / "chroma"
    eval_test_cases_path: Path = Path("data/eval/test_cases.json")
    eval_log_dir: Path = Path("logs/rag_eval")
    eval_k_values: str = "1,3,5"


settings = Settings()
settings.exams_dir.mkdir(parents=True, exist_ok=True)
settings.chroma_dir.mkdir(parents=True, exist_ok=True)
_local_model_dir = (
    settings.embedding_model_dir
    if settings.embedding_model_dir.is_absolute()
    else settings.project_root / settings.embedding_model_dir
)
_local_model_dir.mkdir(parents=True, exist_ok=True)
_eval_log = (
    settings.eval_log_dir
    if settings.eval_log_dir.is_absolute()
    else settings.project_root / settings.eval_log_dir
)
_eval_log.mkdir(parents=True, exist_ok=True)
