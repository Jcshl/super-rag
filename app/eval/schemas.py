from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    collection_id: str
    question: str
    expected_keywords: list[str] = Field(min_length=1)
    expected_sources: list[str] = Field(default_factory=list)
    notes: str = ""


class EvalDataset(BaseModel):
    version: str = "1.0"
    description: str = ""
    cases: list[EvalCase]


class RetrievedChunkLog(BaseModel):
    rank: int
    source: str
    score: float
    text_preview: str
    matched_keywords: list[str]
    rerank_method: str | None = None
    vector_score: float | None = None
    rerank_score: float | None = None


class CaseResult(BaseModel):
    case_id: str
    collection_id: str
    question: str
    expected_keywords: list[str]
    hit_at_k: dict[int, bool]
    recall_at_k: dict[int, float]
    mrr: float
    keyword_coverage: float
    source_hit: bool | None
    first_hit_rank: int | None
    retrieved: list[RetrievedChunkLog]
    passed: bool


class EvalSummary(BaseModel):
    total_cases: int
    passed_cases: int
    pass_rate: float
    hit_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    mean_mrr: float
    mean_keyword_coverage: float
    source_hit_rate: float | None
    by_collection: dict[str, dict]
