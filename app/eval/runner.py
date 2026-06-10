from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from app.config import settings
from app.eval.metrics import (
    first_hit_rank,
    hit_at_k,
    keyword_coverage_in_top_k,
    keywords_in_text,
    recall_at_k,
    reciprocal_rank,
    source_hit_at_k,
)
from app.eval.schemas import (
    CaseResult,
    EvalDataset,
    EvalSummary,
    RetrievedChunkLog,
)
from app.rag.rag_service import RAGService

logger = logging.getLogger("rag.eval")


def _setup_file_logger(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class RAGEvalRunner:
    def __init__(
        self,
        rag: RAGService | None = None,
        *,
        k_values: list[int] | None = None,
    ) -> None:
        self._rag = rag or RAGService()
        self._k_values = sorted(k_values or [1, 3, 5])

    def load_dataset(self, path: Path | None = None) -> EvalDataset:
        p = path or settings.eval_test_cases_path
        if not p.is_absolute():
            p = settings.project_root / p
        data = json.loads(p.read_text(encoding="utf-8"))
        return EvalDataset.model_validate(data)

    def run(
        self,
        dataset_path: Path | None = None,
        *,
        reindex: bool = False,
    ) -> tuple[EvalSummary, Path, Path]:
        dataset = self.load_dataset(dataset_path)
        max_k = max(self._k_values)

        if reindex:
            logger.info("开始全量重建索引…")
            self._rag.index_all()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = settings.eval_log_dir
        if not log_dir.is_absolute():
            log_dir = settings.project_root / log_dir
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / f"eval_{timestamp}.log"
        json_file = log_dir / f"eval_{timestamp}.json"
        _setup_file_logger(log_file)

        logger.info("=" * 60)
        logger.info("RAG 检索评测开始 | 用例数=%s | K=%s", len(dataset.cases), self._k_values)
        cases_path = dataset_path
        if cases_path is None:
            cases_path = settings.eval_test_cases_path
            if not cases_path.is_absolute():
                cases_path = settings.project_root / cases_path
        logger.info("测试集: %s", cases_path)
        logger.info("=" * 60)

        case_results: list[CaseResult] = []
        for case in dataset.cases:
            result = self._eval_case(case, max_k)
            case_results.append(result)
            self._log_case(result)

        summary = self._build_summary(case_results)
        self._log_summary(summary)

        report = {
            "timestamp": timestamp,
            "dataset_version": dataset.version,
            "k_values": self._k_values,
            "summary": summary.model_dump(),
            "cases": [c.model_dump() for c in case_results],
        }
        json_file.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("JSON 报告已写入: %s", json_file)
        logger.info("日志已写入: %s", log_file)

        return summary, log_file, json_file

    def _eval_case(self, case, max_k: int) -> CaseResult:
        hits = self._rag.retrieve(case.collection_id, case.question, top_k=max_k)

        retrieved_logs: list[RetrievedChunkLog] = []
        for i, hit in enumerate(hits, start=1):
            text = hit.get("text", "")
            matched = keywords_in_text(case.expected_keywords, text)
            retrieved_logs.append(
                RetrievedChunkLog(
                    rank=i,
                    source=hit.get("source", ""),
                    score=round(float(hit.get("score", 0)), 4),
                    text_preview=text[:200].replace("\n", " "),
                    matched_keywords=matched,
                    rerank_method=hit.get("rerank_method"),
                    vector_score=(
                        round(float(hit["vector_score"]), 4)
                        if hit.get("vector_score") is not None
                        else None
                    ),
                    rerank_score=(
                        round(float(hit["rerank_score"]), 4)
                        if hit.get("rerank_score") is not None
                        else None
                    ),
                )
            )

        hit_map = {k: hit_at_k(hits, case.expected_keywords, k) for k in self._k_values}
        recall_map = {
            k: round(recall_at_k(hits, case.expected_keywords, k), 4)
            for k in self._k_values
        }
        max_k_val = max(self._k_values)
        coverage = round(
            keyword_coverage_in_top_k(hits, case.expected_keywords, max_k_val), 4
        )
        mrr = round(reciprocal_rank(hits, case.expected_keywords), 4)
        rank = first_hit_rank(hits, case.expected_keywords)
        src_hit = source_hit_at_k(hits, case.expected_sources, max_k_val)

        # 通过标准：Hit@max_k 为真，且若指定来源则来源也需命中
        passed = hit_map[max_k_val]
        if passed and case.expected_sources and src_hit is False:
            passed = False

        return CaseResult(
            case_id=case.id,
            collection_id=case.collection_id,
            question=case.question,
            expected_keywords=case.expected_keywords,
            hit_at_k=hit_map,
            recall_at_k=recall_map,
            mrr=mrr,
            keyword_coverage=coverage,
            source_hit=src_hit,
            first_hit_rank=rank,
            retrieved=retrieved_logs,
            passed=passed,
        )

    def _log_case(self, r: CaseResult) -> None:
        status = "PASS" if r.passed else "FAIL"
        logger.info("-" * 60)
        logger.info("[%s] %s | %s", status, r.case_id, r.collection_id)
        logger.info("问题: %s", r.question)
        logger.info("期望关键词: %s", r.expected_keywords)
        for k in self._k_values:
            logger.info(
                "  Hit@%s=%s Recall@%s=%.2f",
                k,
                r.hit_at_k[k],
                k,
                r.recall_at_k[k],
            )
        logger.info(
            "  MRR=%.4f | 关键词覆盖率=%.2f | 首次命中排名=%s | 来源命中=%s",
            r.mrr,
            r.keyword_coverage,
            r.first_hit_rank,
            r.source_hit,
        )
        for chunk in r.retrieved:
            mark = "★" if chunk.matched_keywords else " "
            logger.info(
                "  %s #%s score=%.4f source=%s keywords=%s",
                mark,
                chunk.rank,
                chunk.score,
                chunk.source,
                chunk.matched_keywords or "-",
            )
            if chunk.rerank_method:
                logger.info(
                    "      rerank=%s vector=%s rerank_score=%s",
                    chunk.rerank_method,
                    chunk.vector_score,
                    chunk.rerank_score,
                )
            logger.info("      预览: %s", chunk.text_preview)

    def _build_summary(self, results: list[CaseResult]) -> EvalSummary:
        n = len(results)
        passed = sum(1 for r in results if r.passed)

        hit_at_k_avg = {
            k: round(sum(1 for r in results if r.hit_at_k[k]) / n, 4) if n else 0.0
            for k in self._k_values
        }
        recall_at_k_avg = {
            k: round(sum(r.recall_at_k[k] for r in results) / n, 4) if n else 0.0
            for k in self._k_values
        }
        mean_mrr = round(sum(r.mrr for r in results) / n, 4) if n else 0.0
        mean_cov = (
            round(sum(r.keyword_coverage for r in results) / n, 4) if n else 0.0
        )

        src_cases = [r for r in results if r.source_hit is not None]
        source_hit_rate = (
            round(sum(1 for r in src_cases if r.source_hit) / len(src_cases), 4)
            if src_cases
            else None
        )

        by_collection: dict[str, dict] = {}
        for r in results:
            coll = r.collection_id
            if coll not in by_collection:
                by_collection[coll] = {"total": 0, "passed": 0}
            by_collection[coll]["total"] += 1
            if r.passed:
                by_collection[coll]["passed"] += 1
        for coll, stat in by_collection.items():
            stat["pass_rate"] = round(stat["passed"] / stat["total"], 4)

        return EvalSummary(
            total_cases=n,
            passed_cases=passed,
            pass_rate=round(passed / n, 4) if n else 0.0,
            hit_at_k=hit_at_k_avg,
            recall_at_k=recall_at_k_avg,
            mean_mrr=mean_mrr,
            mean_keyword_coverage=mean_cov,
            source_hit_rate=source_hit_rate,
            by_collection=by_collection,
        )

    def _log_summary(self, s: EvalSummary) -> None:
        logger.info("=" * 60)
        logger.info("评测汇总")
        logger.info("用例总数=%s 通过=%s 通过率=%.2f%%", s.total_cases, s.passed_cases, s.pass_rate * 100)
        for k in self._k_values:
            logger.info(
                "  Hit@%s=%.2f%% | 平均 Recall@%s=%.2f",
                k,
                s.hit_at_k[k] * 100,
                k,
                s.recall_at_k[k],
            )
        logger.info("  平均 MRR=%.4f | 平均关键词覆盖率=%.2f", s.mean_mrr, s.mean_keyword_coverage)
        if s.source_hit_rate is not None:
            logger.info("  来源命中率=%.2f%%", s.source_hit_rate * 100)
        for coll, stat in s.by_collection.items():
            logger.info(
                "  [%s] %s/%s 通过率=%.2f%%",
                coll,
                stat["passed"],
                stat["total"],
                stat["pass_rate"] * 100,
            )
        logger.info("=" * 60)
