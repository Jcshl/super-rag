"""RAG 评测命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.eval.runner import RAGEvalRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 检索评测")
    parser.add_argument("--cases", type=Path, default=None, help="测试集 JSON 路径")
    parser.add_argument("--k", default="1,3,5", help="K 值，逗号分隔")
    parser.add_argument("--reindex", action="store_true", help="评测前重建索引")
    args = parser.parse_args()

    k_values = [int(x.strip()) for x in args.k.split(",") if x.strip()]
    runner = RAGEvalRunner(k_values=k_values)
    summary, log_file, json_file = runner.run(
        dataset_path=args.cases,
        reindex=args.reindex,
    )

    print("\n=== RAG 评测完成 ===")
    print(f"通过率: {summary.pass_rate * 100:.1f}% ({summary.passed_cases}/{summary.total_cases})")
    for k, rate in summary.hit_at_k.items():
        print(f"  Hit@{k}: {rate * 100:.1f}%")
    for k, rate in summary.recall_at_k.items():
        print(f"  平均 Recall@{k}: {rate * 100:.1f}%")
    print(f"  平均 MRR: {summary.mean_mrr:.4f}")
    print(f"日志: {log_file}")
    print(f"报告: {json_file}")


if __name__ == "__main__":
    main()
