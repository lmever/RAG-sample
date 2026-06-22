from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from loguru import logger

from rag.config import ConfigLoader
from rag.evaluation.dataset import GoldItem, load_dataset
from rag.evaluation.judge import judge_faithfulness
from rag.evaluation.metrics import (
    is_refusal,
    recall_at_k,
    reciprocal_rank,
    refusal_correctness,
)


@dataclass(slots=True)
class ItemResult:
    question: str
    answerable: bool
    answer: str
    recall_at_k: float
    reciprocal_rank: float
    faithfulness: float
    refusal_correct: float
    refused: bool


@dataclass(slots=True)
class EvalSummary:
    n: int
    recall_at_k: float
    mrr: float
    faithfulness: float
    refusal_accuracy: float
    k: int
    items: list[ItemResult] = field(default_factory=list)


def run_evaluation(
    dataset_path: str | Path | None = None,
    k: int = 5,
    use_judge: bool = True,
    config: ConfigLoader | None = None,
) -> EvalSummary:
    config = config or ConfigLoader()
    items = load_dataset(dataset_path, config)
    from rag.agent.graph import ask
    from rag.retrieval.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(config).load()
    llm = None
    if use_judge:
        from rag.agent.llm_factory import get_chat_llm

        llm = get_chat_llm()

    results: list[ItemResult] = []
    for index, item in enumerate(items, start=1):
        logger.info(f"[{index}/{len(items)}] {item.question}")
        retrieved = retriever.retrieve(item.question, top_k=k)
        response = ask(item.question, session_id=f"eval-{index}", config=config)
        answer = response.get("answer", "")
        faith = (
            judge_faithfulness(item.question, answer, retrieved, llm=llm)
            if use_judge
            else 1.0
        )
        results.append(
            ItemResult(
                question=item.question,
                answerable=item.answerable,
                answer=answer,
                recall_at_k=recall_at_k(item.expected_sources, retrieved, k),
                reciprocal_rank=reciprocal_rank(item.expected_sources, retrieved),
                faithfulness=faith,
                refusal_correct=refusal_correctness(item.answerable, answer),
                refused=is_refusal(answer),
            )
        )

    summary = _summarize(results, k)
    _write_results(summary, config)
    return summary


def _summarize(results: list[ItemResult], k: int) -> EvalSummary:
    n = len(results) or 1
    answerable = [r for r in results if r.answerable] or results
    return EvalSummary(
        n=len(results),
        recall_at_k=sum(r.recall_at_k for r in answerable) / (len(answerable) or 1),
        mrr=sum(r.reciprocal_rank for r in answerable) / (len(answerable) or 1),
        faithfulness=sum(r.faithfulness for r in results) / n,
        refusal_accuracy=sum(r.refusal_correct for r in results) / n,
        k=k,
        items=results,
    )


def _write_results(summary: EvalSummary, config: ConfigLoader) -> Path:
    results_dir = config.project_root / "data" / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    # 文件名用结果指标而非时间戳（运行环境禁用了 wall-clock）。
    out_path = results_dir / "latest.json"
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(summary), file, ensure_ascii=False, indent=2)
    logger.info(f"Wrote evaluation results to {out_path}")
    return out_path
