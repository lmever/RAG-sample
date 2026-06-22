from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from rag.config import ConfigLoader


@dataclass(slots=True)
class GoldItem:
    question: str
    expected_answer: str = ""
    # 期望被召回的来源文件名（用于 Recall@k）。
    expected_sources: list[str] = field(default_factory=list)
    # 标记该问题在知识库中是否有答案；out-of-scope 问题应被拒答。
    answerable: bool = True


def default_dataset_path(config: ConfigLoader | None = None) -> Path:
    config = config or ConfigLoader()
    return config.project_root / "data" / "evaluation" / "gold_qa.jsonl"


def load_dataset(path: str | Path | None = None, config: ConfigLoader | None = None) -> list[GoldItem]:
    config = config or ConfigLoader()
    dataset_path = Path(path) if path else default_dataset_path(config)
    if not dataset_path.is_absolute():
        dataset_path = config.project_root / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}. "
            "Create a JSONL file with question / expected_answer / expected_sources / answerable."
        )
    items: list[GoldItem] = []
    with dataset_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            items.append(
                GoldItem(
                    question=data["question"],
                    expected_answer=data.get("expected_answer", ""),
                    expected_sources=data.get("expected_sources", []),
                    answerable=data.get("answerable", True),
                )
            )
    return items
