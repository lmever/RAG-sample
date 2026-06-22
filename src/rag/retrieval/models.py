from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ScoredChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float
    source: str
