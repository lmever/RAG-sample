from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

from rag.config import ConfigLoader


def setup_logging(config: ConfigLoader | None = None) -> None:
    config = config or ConfigLoader()
    logs_dir = config.get_path("paths.logs_dir", "data/logs")
    logs_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}",
    )
    logger.add(
        logs_dir / "rag_{time:YYYYMMDD}.log",
        level="DEBUG",
        rotation="10 MB",
        retention="14 days",
        encoding="utf-8",
    )
