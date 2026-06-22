from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = re.compile(r"[​‌‍﻿]")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize text extracted from enterprise documents."""

    text = unicodedata.normalize("NFC", text or "")
    text = _ZERO_WIDTH.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def is_mostly_cjk(text: str) -> bool:
    if not text:
        return False
    cjk = sum(1 for char in text if "一" <= char <= "鿿")
    letters = sum(1 for char in text if char.isalpha())
    return bool(letters) and cjk / letters > 0.35
