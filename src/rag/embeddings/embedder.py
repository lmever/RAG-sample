from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from rag.config import ConfigLoader


@lru_cache(maxsize=1)
def get_embedder() -> Embeddings:
    config = ConfigLoader()
    provider = config.get("embeddings.provider", "openai_compatible")
    if provider == "openai_compatible":
        return OpenAIEmbeddings(
            model=config.get("embeddings.model", "text-embedding-3-small"),
            api_key=config.get_secret("embeddings.api_key_env"),
            base_url=config.get("embeddings.base_url"),
        )
    if provider == "local":
        # 国内访问 huggingface.co 常超时，默认走镜像 hf-mirror.com（可用 HF_ENDPOINT 覆盖）。
        os.environ.setdefault("HF_ENDPOINT", config.get("embeddings.hf_endpoint", "https://hf-mirror.com"))
        from langchain_community.embeddings import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=config.get("embeddings.local_model", "BAAI/bge-m3"),
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    raise ValueError(f"Unsupported embeddings provider: {provider}")
