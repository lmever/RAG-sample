from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from rag.config import ConfigLoader


@lru_cache(maxsize=1)
def get_chat_llm() -> BaseChatModel:
    config = ConfigLoader()
    provider = config.get("llm.provider", "openai_compatible")
    if provider == "openai_compatible":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.get("llm.model", "deepseek-chat"),
            api_key=config.get_secret("llm.api_key_env"),
            base_url=config.get("llm.base_url"),
            temperature=float(config.get("llm.temperature", 0.1)),
            max_tokens=int(config.get("llm.max_tokens", 2048)),
        )
    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise RuntimeError(
                "Anthropic provider requires optional dependencies. "
                "Install with: pip install -e .[anthropic]"
            ) from exc

        kwargs = {
            "model": config.get("llm.model", "ark-code-latest"),
            "api_key": config.get_secret("llm.api_key_env"),
            "temperature": float(config.get("llm.temperature", 0.1)),
            "max_tokens": int(config.get("llm.max_tokens", 2048)),
        }
        base_url = config.get("llm.base_url")
        if base_url:
            kwargs["base_url"] = base_url
        return ChatAnthropic(**kwargs)
    raise ValueError(f"Unsupported LLM provider: {provider}")
