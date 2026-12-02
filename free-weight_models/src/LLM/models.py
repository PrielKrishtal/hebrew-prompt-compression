"""Create a LangChain chat model from the configured provider and model settings."""

import os

from langchain_core.language_models.chat_models import BaseChatModel

from config import ModelConfig


def build_chat_model(cfg: ModelConfig) -> BaseChatModel:
    """Construct the LangChain chat model selected by the configuration.

    Args:
        cfg: Provider, model, and generation settings.

    Returns:
        A configured LangChain chat model.

    Raises:
        RuntimeError: If a required provider API key is missing.
        ValueError: If the configured provider is unsupported.
    """
    if cfg.provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = {
            "model": cfg.model,
            "temperature": cfg.temperature,
            "num_ctx": cfg.num_ctx,
        }
        if cfg.base_url:
            kwargs["base_url"] = cfg.base_url
        if cfg.reasoning is not None:
            # Maps to Ollama's `think` field for reasoning models like Qwen3
            kwargs["reasoning"] = cfg.reasoning
        return ChatOllama(**kwargs)

    if cfg.provider == "openai_compatible":
        from langchain_openai import ChatOpenAI

        api_key = os.environ.get(cfg.api_key_env or "", "")
        if not api_key:
            raise RuntimeError(f"Missing env var {cfg.api_key_env} for model {cfg.id}")
        return ChatOpenAI(
            model=cfg.model,
            base_url=cfg.base_url,
            api_key=api_key,
            temperature=cfg.temperature,
        )

    if cfg.provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        env_name = cfg.api_key_env or "GEMINI_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise RuntimeError(f"Missing {env_name} in .env")
        kwargs = {
            "model": cfg.model,
            "api_key": api_key,
            "temperature": cfg.temperature,
            "max_output_tokens": cfg.max_output_tokens,
            "timeout": 180,
            "max_retries": 0,
        }
        if cfg.reasoning is False:
            kwargs["thinking_level"] = "minimal"
        elif cfg.reasoning is True:
            kwargs["thinking_level"] = "high"
        return ChatGoogleGenerativeAI(**kwargs)

    raise ValueError(f"Unsupported provider: {cfg.provider}")