"""LCEL compression chain: prompt | model | deterministic output cleaner."""

import re
import time
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

from config import ModelConfig
from llm.models import build_chat_model
from llm.prompts import build_prompt_template

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def clean_model_output(raw_text: str) -> tuple[str, bool]:
    """Strip <think> tags and code fences that open-weight models sometimes add.
    Returns (cleaned_text, was_cleaned). Never modifies the Hebrew wording."""
    cleaned = THINK_BLOCK.sub("", raw_text).strip()
    cleaned = CODE_FENCE.sub("", cleaned).strip()
    return cleaned, cleaned != raw_text.strip()


def _parse_ai_message(message: AIMessage) -> dict[str, Any]:
    """Extract raw text, cleaned text, and provider token metadata from an AIMessage."""
    raw_text = message.content if isinstance(message.content, str) else str(message.content)
    cleaned_text, was_cleaned = clean_model_output(raw_text)
    usage = getattr(message, "usage_metadata", None) or {}
    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "was_cleaned": was_cleaned,
        "provider_input_tokens": usage.get("input_tokens", 0),
        "provider_output_tokens": usage.get("output_tokens", 0),
    }


def build_compression_chain(cfg: ModelConfig) -> Runnable:
    """Build the full LCEL chain with automatic retries on transient errors."""
    prompt = build_prompt_template()
    model = build_chat_model(cfg).with_retry(stop_after_attempt=3)
    parser = RunnableLambda(_parse_ai_message)
    return prompt | model | parser


def timed_batch(
    chain: Runnable,
    inputs: list[dict[str, str]],
    max_concurrency: int,
) -> list[dict[str, Any]]:
    """Invoke the LCEL chain on a batch and attach approximate per-item latency."""
    if not inputs:
        return []
    started = time.perf_counter()
    outputs = chain.batch(inputs, config={"max_concurrency": max_concurrency})
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    per_item_ms = elapsed_ms / len(outputs)
    for out in outputs:
        out["latency_ms"] = round(per_item_ms, 1)
    return outputs