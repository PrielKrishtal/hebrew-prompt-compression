"""Build and run LCEL chains for Teacher compression and Chatbot/Judge JSON stages."""

import re
import time
from typing import Any, TypeVar

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ValidationError

from config import ModelConfig
from llm.models import build_chat_model
from llm.prompts import build_prompt_template

T = TypeVar("T", bound=BaseModel)

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
HEBREW_ASCII_GERSHAYIM = re.compile(r'(?<=[\u05D0-\u05EA])"(?=[\u05D0-\u05EA])')
TRANSIENT_MARKERS = ("503", "429", "504", "500", "unavailable", "resource_exhausted", "overloaded", "timeout")


def _extract_text(content: Any) -> str:
    """Extract only final text from an AIMessage (ignores thinking blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text" and not block.get("thought"))
        )
    return str(content)


def _strip_wrappers(raw_text: str) -> str:
    """Strip <think> blocks and outer markdown code fences."""
    cleaned = THINK_BLOCK.sub("", raw_text.strip()).strip()
    return CODE_FENCE.sub("", cleaned).strip()


def clean_model_output(raw_text: str) -> tuple[str, bool]:
    """Clean Teacher output: strip wrappers and normalize Hebrew acronym quotes."""
    cleaned = HEBREW_ASCII_GERSHAYIM.sub("״", _strip_wrappers(raw_text))
    return cleaned, cleaned != raw_text.strip()


def parse_json_response(raw_text: str, schema: type[T]) -> tuple[T | None, str | None]:
    """Extract JSON from an LLM reply and validate it against a Pydantic schema."""
    candidate = _strip_wrappers(raw_text)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end > start:
        candidate = candidate[start : end + 1]
    try:
        return schema.model_validate_json(candidate), None
    except ValidationError as err:
        if HEBREW_ASCII_GERSHAYIM.search(candidate):
            try:
                return schema.model_validate_json(HEBREW_ASCII_GERSHAYIM.sub("״", candidate)), None
            except ValidationError:
                pass
        return None, str(err)


def _parse_ai_message(message: AIMessage) -> dict[str, Any]:
    """Extract raw/cleaned text and provider token counts from an AIMessage."""
    raw_text = _extract_text(message.content)
    cleaned_text, was_cleaned = clean_model_output(raw_text)
    usage = getattr(message, "usage_metadata", None) or {}
    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "was_cleaned": was_cleaned,
        "provider_input_tokens": usage.get("input_tokens", 0),
        "provider_output_tokens": usage.get("output_tokens", 0),
    }


def build_chain(cfg: ModelConfig) -> Runnable:
    """Build the standard LCEL chain (reused by Teacher, Chatbot, and Judge)."""
    return build_prompt_template() | build_chat_model(cfg) | RunnableLambda(_parse_ai_message)


build_compression_chain = build_chain  # Keeps pipeline/runner.py compatible


def timed_batch(
    chain: Runnable,
    inputs: list[dict[str, str]],
    max_concurrency: int,
    max_retries: int = 5,
) -> list[dict[str, Any]]:
    """Invoke the LCEL chain on a batch, waiting out temporary server/timeout spikes."""
    if not inputs:
        return []
    for attempt in range(max_retries):
        started = time.perf_counter()
        try:
            outputs = chain.batch(inputs, config={"max_concurrency": max_concurrency})
            per_item_ms = (time.perf_counter() - started) * 1000.0 / len(outputs)
            for out in outputs:
                out["latency_ms"] = round(per_item_ms, 1)
            return outputs
        except Exception as exc:
            is_transient = any(m in str(exc).lower() for m in TRANSIENT_MARKERS)
            if not is_transient or attempt + 1 == max_retries:
                raise
            wait_s = min(15 * (2**attempt), 90)
            print(f"\nTransient error ({type(exc).__name__}), retrying in {wait_s}s ({attempt + 1}/{max_retries - 1})...")
            time.sleep(wait_s)
    raise RuntimeError("Unreachable")