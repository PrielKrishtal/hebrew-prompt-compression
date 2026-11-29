"""Build and run the LCEL compression chain, including deterministic output cleaning."""

import re
import time
import ast
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

from config import ModelConfig
from llm.models import build_chat_model
from llm.prompts import build_prompt_template

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
HEBREW_ASCII_GERSHAYIM = re.compile(r'(?<=[\u05D0-\u05EA])"(?=[\u05D0-\u05EA])')


def _extract_text(content: Any) -> str:
    """Extract only final text from an AIMessage (handles str or list of content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text" and not block.get("thought"):
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def clean_model_output(raw_text: str) -> tuple[str, bool]:
    """Unwrap stringified blocks if cached, strip <think>/fences, and normalize Hebrew quotes."""
    text = raw_text.strip()
    if text.startswith("[{") and "'text':" in text:
        try:
            blocks = ast.literal_eval(text)
            if isinstance(blocks, list):
                text = _extract_text(blocks).strip()
        except (ValueError, SyntaxError):
            pass
    cleaned = THINK_BLOCK.sub("", text).strip()
    cleaned = CODE_FENCE.sub("", cleaned).strip()
    cleaned = HEBREW_ASCII_GERSHAYIM.sub("״", cleaned)
    return cleaned, cleaned != raw_text.strip()


def _parse_ai_message(message: AIMessage) -> dict[str, Any]:
    """Extract raw text, cleaned text, and provider token metadata from an AIMessage."""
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


TRANSIENT_MARKERS = (
    "503",
    "429",
    "504",
    "500",
    "unavailable",
    "resource_exhausted",
    "overloaded",
    "timeout",
)


def _is_transient_error(exc: Exception) -> bool:
    """Return True for temporary server/rate-limit errors worth waiting out."""
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_MARKERS)


def build_compression_chain(cfg: ModelConfig) -> Runnable:
    """Build the full LCEL chain (retries are handled visibly in timed_batch)."""
    prompt = build_prompt_template()
    model = build_chat_model(cfg)
    parser = RunnableLambda(_parse_ai_message)
    return prompt | model | parser


def timed_batch(
    chain: Runnable,
    inputs: list[dict[str, str]],
    max_concurrency: int,
    max_retries: int = 5,
) -> list[dict[str, Any]]:
    """Invoke the LCEL chain on a batch, waiting out temporary 503/429 server spikes."""
    if not inputs:
        return []
    for attempt in range(max_retries):
        started = time.perf_counter()
        try:
            outputs = chain.batch(inputs, config={"max_concurrency": max_concurrency})
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            per_item_ms = elapsed_ms / len(outputs)
            for out in outputs:
                out["latency_ms"] = round(per_item_ms, 1)
            return outputs
        except Exception as exc:
            if not _is_transient_error(exc) or attempt + 1 == max_retries:
                raise
            wait_s = min(15 * (2**attempt), 90)
            print(f"\nServer busy (503/429), retrying in {wait_s}s ({attempt + 1}/{max_retries - 1})...")
            time.sleep(wait_s)
    raise RuntimeError("Unreachable")