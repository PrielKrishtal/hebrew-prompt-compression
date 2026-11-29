"""Build and run the LCEL compression chain, including deterministic output cleaning."""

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
    """Remove model-added reasoning blocks and code fences without rewriting the text.

    Args:
        raw_text: Unprocessed text returned by the model.

    Returns:
        A pair containing the cleaned text and whether cleaning changed it.
    """
    cleaned = THINK_BLOCK.sub("", raw_text).strip()
    cleaned = CODE_FENCE.sub("", cleaned).strip()
    return cleaned, cleaned != raw_text.strip()


def _parse_ai_message(message: AIMessage) -> dict[str, Any]:
    """Extract output text and token metadata from a LangChain AI message.

    Args:
        message: Response message returned by the chat model.

    Returns:
        A dictionary containing raw and cleaned text, cleaning status, and provider token counts.
    """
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
    """Build a prompt-to-model chain with retries for transient errors.

    Args:
        cfg: Configuration for the chat model.

    Returns:
        An LCEL runnable that formats prompts, calls the model, and parses its response.
    """
    prompt = build_prompt_template()
    model = build_chat_model(cfg).with_retry(stop_after_attempt=3)
    parser = RunnableLambda(_parse_ai_message)
    return prompt | model | parser


def timed_batch(
    chain: Runnable,
    inputs: list[dict[str, str]],
    max_concurrency: int,
) -> list[dict[str, Any]]:
    """Run a batch through the chain and estimate latency for each output.

    Args:
        chain: LCEL runnable to invoke.
        inputs: Prompt variables for each batch item.
        max_concurrency: Maximum number of concurrent chain invocations.

    Returns:
        Chain outputs, each augmented with an approximate `latency_ms` value.
    """
    if not inputs:
        return []
    started = time.perf_counter()
    outputs = chain.batch(inputs, config={"max_concurrency": max_concurrency})
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    per_item_ms = elapsed_ms / len(outputs)
    for out in outputs:
        out["latency_ms"] = round(per_item_ms, 1)
    return outputs