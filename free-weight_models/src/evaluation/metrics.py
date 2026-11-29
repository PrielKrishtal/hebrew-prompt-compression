"""Calculate o200k_base token savings and critical-fact retention metrics."""

import re
import unicodedata
from typing import Any

import tiktoken

O200K = tiktoken.get_encoding("o200k_base")
SPACES = re.compile(r"\s+")


def count_tokens(text: str) -> int:
    """Count tokens with the canonical tokenizer.

    Args:
        text: Text whose tokens should be counted.

    Returns:
        The number of tokens in `text`.
    """
    return len(O200K.encode(text))


def _is_punct_or_symbol(char: str) -> bool:
    """Check whether a character belongs to a Unicode punctuation or symbol category.

    Args:
        char: The character to classify.

    Returns:
        `True` for a punctuation or symbol character, otherwise `False`.
    """
    return bool(char) and unicodedata.category(char)[0] in "PS"


def normalize_for_match(text: str) -> str:
    """Normalize text using the exact Test 3 matching rules.

    Args:
        text: Text to normalize.

    Returns:
        Text with collapsed whitespace and spaces adjacent to punctuation or symbols removed.
    """
    collapsed = SPACES.sub(" ", text).strip()
    kept = []
    for i, char in enumerate(collapsed):
        before = collapsed[i - 1] if i else ""
        after = collapsed[i + 1] if i + 1 < len(collapsed) else ""
        if char == " " and (_is_punct_or_symbol(before) or _is_punct_or_symbol(after)):
            continue
        kept.append(char)
    return "".join(kept)


def facts_kept(facts: list[str], text: str) -> tuple[int, int]:
    """Count critical facts retained in text after Test 3 normalization.

    Args:
        facts: Critical facts to search for.
        text: Compressed text to check.

    Returns:
        A pair containing the number of input facts and the number found in `text`.
    """
    clean_text = normalize_for_match(text)
    clean_facts = [normalize_for_match(f) for f in facts]
    return len(clean_facts), sum(fact in clean_text for fact in clean_facts)


def enrich_with_metrics(record: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Add token savings and critical-fact metrics to a compression record.

    Args:
        record: Compression result containing original and compressed text.
        case: Case data containing the `critical_facts` list.

    Returns:
        A copy of `record` augmented with token and fact-retention metrics.
    """
    tokens_orig = count_tokens(record["original_text"])
    tokens_comp = count_tokens(record["compressed_text"])
    facts_total, facts_ok = facts_kept(case["critical_facts"], record["compressed_text"])

    return {
        **record,
        "tokens_original": tokens_orig,
        "tokens_compressed": tokens_comp,
        "tokens_saved": tokens_orig - tokens_comp,
        "savings_pct": round(100.0 * (1.0 - tokens_comp / tokens_orig), 2),
        "facts_total": facts_total,
        "facts_kept": facts_ok,
        "facts_kept_pct": round(100.0 * facts_ok / facts_total, 2) if facts_total else 0.0,
    }