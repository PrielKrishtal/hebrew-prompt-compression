"""Token savings (o200k_base) and critical_facts survival (exact Test 3 definitions)."""

import re
import unicodedata
from typing import Any

import tiktoken

O200K = tiktoken.get_encoding("o200k_base")
SPACES = re.compile(r"\s+")


def count_tokens(text: str) -> int:
    """Count tokens using the spec's canonical o200k_base tokenizer."""
    return len(O200K.encode(text))


def _is_punct_or_symbol(char: str) -> bool:
    return bool(char) and unicodedata.category(char)[0] in "PS"


def normalize_for_match(text: str) -> str:
    """Collapse whitespace and drop spaces around punctuation/symbols (exact Test 3 rule)."""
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
    """Return (total_facts, kept_facts) after Test 3 normalization."""
    clean_text = normalize_for_match(text)
    clean_facts = [normalize_for_match(f) for f in facts]
    return len(clean_facts), sum(fact in clean_text for fact in clean_facts)


def enrich_with_metrics(record: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Add token counts, savings %, and facts_kept % onto one compression record."""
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