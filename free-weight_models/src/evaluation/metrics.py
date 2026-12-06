"""Calculate o200k_base token savings, critical-fact retention, and QA accuracy metrics."""

import re
import unicodedata
from typing import Any

import tiktoken

O200K = tiktoken.get_encoding("o200k_base")
SPACES = re.compile(r"\s+")


def count_tokens(text: str) -> int:
    return len(O200K.encode(text))


def _is_punct_or_symbol(char: str) -> bool:
    return bool(char) and unicodedata.category(char)[0] in "PS"


def normalize_for_match(text: str) -> str:
    """Collapse whitespace and drop spaces touching punctuation/symbols (exact Test 3 rule)."""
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
    return len(facts), sum(normalize_for_match(f) in clean_text for f in facts)


def enrich_with_metrics(record: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Add Stage 1 token savings and critical-fact metrics to one compression record."""
    t_orig = count_tokens(record["original_text"])
    t_comp = count_tokens(record["compressed_text"])
    f_total, f_ok = facts_kept(case["critical_facts"], record["compressed_text"])
    return {
        **record,
        "tokens_original": t_orig,
        "tokens_compressed": t_comp,
        "tokens_saved": t_orig - t_comp,
        "savings_pct": round(100.0 * (1.0 - t_comp / t_orig), 2),
        "facts_total": f_total,
        "facts_kept": f_ok,
        "facts_kept_pct": round(100.0 * f_ok / f_total, 2) if f_total else 0.0,
    }


def enrich_with_qa_metrics(judged_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add QA accuracy % and accuracy_drop vs. each case's uncompressed 'original' baseline."""
    def _acc(verdicts: list[bool]) -> float:
        return round(100.0 * sum(verdicts) / len(verdicts), 2) if verdicts else 0.0

    orig_acc = {r["case_id"]: _acc(r["judge_correct"]) for r in judged_records if r["model_id"] == "original"}
    enriched = []
    for rec in judged_records:
        verdicts = rec["judge_correct"]
        acc = _acc(verdicts)
        base = orig_acc.get(rec["case_id"])
        enriched.append({
            **rec,
            "qa_total": len(verdicts),
            "qa_correct": sum(verdicts),
            "accuracy_pct": acc,
            "original_accuracy_pct": base,
            "accuracy_drop": round(base - acc, 2) if base is not None else None,
        })
    return enriched