"""Load Hebrew evaluation cases and derive the text and word counts used by the pipeline."""

import json
from pathlib import Path
from typing import Any


def load_hebrew_cases(data_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load Hebrew cases from a JSON file, optionally limiting the result count.

    Args:
        data_path: Path to the JSON file containing the cases.
        limit: Maximum number of cases to return, or `None` for all cases.

    Returns:
        The loaded cases, preserving their source order.
    """
    cases = json.loads(data_path.read_text(encoding="utf-8"))
    return cases if limit is None else cases[:limit]


def case_context(case: dict[str, Any]) -> str:
    """Combine the case history and document in the exact Test 3 format.

    Args:
        case: Case data containing `history` and `doc` fields.

    Returns:
        The history, a blank line, and the document.
    """
    return f"{case['history']}\n\n{case['doc']}"


def word_count(text: str) -> int:
    """Count whitespace-separated words, the unit used for teacher targets.

    Args:
        text: Text whose words should be counted.

    Returns:
        The number of whitespace-separated words.
    """
    return len(text.split())