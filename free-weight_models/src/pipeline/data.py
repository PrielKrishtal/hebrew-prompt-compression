"""Read-only loader for feasibility_test/data/03 Hebrew cases."""

import json
from pathlib import Path
from typing import Any


def load_hebrew_cases(data_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load merged Hebrew cases from cases_he.json (optionally sliced to `limit`)."""
    cases = json.loads(data_path.read_text(encoding="utf-8"))
    return cases if limit is None else cases[:limit]


def case_context(case: dict[str, Any]) -> str:
    """Exact text compressed in Test 3: chat history + blank line + policy doc."""
    return f"{case['history']}\n\n{case['doc']}"


def word_count(text: str) -> int:
    """Whitespace-separated word count (the unit of the teacher word target)."""
    return len(text.split())