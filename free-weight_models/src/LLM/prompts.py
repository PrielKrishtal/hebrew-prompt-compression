"""Read Test 3 teacher prompts verbatim from 03_spec.md and wrap them for LangChain."""

import hashlib
import json
import re
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

PROMPT_TITLES = {
    "teacher_he": "Teacher (Hebrew)",
    "teacher_feedback": "Teacher length feedback",
}
PLACEHOLDER = re.compile(r"\{([a-z0-9_]+)\}")


def load_spec_prompts(spec_path: Path) -> dict[str, str]:
    """Read each prompt verbatim from 03_spec.md (exact same parser as feasibility Test 3)."""
    lines = spec_path.read_text(encoding="utf-8").splitlines()
    prompts: dict[str, str] = {}
    for key, title in PROMPT_TITLES.items():
        start = lines.index(f"### {title}") + 1
        block = []
        for line in lines[start:]:
            if not line.strip():
                break
            block.append(line)
        prompts[key] = "\n".join(block)
    return prompts


def teacher_prompt_sha(prompts: dict[str, str]) -> str:
    """Short hash of the teacher prompt templates so cache keys track prompt edits."""
    payload = json.dumps(
        [prompts["teacher_he"], prompts["teacher_feedback"]],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def fill_template(template: str, **fields: str) -> str:
    """Replace {name} placeholders strictly so missing/extra keys fail fast."""
    expected = set(PLACEHOLDER.findall(template))
    if expected != set(fields):
        raise ValueError(f"Template placeholders {sorted(expected)} != {sorted(fields)}")
    for name, value in fields.items():
        template = template.replace(f"{{{name}}}", value)
    return template


def format_teacher_text(
    prompts: dict[str, str],
    original_text: str,
    n_words: int,
    rate: float,
    previous_words: int | None = None,
) -> str:
    """Assemble the exact Test 3 single-message prompt (with optional length feedback)."""
    target_words = round(n_words * rate)
    header = fill_template(
        prompts["teacher_he"],
        n_words=str(n_words),
        target_words=str(target_words),
        pct=str(round(rate * 100)),
    )
    body = f"{header}\n\n{original_text}"
    if previous_words is not None:
        feedback = fill_template(
            prompts["teacher_feedback"],
            actual_words=str(previous_words),
            target_words=str(target_words),
        )
        body = f"{body}\n\n{feedback}"
    return body


def build_prompt_template() -> ChatPromptTemplate:
    """Single-human-message LangChain template (matches Test 3 & works on Gemma/Qwen)."""
    return ChatPromptTemplate.from_messages([("human", "{prompt_text}")])