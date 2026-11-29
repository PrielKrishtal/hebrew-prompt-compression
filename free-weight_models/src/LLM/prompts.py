"""Load Test 3 teacher prompts and format them for the compression pipeline."""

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
    """Load the teacher prompt blocks verbatim from the Test 3 specification.

    Args:
        spec_path: Path to the Markdown specification containing the prompt blocks.

    Returns:
        A dictionary mapping prompt keys to their text.
    """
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
    """Create a stable short hash of both teacher prompt templates.

    Args:
        prompts: Prompt text keyed by `teacher_he` and `teacher_feedback`.

    Returns:
        The first 16 hexadecimal characters of the prompts' SHA-256 hash.
    """
    payload = json.dumps(
        [prompts["teacher_he"], prompts["teacher_feedback"]],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def fill_template(template: str, **fields: str) -> str:
    """Replace every named template placeholder after validating the supplied keys.

    Args:
        template: Text containing `{name}` placeholders.
        **fields: Values for all placeholders in `template`.

    Returns:
        The template with all placeholders replaced.

    Raises:
        ValueError: If the provided field names do not exactly match the placeholders.
    """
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
    """Build the Test 3 teacher prompt for a case and optional retry feedback.

    Args:
        prompts: Teacher prompt templates.
        original_text: Text to compress.
        n_words: Word count of the original text.
        rate: Requested proportion of words to retain.
        previous_words: Word count from a prior over-length result, if any.

    Returns:
        The complete prompt text sent to the model.
    """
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
    """Create a LangChain template containing one human message.

    Returns:
        A chat prompt template with the `prompt_text` variable.
    """
    return ChatPromptTemplate.from_messages([("human", "{prompt_text}")])