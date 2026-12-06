"""Read Test 3 prompts (Teacher, Chatbot, Judge) verbatim from 03_spec.md for LangChain."""

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

N_QUESTIONS = 3
CHATBOT_NOTE_MARKER = "(answer_language"

PROMPT_TITLES = {
    "teacher_he": "Teacher (Hebrew)",
    "teacher_feedback": "Teacher length feedback",
    "chatbot": "Chatbot",
    "judge": "Judge (blind: never sees the method)",
}
PLACEHOLDER = re.compile(r"\{([a-z0-9_]+)\}")


def load_spec_prompts(spec_path: Path) -> dict[str, str]:
    """Read each prompt verbatim from 03_spec.md (matches feasibility Test 3 parser)."""
    lines = spec_path.read_text(encoding="utf-8").splitlines()
    prompts: dict[str, str] = {}
    for key, title in PROMPT_TITLES.items():
        start = lines.index(f"### {title}") + 1
        block = []
        for line in lines[start:]:
            if not line.strip() or line.startswith(CHATBOT_NOTE_MARKER):
                break
            block.append(line)
        prompts[key] = "\n".join(block)
    return prompts


def _prompt_sha(parts: Sequence[str]) -> str:
    """Short deterministic SHA-256 hash so cache keys track any prompt wording edits."""
    payload = json.dumps(list(parts), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def teacher_prompt_sha(prompts: dict[str, str]) -> str:
    return _prompt_sha([prompts["teacher_he"], prompts["teacher_feedback"]])


def chatbot_prompt_sha(prompts: dict[str, str]) -> str:
    return _prompt_sha([prompts["chatbot"]])


def judge_prompt_sha(prompts: dict[str, str]) -> str:
    return _prompt_sha([prompts["judge"]])


def fill_template(template: str, **fields: str) -> str:
    """Replace {name} placeholders strictly while leaving literal JSON braces untouched."""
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
    """Assemble the exact Test 3 single-message Teacher prompt (with optional length feedback)."""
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


def format_chatbot_text(
    prompts: dict[str, str],
    context_text: str,
    questions: Sequence[str],
    answer_language: str = "Hebrew",
) -> str:
    """Assemble the exact Test 3 Chatbot prompt for one context text and 3 questions."""
    if len(questions) != N_QUESTIONS:
        raise ValueError(f"Expected {N_QUESTIONS} questions, got {len(questions)}")
    q_fields = {f"q{i + 1}": question for i, question in enumerate(questions)}
    return fill_template(
        prompts["chatbot"],
        answer_language=answer_language,
        context=context_text,
        **q_fields,
    )


def format_judge_text(
    prompts: dict[str, str],
    questions: Sequence[str],
    correct_answers: Sequence[str],
    given_answers: Sequence[str],
) -> str:
    """Assemble the exact Test 3 blind Judge prompt (never includes model or keep rate)."""
    if not (len(questions) == len(correct_answers) == len(given_answers) == N_QUESTIONS):
        raise ValueError(
            f"Expected {N_QUESTIONS} items each, got "
            f"q={len(questions)}, a={len(correct_answers)}, g={len(given_answers)}"
        )
    fields: dict[str, str] = {}
    for i in range(N_QUESTIONS):
        fields[f"q{i + 1}"] = questions[i]
        fields[f"a{i + 1}"] = correct_answers[i]
        fields[f"g{i + 1}"] = given_answers[i]
    return fill_template(prompts["judge"], **fields)


def build_prompt_template() -> ChatPromptTemplate:
    """Single-human-message LangChain template (reused by Teacher, Chatbot, and Judge)."""
    return ChatPromptTemplate.from_messages([("human", "{prompt_text}")])