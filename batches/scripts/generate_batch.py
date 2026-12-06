"""Generate Hebrew customer-service cases (batch.json) with a local vLLM server
(or any other OpenAI-compatible API, e.g. DeepSeek, by changing --base-url and --model).

The generation prompt lives in its own Markdown file
(default: batches/prompts/batch_prompt_v2.md), so you can edit the prompt
without touching this code.

How it works:
  1. The 128 case IDs (8 domains x 16, see DOMAINS) are split into chunks
     (default 5 cases, so request + answer fit the server's context window).
  2. Each chunk is one stateless call to the server through the `openai` library:
       system = the prompt file + a short harness note (JSON-only replies, no "continue")
       human  = the IDs to write + a one-line summary of every earlier case and of
                every existing case given with --existing, so the model can follow
                the "never reuse names/companies/plans" rules.
  3. Before each call the request is measured with vLLM's /tokenize endpoint.
     If it no longer leaves room for the answer, the run stops with a clear message
     (it never sends a request that cannot fit). Servers without /tokenize (hosted
     APIs) skip this check.
  4. The reply is parsed and every case is checked against the prompt's self-check
     (plus: the company in the agent's introduction must not repeat an earlier one).
     Valid cases are kept; only the failed IDs are requested again, with the list of
     errors, up to --max-attempts times. The reasons are also written to the log.
  5. batch.json is rewritten after every call, so a stopped run resumes where it ended.

IDs: the model writes the prompt's IDs (ins_01 ...). On save they get the run
number: --run 1 -> ins_1_01. On resume they are mapped back.

Output, one folder per run:
  <out-dir>/<model-slug>_run<N>/batch.json    the dataset (JSON array, UTF-8, indent 2)
  <out-dir>/<model-slug>_run<N>/report.json   settings, failed IDs, per-case warnings
  <out-dir>/<model-slug>_run<N>/raw/          every raw model reply (not for git)

Requirements: pip install openai

Usage (vLLM server already running on localhost:8000):
  python generate_batch.py --run 1 --existing batches/feasibility/cases_he.json --dry-run
  python generate_batch.py --run 1 --existing batches/feasibility/cases_he.json --limit 5
  python generate_batch.py --run 1 --existing batches/feasibility/cases_he.json --ids travel_01 it_06
  python generate_batch.py --run 1 --existing batches/feasibility/cases_he.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

log = logging.getLogger("generate_batch")


# ---------------------------------------------------------------------------
# Dataset spec. Keep in sync with the prompt file.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Domain:
    """One domain of the dataset: ID prefix, 'domain' value and number of cases."""
    prefix: str  # ID prefix, e.g. "ins" -> ins_01
    value: str  # value of the "domain" key
    count: int


DOMAINS: tuple[Domain, ...] = (
    Domain("ins", "insurance", 16),
    Domain("tel", "telecom", 16),
    Domain("bank", "banking", 16),
    Domain("health", "health_fund", 16),
    Domain("shop", "online_shopping", 16),
    Domain("util", "utilities", 16),
    Domain("it", "it_support", 16),
    Domain("travel", "travel", 16),
)

KEY_ORDER: tuple[str, ...] = (
    "id",
    "domain",
    "history",
    "doc",
    "questions",
    "correct_answers",
    "critical_facts",
)


@dataclass(frozen=True)
class LengthTarget:
    """Word-count targets (min, max) for one pattern position."""

    total: tuple[int, int]
    history: tuple[int, int]
    doc: tuple[int, int]


# "Length and style pattern" table, positions 1-8 (09-16 repeat it).
LENGTH_PATTERN: dict[int, LengthTarget] = {
    1: LengthTarget(total=(220, 275), history=(100, 120), doc=(130, 160)),
    2: LengthTarget(total=(350, 430), history=(190, 220), doc=(170, 210)),
    3: LengthTarget(total=(560, 680), history=(390, 450), doc=(180, 230)),
    4: LengthTarget(total=(210, 250), history=(60, 80), doc=(140, 160)),
    5: LengthTarget(total=(350, 410), history=(180, 200), doc=(160, 190)),
    6: LengthTarget(total=(230, 270), history=(95, 110), doc=(130, 160)),
    7: LengthTarget(total=(360, 410), history=(200, 230), doc=(150, 180)),
    8: LengthTarget(total=(580, 680), history=(390, 450), doc=(180, 220)),
}

DOC_WORDS = (120, 250)  # hard rule for every doc
HISTORY_TURNS = (4, 8)
N_QUESTIONS = 3
FACTS_COUNT = (8, 15)
ANSWER_WORDS = (1, 8)
CUSTOMER, AGENT = "לקוח: ", "נציג: "
FORBIDDEN_QUOTES = ('"', "“", "”", "„")  # " “ ” „

HARNESS_NOTE = """
## Harness note (replaces the "Generating in chunks" section)
- A script calls you, not a person. You cannot create files, and nobody will say "continue".
- Each request lists the exact case IDs to write and each case's pattern position. Write exactly those cases, in that order, and no others.
- Reply with one JSON object of the form {"cases": [ ...case objects... ]} and nothing else: no markdown fences, no comments, no text before or after it.
- Each request also lists the earlier cases. Treat that list as "the earlier chunks in this conversation" for the uniqueness rules.
- Run the self-check on every case before you reply.
"""


# ---------------------------------------------------------------------------
# Schedule: which IDs exist and which pattern position each one uses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseSlot:
    """One case to generate: its ID, domain and pattern position (1-8)."""
    id: str
    domain: str
    position: int  # 1-8, row of LENGTH_PATTERN


def build_schedule(domains: Sequence[Domain] = DOMAINS) -> list[CaseSlot]:
    """All case slots in dataset order: ins_01..ins_16, tel_01.., ..."""
    return [
        CaseSlot(id=f"{d.prefix}_{n:02d}", domain=d.value, position=(n - 1) % 8 + 1)
        for d in domains
        for n in range(1, d.count + 1)
    ]


def chunked(items: Sequence[CaseSlot], size: int) -> Iterator[list[CaseSlot]]:
    """Split the case slots into lists of at most `size` items."""
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


# ---------------------------------------------------------------------------
# Run IDs: the model writes ins_01, the saved file has ins_<run>_01
# ---------------------------------------------------------------------------

_RUN_ID = re.compile(r"^(?P<prefix>[a-z]+)_(?P<run>\d+)_(?P<num>\d{2})$")


def to_run_id(slot_id: str, run: int) -> str:
    """Add the run number to a prompt ID: ins_01 -> ins_<run>_01."""
    prefix, num = slot_id.rsplit("_", 1)
    return f"{prefix}_{run}_{num}"


def from_run_id(run_id: str) -> str:
    """ins_1_01 -> ins_01. IDs without a run number are returned unchanged."""
    m = _RUN_ID.match(run_id)
    return f"{m['prefix']}_{m['num']}" if m else run_id


# ---------------------------------------------------------------------------
# Validation: the prompt's self-check, done in code
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """Problems found in one case: errors reject it, warnings are only reported."""
    errors: list[str] = field(default_factory=list)  # case is rejected and re-requested
    warnings: list[str] = field(default_factory=list)  # case is kept, issue is reported


def word_count(text: str) -> int:
    """Number of words, counted by splitting on whitespace (as the prompt defines it)."""
    return len(text.split())


def in_range(value: int, bounds: tuple[int, int], tolerance: float = 0.0) -> bool:
    """True if value is within (low, high), widened by `tolerance` (0.10 = 10%)."""
    low, high = bounds
    return low * (1 - tolerance) <= value <= high * (1 + tolerance)


def doc_title(doc: str) -> str:
    """The doc's first sentence, 'נושא – שם המסלול/החברה.'"""
    return doc.split(". ", 1)[0].strip()


def first_agent_line(history: str) -> str:
    """The agent's first line in the history, without the 'נציג: ' prefix."""
    for line in history.split("\n"):
        if line.startswith(AGENT):
            return line.removeprefix(AGENT).strip()
    return ""


# Words that describe a kind of company, not its name ("ביטוח", "מוקד" ...).
_GENERIC_COMPANY_WORDS = frozenset(
    ["ביטוח", "חברת", "חברה", "מוקד", "מחלקת", "מחלקה", "שירות", "לקוחות", "תמיכה", "תביעות", "מרכז", "קופת", "חולים", "בנק", "סניף", "צוות", "אגף", "שירותי", "טכנית", "טכני", "תפעול", "גבייה", "בע״מ", "בעמ", "מכירות", "שימור", "הזמנות", "משלוחים", "חשבונות"]
)
_INTRO = re.compile(r"כאן\s+\S+(?:\s+\S+)?\s+מ(?P<company>[^,.!?\n]+)")


def _norm_word(word: str) -> str:
    """Strip punctuation and a leading ה (the), so 'המגן' and 'מגן' compare equal."""
    word = word.strip("'\"׳״-–()[]")
    return word[1:] if word.startswith("ה") and len(word) > 3 else word


def company_key(history: str) -> frozenset[str]:
    """The distinctive words of the company the agent names ('כאן דניאל מביטוח הבית המגן' ->
    {'בית', 'מגן'}). Empty if no company is found or it is only generic ('ממוקד התביעות')."""
    m = _INTRO.search(first_agent_line(history))
    if not m:
        return frozenset()
    words = (_norm_word(w) for w in m["company"].split()[:4])
    generic = {_norm_word(w) for w in _GENERIC_COMPANY_WORDS}
    return frozenset(w for w in words if len(w) > 1 and w not in generic)


def _all_strings(case: dict) -> Iterable[str]:
    """Every string in a case, including the strings inside its lists."""
    for value in case.values():
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            yield from (v for v in value if isinstance(v, str))


def _check_structure(case: dict, slot: CaseSlot, r: CheckResult) -> None:
    """Check the keys, ID, domain and value types of one case."""
    missing = [k for k in KEY_ORDER if k not in case]
    extra = [k for k in case if k not in KEY_ORDER]
    if missing or extra:
        r.errors.append(f"wrong keys (missing {missing}, extra {extra})")
        return
    if case["id"] != slot.id:
        r.errors.append(f"id is {case['id']!r}, expected {slot.id!r}")
    if case["domain"] != slot.domain:
        r.errors.append(f"domain is {case['domain']!r}, expected {slot.domain!r}")
    for key in ("history", "doc"):
        if not isinstance(case[key], str) or not case[key].strip():
            r.errors.append(f"{key} must be a non-empty string")
    for key in ("questions", "correct_answers", "critical_facts"):
        items = case[key]
        if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
            r.errors.append(f"{key} must be a list of non-empty strings")


def _check_history(history: str, r: CheckResult) -> None:
    """Check turn count, the speaker prefix on every line, and that the customer starts."""
    lines = history.split("\n")
    if not in_range(len(lines), HISTORY_TURNS):
        r.errors.append(f"history has {len(lines)} turns, needs {HISTORY_TURNS[0]}-{HISTORY_TURNS[1]}")
    bad = [i + 1 for i, line in enumerate(lines) if not line.startswith((CUSTOMER, AGENT))]
    if bad:
        r.errors.append(f"history lines {bad} do not start with '{CUSTOMER}' or '{AGENT}'")
    if not lines[0].startswith(CUSTOMER):
        r.errors.append("first history line must be the customer's")


def _check_lengths(case: dict, slot: CaseSlot, strict: bool, tolerance: float, r: CheckResult) -> None:
    """Check the doc's hard word limit and the position's target lengths (warnings unless strict)."""
    hist_words, doc_words = word_count(case["history"]), word_count(case["doc"])
    total = hist_words + doc_words

    if not in_range(doc_words, DOC_WORDS):
        r.errors.append(f"doc has {doc_words} words, needs {DOC_WORDS[0]}-{DOC_WORDS[1]}")

    # The pattern table uses "~" ranges, so these are warnings unless --strict-lengths.
    target = LENGTH_PATTERN[slot.position]
    sink = r.errors if strict else r.warnings
    for name, value, bounds in (
        ("total", total, target.total),
        ("history", hist_words, target.history),
        ("doc", doc_words, target.doc),
    ):
        if not in_range(value, bounds, tolerance):
            sink.append(f"{name} has {value} words, position {slot.position} targets ~{bounds[0]}-{bounds[1]}")


def _check_answers_and_facts(case: dict, r: CheckResult) -> None:
    """Check the 3 questions and answers, Q3 only in the history, and that facts cover the answers."""
    history, doc = case["history"], case["doc"]
    context = f"{history}\n{doc}"
    questions, answers, facts = case["questions"], case["correct_answers"], case["critical_facts"]

    if len(questions) != N_QUESTIONS:
        r.errors.append(f"needs exactly {N_QUESTIONS} questions, got {len(questions)}")
    if len(answers) != N_QUESTIONS:
        r.errors.append(f"needs exactly {N_QUESTIONS} correct_answers, got {len(answers)}")
        return

    for i, answer in enumerate(answers, start=1):
        if not in_range(word_count(answer), ANSWER_WORDS):
            r.errors.append(f"answer {i} has {word_count(answer)} words, needs {ANSWER_WORDS[0]}-{ANSWER_WORDS[1]}")
        if answer not in context:
            r.errors.append(f"answer {i} {answer!r} is not an exact substring of history or doc")

    q3_answer = answers[2]
    if q3_answer not in history or q3_answer in doc:
        r.errors.append(f"answer 3 {q3_answer!r} must appear in the history and not in the doc")

    if not in_range(len(facts), FACTS_COUNT):
        r.errors.append(f"has {len(facts)} critical_facts, needs {FACTS_COUNT[0]}-{FACTS_COUNT[1]}")
    for fact in facts:
        if fact not in context:
            r.errors.append(f"critical_fact {fact!r} is not an exact substring of history or doc")
    for i, answer in enumerate(answers, start=1):
        if not any(answer == f or f in answer or answer in f for f in facts):
            r.errors.append(f"answer {i} {answer!r} is not covered by any critical_fact")


def check_case(case: dict, slot: CaseSlot, *, strict_lengths: bool = False, tolerance: float = 0.10) -> CheckResult:
    """Run self-check items 1-7 on one case. Item 8 (uniqueness) is check_uniqueness."""
    r = CheckResult()
    if not isinstance(case, dict):
        r.errors.append("case is not a JSON object")
        return r

    _check_structure(case, slot, r)
    if r.errors:  # later checks assume the structure is right
        return r

    for text in _all_strings(case):
        if any(q in text for q in FORBIDDEN_QUOTES):
            r.errors.append(f"ASCII or curly double quote inside {text[:40]!r}...; use gershayim ״")
            break

    _check_history(case["history"], r)
    _check_lengths(case, slot, strict_lengths, tolerance, r)
    _check_answers_and_facts(case, r)
    return r


def check_uniqueness(case: dict, accepted: dict[str, dict], existing: Sequence[dict] = ()) -> list[str]:
    """Self-check item 8, approximated: doc titles (company/plan) must not repeat,
    neither within this run nor against the existing cases (--existing)."""
    title = doc_title(case["doc"])
    errors = [
        f"doc title {title!r} repeats {other_id}"
        for other_id, other in accepted.items()
        if doc_title(other["doc"]) == title
    ]
    errors += [
        f"doc title {title!r} repeats existing case {other.get('id', '?')}"
        for other in existing
        if doc_title(other["doc"]) == title
    ]

    # Company named by the agent: reject if its distinctive words equal or contain another's.
    key = company_key(case["history"])
    if key:
        others = [(i, c) for i, c in accepted.items()] + [(f"existing {c.get('id', '?')}", c) for c in existing]
        for other_id, other in others:
            other_key = company_key(other["history"])
            if other_key and (key <= other_key or other_key <= key):
                errors.append(
                    f"the company in the agent's introduction ({' '.join(sorted(key))}) repeats {other_id}; "
                    "use a new company name"
                )
                break
    return errors


def ordered_case(case: dict) -> dict:
    """Return the case with its keys in the required order."""
    return {key: case[key] for key in KEY_ORDER}


# ---------------------------------------------------------------------------
# Prompt building and reply parsing
# ---------------------------------------------------------------------------


def load_system_prompt(prompt_file: Path) -> str:
    """Read the prompt file and append the harness note."""
    return prompt_file.read_text(encoding="utf-8").strip() + "\n" + HARNESS_NOTE


def load_existing(paths: Sequence[Path]) -> list[dict]:
    """Cases from earlier datasets (e.g. the 48 test cases). Used only to avoid reuse."""
    cases: list[dict] = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise TypeError(f"{path} must contain a JSON array of cases")
        cases += [c for c in data if isinstance(c, dict) and "doc" in c and "history" in c]
    return cases


def summarize_case(case: dict) -> str:
    """One line per earlier case: ID, doc title, and the agent's self-introduction."""
    intro = " ".join(first_agent_line(case["history"]).split()[:12])
    return f"- {case['id']}: {doc_title(case['doc'])} | {intro}"


DOC_TARGET_CAP = (230, 245)  # boosted doc targets stay below the hard maximum (250)


def doc_request_target(position: int, boost: float) -> tuple[int, int]:
    """The doc length to ask for: the table's target times `boost`, capped below 250 words.

    Models tend to write shorter than asked, so asking for more lands inside the real rule
    (120-250 words), which the code still checks. boost=1.0 asks for the table's numbers.
    """
    low, high = LENGTH_PATTERN[position].doc
    return min(round(low * boost), DOC_TARGET_CAP[0]), min(round(high * boost), DOC_TARGET_CAP[1])


def build_request(
    slots: Sequence[CaseSlot],
    earlier: Sequence[dict],
    feedback: Sequence[str],
    existing: Sequence[dict] = (),
    doc_boost: float = 1.0,
) -> str:
    """Build the user message: IDs to write, existing and earlier case summaries, retry feedback."""
    lines = ["Write these cases now, in this order, with these word counts:"]
    for s in slots:
        t = LENGTH_PATTERN[s.position]
        d_low, d_high = doc_request_target(s.position, doc_boost)
        lines.append(
            f"- {s.id} (domain {s.domain}, pattern position {s.position}): "
            f"history ~{t.history[0]}-{t.history[1]} words, doc {d_low}-{d_high} words"
        )
    lines.append("Write each doc to its full length: count its words before you reply.")

    if existing:
        lines += ["", "Existing cases from the earlier dataset (never reuse their people, companies, plans or plots):"]
        lines += [summarize_case(c) for c in existing]

    if earlier:
        lines += ["", "Earlier cases already in this dataset (never reuse their people, companies, plans or plots):"]
        lines += [summarize_case(c) for c in earlier]

    if feedback:
        lines += ["", "Your previous reply for these IDs failed the self-check. Fix every problem:"]
        lines += [f"- {msg}" for msg in feedback]

    lines += ["", 'Reply with {"cases": [...]} only.']
    return "\n".join(lines)


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_cases(reply: str) -> list[dict]:
    """Extract the list of cases from a model reply.

    Accepts {"cases": [...]}, a bare [...] array, or the prompt's fallback format
    (objects separated by commas, with no brackets around them).
    """
    text = _CODE_FENCE.sub("", _THINK_BLOCK.sub("", reply).strip()).strip()

    candidates = [text]
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if starts:
        start = min(starts)
        end = max(text.rfind("}"), text.rfind("]"))
        candidates.append(text[start : end + 1])
        candidates.append("[" + text[start : end + 1] + "]")

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("cases"), list):
            return data["cases"]
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "id" in data:  # a single case
            return [data]
    raise ValueError("no JSON list of cases found (reply may be cut off: lower --chunk-size)")


# ---------------------------------------------------------------------------
# Context budget: request + answer must fit the server's max-model-len
# ---------------------------------------------------------------------------

Message = dict[str, str]  # {"role": "system" | "user", "content": "..."}
TokenCounter = Callable[[Sequence[Message]], int]


def make_messages(system_prompt: str, request: str) -> list[Message]:
    """The two chat messages for one call: the system prompt and the request."""
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": request}]


class ContextBudgetError(RuntimeError):
    """The request leaves too little room for the answer. Raised before calling the model."""


@dataclass
class Budget:
    """Token limits used to size each answer so request + answer fit the server."""
    max_model_len: int = 12288  # must match the server's --max-model-len
    max_tokens: int = 8000  # upper limit for one answer
    min_tokens_per_case: int = 1000  # stop if the answer room is below this x cases
    safety: int = 64

    def answer_tokens(self, prompt_tokens: int, n_cases: int) -> int:
        """Max tokens for the answer; raises ContextBudgetError if too little room is left."""
        room = self.max_model_len - prompt_tokens - self.safety
        need = self.min_tokens_per_case * n_cases
        if room < need:
            raise ContextBudgetError(
                f"the request is {prompt_tokens} tokens, leaving {room} for the answer, "
                f"but {n_cases} cases need about {need}. The earlier-cases list has grown too long "
                f"for max-model-len {self.max_model_len}: lower --chunk-size, shorten the list, "
                "or raise the server's --max-model-len. Nothing was sent; the run can resume."
            )
        return min(self.max_tokens, room)


def vllm_token_counter(base_url: str, model: str) -> tuple[TokenCounter, int | None]:
    """Count tokens with vLLM's /tokenize endpoint (chat template included).

    Returns the counter and the server's max_model_len if the server reports it.
    Raises urllib.error.HTTPError 404 on servers without /tokenize (hosted APIs).
    """
    server = base_url.removesuffix("/").removesuffix("/v1")

    def post(messages: Sequence[Message]) -> dict:
        """Send messages to /tokenize and return the server's JSON reply."""
        body = json.dumps(
            {"model": model, "messages": list(messages), "add_generation_prompt": True}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{server}/tokenize", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    probe = post([{"role": "user", "content": "שלום"}])
    server_max = probe.get("max_model_len")

    def count(messages: Sequence[Message]) -> int:
        """Number of tokens the messages take, chat template included."""
        return int(post(messages)["count"])

    return count, int(server_max) if server_max else None


# ---------------------------------------------------------------------------
# Chat client: any OpenAI-compatible API (vLLM, DeepSeek, OpenRouter, Ollama /v1)
# ---------------------------------------------------------------------------


@dataclass
class Reply:
    """The model's answer text, its reasoning (thinking mode only) and why it stopped."""
    text: str
    finish_reason: str | None = None  # "length" means the answer was cut off
    reasoning: str = ""  # Gemma's thinking, when --thinking is on and the server separates it


class ChatClient(Protocol):
    """Anything that can send chat messages and return a Reply (real server or test fake)."""
    def complete(self, messages: Sequence[Message], max_tokens: int | None) -> Reply:
        """Send the messages and return the model's reply."""
        ...


class OpenAIChat:
    """Calls an OpenAI-compatible chat endpoint with the `openai` library."""

    def __init__(self, *, base_url: str, api_key: str, model: str, temperature: float,
                 seed: int | None, timeout: float, json_mode: bool, thinking: bool = False) -> None:
        """Create the client for one server and model."""
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self.model, self.temperature, self.seed, self.json_mode = model, temperature, seed, json_mode
        self.thinking = thinking

    def complete(self, messages: Sequence[Message], max_tokens: int | None) -> Reply:
        """Call the chat endpoint once and return the reply text and finish reason."""
        extra: dict = {}
        if self.json_mode:
            extra["response_format"] = {"type": "json_object"}
        if self.seed is not None:
            extra["seed"] = self.seed
        if max_tokens is not None:
            extra["max_tokens"] = max_tokens
        if self.thinking:
            # Gemma 4 thinks only when asked; the server needs --reasoning-parser gemma4
            # to return the thinking separately from the answer.
            extra["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
        resp = self.client.chat.completions.create(
            model=self.model, messages=list(messages), temperature=self.temperature, **extra
        )
        choice = resp.choices[0]
        msg = choice.message
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
        return Reply(text=msg.content or "", finish_reason=choice.finish_reason, reasoning=reasoning)


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def write_json_atomic(path: Path, data: object) -> None:
    """Write to a temp file, then rename, so batch.json is never half-written."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default: object) -> object:
    """Load JSON from path, or return `default` if the file does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


@dataclass
class RunConfig:
    """Settings for one generation run."""
    run: int
    chunk_size: int = 5
    max_attempts: int = 3
    strict_lengths: bool = False
    length_tolerance: float = 0.10
    limit: int | None = None  # generate only the first N cases (pilot)
    ids: Sequence[str] = ()  # generate only these prompt IDs, e.g. ("travel_01", "it_06")
    doc_boost: float = 1.3  # ask for this many times the table's doc length (see doc_request_target)
    budget: Budget = field(default_factory=Budget)
    meta: dict = field(default_factory=dict)  # written to report.json


@dataclass
class RunSummary:
    """Result of a run: how many cases were accepted, which failed, and why it stopped early."""
    accepted: int
    total: int
    failed_ids: list[str]
    stopped: str | None = None  # reason, if the run stopped early


# ---------------------------------------------------------------------------
# Progress: a tqdm bar in a terminal, a progress line in log files
# ---------------------------------------------------------------------------


class Progress:
    """Shows how many cases are done and an ETA. Uses a tqdm bar when the output is a
    terminal (and tqdm is installed); otherwise writes one log line per chunk."""

    def __init__(self, total: int, done: int) -> None:
        """Start counting from `done` cases already in batch.json."""
        self.total, self.done, self.failed = total, done, 0
        self.start, self.start_done = time.monotonic(), done
        self.bar = None
        if sys.stderr.isatty():
            try:
                from tqdm import tqdm

                self.bar = tqdm(total=total, initial=done, unit="case", desc="cases")
            except ImportError:
                pass

    def update(self, accepted: int, failed: int) -> None:
        """Record a finished chunk and show the new state."""
        self.done += accepted
        self.failed += failed
        if self.bar is not None:
            self.bar.update(accepted)
            self.bar.set_postfix(failed=self.failed)
            return
        elapsed = time.monotonic() - self.start
        made = self.done - self.start_done
        left = self.total - self.done - self.failed
        eta = f"~{elapsed / made * left / 60:.0f} min" if made else "unknown"
        pct = 100 * self.done / self.total if self.total else 100
        log.info("progress %d/%d (%.0f%%) | failed %d | ETA %s", self.done, self.total, pct, self.failed, eta)

    def close(self) -> None:
        """Close the bar, if any."""
        if self.bar is not None:
            self.bar.close()


# ---------------------------------------------------------------------------
# Generation loop (works with any ChatClient)
# ---------------------------------------------------------------------------


def generate_dataset(
    llm: ChatClient,
    system_prompt: str,
    out_dir: Path,
    cfg: RunConfig,
    *,
    existing: Sequence[dict] = (),
    count_tokens: TokenCounter | None = None,
) -> RunSummary:
    """Generate all cases of one run, chunk by chunk, checking, retrying and saving as it goes."""
    full_schedule = build_schedule()
    schedule = full_schedule
    if cfg.ids:
        wanted = set(cfg.ids)
        unknown = wanted - {s.id for s in full_schedule}
        if unknown:
            raise ValueError(f"unknown case IDs: {sorted(unknown)}")
        schedule = [s for s in full_schedule if s.id in wanted]
    if cfg.limit is not None:
        schedule = schedule[: cfg.limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    batch_path, report_path = out_dir / "batch.json", out_dir / "report.json"

    # Resume: keep cases from an earlier run. Saved IDs carry the run number; map them back.
    accepted: dict[str, dict] = {}
    for saved in read_json(batch_path, []):
        case = dict(saved)
        case["id"] = from_run_id(case["id"])
        accepted[case["id"]] = case
    old_report = read_json(report_path, {})
    warnings: dict[str, list[str]] = {from_run_id(k): v for k, v in old_report.get("warnings", {}).items()}
    failed_ids: list[str] = []
    stopped: str | None = None

    def save() -> None:
        """Write batch.json and report.json for the current state (IDs with the run number)."""
        # Keep every accepted case (also ones outside this --ids/--limit selection), in dataset order.
        in_order = [accepted[s.id] for s in full_schedule if s.id in accepted]
        write_json_atomic(batch_path, [{**c, "id": to_run_id(c["id"], cfg.run)} for c in in_order])
        write_json_atomic(
            report_path,
            {
                "meta": cfg.meta,
                "complete": len(in_order) == len(full_schedule),
                "cases": len(in_order),
                "planned": len(full_schedule),
                "failed_ids": [to_run_id(i, cfg.run) for i in failed_ids],
                "stopped": stopped,
                "warnings": {to_run_id(k, cfg.run): v for k, v in warnings.items() if v},
            },
        )

    pending = [s for s in schedule if s.id not in accepted]
    if len(pending) < len(schedule):
        log.info("Resuming: %d of the selected cases already in %s", len(schedule) - len(pending), batch_path)
    progress = Progress(total=len(schedule), done=len(schedule) - len(pending))

    for chunk in chunked(pending, cfg.chunk_size):
        todo, feedback = chunk, []
        for attempt in range(1, cfg.max_attempts + 1):
            if not todo:
                break
            label = f"{todo[0].id}..{todo[-1].id} attempt {attempt}"

            earlier = [accepted[s.id] for s in full_schedule if s.id in accepted]
            request = build_request(todo, earlier, feedback, existing, cfg.doc_boost)
            messages = make_messages(system_prompt, request)

            max_tokens: int | None = cfg.budget.max_tokens
            if count_tokens is not None:
                prompt_tokens = count_tokens(messages)
                try:
                    max_tokens = cfg.budget.answer_tokens(prompt_tokens, len(todo))
                except ContextBudgetError as err:
                    stopped = str(err)
                    log.error("Stopping before %s: %s", label, err)
                    save()
                    progress.close()
                    return RunSummary(len(accepted), len(schedule), failed_ids, stopped)
                log.info("Requesting %d cases: %s (prompt %d tokens, answer up to %d)",
                         len(todo), label, prompt_tokens, max_tokens)
            else:
                log.info("Requesting %d cases: %s", len(todo), label)

            reply = llm.complete(messages, max_tokens)
            reply_text = reply.text
            (raw_dir / f"{todo[0].id}_attempt{attempt}.txt").write_text(reply_text, encoding="utf-8")
            if reply.reasoning:
                (raw_dir / f"{todo[0].id}_attempt{attempt}_thinking.txt").write_text(reply.reasoning, encoding="utf-8")
                log.info("  thinking: %d words", word_count(reply.reasoning))
            if reply.finish_reason == "length":
                log.warning("  %s: the answer hit the token limit and was cut off", label)

            try:
                cases = parse_cases(reply_text)
            except ValueError as err:
                log.warning("  %s: %s", label, err)
                feedback = [f"your reply was not valid JSON ({err})"]
                log.info("    rejected the whole reply: not valid JSON")
                continue

            by_id = {c.get("id"): c for c in cases if isinstance(c, dict)}
            feedback, still_todo = [], []
            for slot in todo:
                case = by_id.get(slot.id)
                if case is None:
                    feedback.append(f"{slot.id}: missing from your reply")
                    still_todo.append(slot)
                    continue
                result = check_case(case, slot, strict_lengths=cfg.strict_lengths, tolerance=cfg.length_tolerance)
                if not result.errors:
                    result.errors += check_uniqueness(case, accepted, existing)
                if result.errors:
                    feedback += [f"{slot.id}: {e}" for e in result.errors]
                    still_todo.append(slot)
                else:
                    accepted[slot.id] = ordered_case(case)
                    warnings[slot.id] = result.warnings

            log.info("  accepted %d/%d", len(todo) - len(still_todo), len(todo))
            for msg in feedback:
                log.info("    rejected %s", msg)
            todo = still_todo
            save()

        if todo:
            ids = [s.id for s in todo]
            log.error("  gave up after %d attempts on %s", cfg.max_attempts, ids)
            failed_ids += ids
            save()
        progress.update(accepted=len(chunk) - len(todo), failed=len(todo))

    save()
    progress.close()
    return RunSummary(accepted=len(accepted), total=len(schedule), failed_ids=failed_ids)


# ---------------------------------------------------------------------------
# Model factory and CLI
# ---------------------------------------------------------------------------


def build_llm(args: argparse.Namespace) -> ChatClient:
    """Any OpenAI-compatible server. For the local vLLM server no key is needed.
    For a hosted API, put the key in an environment variable (e.g. in .env, never
    in git) and pass its NAME with --api-key-env; the key is never printed."""
    api_key = "EMPTY"  # vLLM does not check it
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            raise SystemExit(f"environment variable {args.api_key_env} is not set")
    return OpenAIChat(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        temperature=args.temperature,
        seed=args.seed,
        timeout=args.timeout,
        json_mode=args.json_mode,
        thinking=args.thinking,
    )


def slugify(name: str) -> str:
    """Make a string safe for a folder name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=int, required=True, help="run number, saved in the IDs: --run 1 -> ins_1_01")
    p.add_argument("--model", default="google/gemma-4-31B-it", help="model name as served by vLLM")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible endpoint (default: local vLLM)")
    p.add_argument("--api-key-env", default=None,
                   help="NAME of the environment variable holding the API key (hosted APIs only; local vLLM needs none)")
    p.add_argument("--prompt-file", type=Path, default=Path("batches/prompts/batch_prompt_v2.md"))
    p.add_argument("--existing", type=Path, nargs="*", default=[],
                   help="earlier datasets whose people/companies/plans must not be reused (e.g. the 48 test cases)")
    p.add_argument("--out-dir", type=Path, default=Path("batches/generated"))
    p.add_argument("--chunk-size", type=int, default=5, help="cases per call (5 fits max-model-len 12288)")
    p.add_argument("--doc-boost", type=float, default=1.3,
                   help="ask for this many times the length table's doc words (the model tends to write short)")
    p.add_argument("--limit", type=int, default=None, help="only the first N cases (pilot run)")
    p.add_argument("--ids", nargs="+", default=[], help="only these prompt IDs, e.g. --ids travel_01 it_06 shop_06")
    p.add_argument("--max-attempts", type=int, default=3, help="calls per chunk before giving up on its failed IDs")
    p.add_argument("--strict-lengths", action="store_true", help="treat the ~ length pattern as hard errors")
    p.add_argument("--length-tolerance", type=float, default=0.10, help="slack on the ~ length pattern (0.10 = 10%%)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=12288,
                   help="the server's --max-model-len (read from the server when it reports it)")
    p.add_argument("--max-tokens", type=int, default=8000, help="upper limit for one answer")
    p.add_argument("--min-tokens-per-case", type=int, default=1000,
                   help="stop before a call if the answer room is below this x cases")
    p.add_argument("--timeout", type=float, default=1800, help="seconds to wait for one answer")
    p.add_argument("--no-json-mode", dest="json_mode", action="store_false",
                   help="do not ask the server for JSON-only output")
    p.add_argument("--thinking", action="store_true",
                   help="let Gemma think before answering (slower; use --chunk-size 1 and a server "
                        "started with --reasoning-parser gemma4)")
    p.add_argument("--dry-run", action="store_true", help="print the first request and its token count, no generation")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: load inputs, check the server, then dry-run or generate."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Hebrew output on Windows consoles

    system_prompt = load_system_prompt(args.prompt_file)
    existing = load_existing(args.existing)
    budget = Budget(args.max_model_len, args.max_tokens, args.min_tokens_per_case)

    count_tokens: TokenCounter | None = None
    server_max: int | None = None
    try:
        count_tokens, server_max = vllm_token_counter(args.base_url, args.model)
    except urllib.error.HTTPError as err:
        if err.code != 404:
            log.error("The server at %s answered /tokenize with HTTP %d", args.base_url, err.code)
            return 2
        log.warning("No /tokenize on %s: the context-size check is off (fine for hosted APIs)", args.base_url)
    except (urllib.error.URLError, OSError, KeyError, ValueError) as err:
        log.error("Cannot reach the server at %s (%s). For local vLLM: `vllm-status`", args.base_url, err)
        return 2
    if server_max and server_max != budget.max_model_len:
        log.info("Server reports max_model_len %d; using it instead of %d", server_max, budget.max_model_len)
        budget.max_model_len = server_max

    run_name = f"{slugify(args.model)}_run{args.run}"
    cfg = RunConfig(
        run=args.run,
        chunk_size=args.chunk_size,
        max_attempts=args.max_attempts,
        strict_lengths=args.strict_lengths,
        length_tolerance=args.length_tolerance,
        limit=args.limit,
        ids=args.ids,
        doc_boost=args.doc_boost,
        budget=budget,
        meta={
            "model": args.model,
            "run": args.run,
            "prompt_file": str(args.prompt_file),
            "existing": [str(p) for p in args.existing],
            "chunk_size": args.chunk_size,
            "doc_boost": args.doc_boost,
            "thinking": args.thinking,
            "ids": args.ids,
            "limit": args.limit,
            "temperature": args.temperature,
            "seed": args.seed,
            "max_model_len": budget.max_model_len,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )

    if args.dry_run:
        selected = [s for s in build_schedule() if not args.ids or s.id in set(args.ids)]
        first_chunk = next(chunked(selected, cfg.chunk_size))
        request = build_request(first_chunk, earlier=[], feedback=[], existing=existing, doc_boost=args.doc_boost)
        print(f"System prompt: {word_count(system_prompt)} words from {args.prompt_file}")
        print(f"Existing cases: {len(existing)} from {[str(p) for p in args.existing]}")
        if count_tokens is not None:
            tokens = count_tokens(make_messages(system_prompt, request))
            print(f"First request: {tokens} tokens; answer room {budget.max_model_len - tokens} "
                  f"of max_model_len {budget.max_model_len}")
        print(f"Output folder: {args.out_dir / run_name}\n")
        print(request)
        return 0

    out_dir = args.out_dir / run_name
    log.info("=== %s -> %s", args.model, out_dir)
    summary = generate_dataset(build_llm(args), system_prompt, out_dir, cfg,
                               existing=existing, count_tokens=count_tokens)
    log.info("=== %d/%d cases, failed: %s", summary.accepted, summary.total, summary.failed_ids or "none")
    if summary.stopped:
        log.error("=== stopped early: %s", summary.stopped)
        return 3
    return 1 if summary.failed_ids else 0


if __name__ == "__main__":
    sys.exit(main())