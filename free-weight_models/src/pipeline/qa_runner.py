"""Stage 2 (Chatbot) and Stage 3 (Blind Judge) runners with strict JSON validation and caching."""

import hashlib
import json
from typing import Any, TypeVar

from pydantic import BaseModel, Field, StrictBool, StrictStr
from tqdm import tqdm

from config import ModelConfig, QAPolicy
from evaluation.metrics import enrich_with_metrics
from llm.chain import build_chain, parse_json_response, timed_batch
from llm.prompts import (
    N_QUESTIONS,
    chatbot_prompt_sha,
    format_chatbot_text,
    format_judge_text,
    judge_prompt_sha,
)
from pipeline.cache import DiskCache
from pipeline.data import case_context

T = TypeVar("T", bound=BaseModel)


class Answers(BaseModel):
    """Strict Test 3 Chatbot contract: exactly 3 answer strings."""

    answers: list[StrictStr] = Field(min_length=N_QUESTIONS, max_length=N_QUESTIONS)


class Verdicts(BaseModel):
    """Strict Test 3 Blind Judge contract: exactly 3 boolean verdicts."""

    correct: list[StrictBool] = Field(min_length=N_QUESTIONS, max_length=N_QUESTIONS)


def _short_sha(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def make_original_records(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build uncompressed baseline records so accuracy_drop is measured against the same Chatbot/Judge."""
    records: list[dict[str, Any]] = []
    for case in cases:
        text = case_context(case)
        base = {
            "case_id": case["id"],
            "model_id": "original",
            "requested_keep": 1.0,
            "original_text": text,
            "compressed_text": text,
            "actual_keep": 1.0,
            "teacher_failed": False,
            "length_miss": False,
            "attempts": 0,
            "latency_ms": 0.0,
            "last_violation": None,
        }
        records.append(enrich_with_metrics(base, case))
    return records


def _run_json_stage(
    stage_name: str,
    model_cfg: ModelConfig,
    schema: type[T],
    jobs: list[dict[str, Any]],
    cache: DiskCache,
    policy: QAPolicy,
) -> list[dict[str, Any]]:
    """Shared cached JSON-validation + retry loop for both Chatbot and Judge stages."""
    prefix = f"{stage_name}_{model_cfg.id}"
    max_attempts = policy.max_json_retries + 1
    results: list[dict[str, Any]] = [
        {"parsed": None, "json_failed": True, "attempts": 0, "latency_ms": 0.0, "error": None}
        for _ in jobs
    ]
    chain = None

    for attempt in range(1, max_attempts + 1):
        pending_indices = [i for i, res in enumerate(results) if res["parsed"] is None]
        if not pending_indices:
            break

        to_invoke: list[tuple[int, str, dict[str, str]]] = []
        for idx in pending_indices:
            job = jobs[idx]
            cache_key = cache.make_key({**job["cache_payload"], "attempt": attempt})
            cached = cache.get(prefix, cache_key)
            if cached is not None:
                _record_attempt(results[idx], cached, schema, attempt)
            else:
                to_invoke.append((idx, cache_key, {"prompt_text": job["prompt_text"]}))

        if to_invoke:
            if chain is None:
                chain = build_chain(model_cfg)
            step = max(1, model_cfg.max_concurrency)
            desc = f"{stage_name}:{model_cfg.id} | attempt {attempt} ({len(to_invoke)} calls)"
            with tqdm(total=len(to_invoke), desc=desc) as bar:
                for start in range(0, len(to_invoke), step):
                    chunk = to_invoke[start : start + step]
                    outputs = timed_batch(chain, [x[2] for x in chunk], model_cfg.max_concurrency)
                    for (idx, cache_key, _), out in zip(chunk, outputs, strict=True):
                        cache.set(prefix, cache_key, out)
                        _record_attempt(results[idx], out, schema, attempt)
                    bar.update(len(chunk))

    failed = sum(r["json_failed"] for r in results)
    if results and (failed / len(results)) > policy.max_json_failure_rate:
        first_err = next((r["error"] for r in results if r["error"]), "unknown")
        print(
            f"\nWARNING [{stage_name}]: {failed}/{len(results)} JSON failures "
            f"(exceeds {policy.max_json_failure_rate:.0%} threshold). First error: {first_err}"
        )
    return results


def _record_attempt(
    slot: dict[str, Any],
    out: dict[str, Any],
    schema: type[T],
    attempt: int,
) -> None:
    """Validate one raw LLM output against `schema` and update the job's result slot."""
    parsed, err = parse_json_response(out["raw_text"], schema)
    slot["attempts"] = attempt
    slot["latency_ms"] = round(slot["latency_ms"] + float(out.get("latency_ms", 0.0)), 1)
    if parsed is not None:
        slot["parsed"] = parsed
        slot["json_failed"] = False
        slot["error"] = None
    else:
        slot["json_failed"] = True
        slot["error"] = err


def run_chatbot_stage(
    compression_records: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    prompts: dict[str, str],
    chatbot_cfg: ModelConfig,
    cache: DiskCache,
    policy: QAPolicy,
) -> list[dict[str, Any]]:
    """Stage 2: Answer each case's 3 questions using ONLY original or compressed text."""
    records = list(compression_records)
    if policy.include_original_baseline and not any(r["model_id"] == "original" for r in records):
        records = make_original_records(cases) + records

    case_by_id = {c["id"]: c for c in cases}
    p_sha = chatbot_prompt_sha(prompts)
    jobs = []
    for rec in records:
        case = case_by_id[rec["case_id"]]
        prompt_text = format_chatbot_text(
            prompts, rec["compressed_text"], case["questions"], policy.answer_language
        )
        jobs.append(
            {
                "prompt_text": prompt_text,
                "cache_payload": {
                    "stage": "chatbot",
                    "model_id": chatbot_cfg.id,
                    "provider": chatbot_cfg.provider,
                    "model": chatbot_cfg.model,
                    "temperature": chatbot_cfg.temperature,
                    "reasoning": chatbot_cfg.reasoning,
                    "prompt_sha": p_sha,
                    "answer_language": policy.answer_language,
                    "case_id": rec["case_id"],
                    "context_sha": _short_sha(rec["compressed_text"]),
                },
            }
        )

    stage_out = _run_json_stage("chatbot", chatbot_cfg, Answers, jobs, cache, policy)
    return [
        {
            **rec,
            "chatbot_model_id": chatbot_cfg.id,
            "chatbot_answers": out["parsed"].answers if out["parsed"] else None,
            "chatbot_json_failed": out["json_failed"],
            "chatbot_attempts": out["attempts"],
            "chatbot_latency_ms": out["latency_ms"],
            "chatbot_error": out["error"],
        }
        for rec, out in zip(records, stage_out, strict=True)
    ]


def run_judge_stage(
    answered_records: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    prompts: dict[str, str],
    judge_cfg: ModelConfig,
    cache: DiskCache,
    policy: QAPolicy,
) -> list[dict[str, Any]]:
    """Stage 3: Blindly grade Chatbot answers against ground truth (never sees model or keep rate)."""
    case_by_id = {c["id"]: c for c in cases}
    p_sha = judge_prompt_sha(prompts)

    valid_indices: list[int] = []
    jobs: list[dict[str, Any]] = []
    for idx, rec in enumerate(answered_records):
        if rec["chatbot_answers"] is None:
            continue  # Exact Test 3 rule: failed Chatbot JSON skips Judge call -> [False, False, False]
        case = case_by_id[rec["case_id"]]
        prompt_text = format_judge_text(
            prompts, case["questions"], case["correct_answers"], rec["chatbot_answers"]
        )
        valid_indices.append(idx)
        jobs.append(
            {
                "prompt_text": prompt_text,
                "cache_payload": {
                    "stage": "judge",
                    "model_id": judge_cfg.id,
                    "provider": judge_cfg.provider,
                    "model": judge_cfg.model,
                    "temperature": judge_cfg.temperature,
                    "reasoning": judge_cfg.reasoning,
                    "prompt_sha": p_sha,
                    "case_id": rec["case_id"],
                    "answers_sha": _short_sha(rec["chatbot_answers"]),
                },
            }
        )

    stage_out = _run_json_stage("judge", judge_cfg, Verdicts, jobs, cache, policy) if jobs else []
    out_by_idx = dict(zip(valid_indices, stage_out, strict=True))

    judged: list[dict[str, Any]] = []
    for idx, rec in enumerate(answered_records):
        if idx not in out_by_idx:
            judged.append(
                {
                    **rec,
                    "judge_model_id": judge_cfg.id,
                    "judge_correct": [False] * N_QUESTIONS,
                    "judge_json_failed": False,
                    "judge_attempts": 0,
                    "judge_latency_ms": 0.0,
                    "judge_error": None,
                }
            )
            continue
        out = out_by_idx[idx]
        verdicts = list(out["parsed"].correct) if out["parsed"] else [False] * N_QUESTIONS
        judged.append(
            {
                **rec,
                "judge_model_id": judge_cfg.id,
                "judge_correct": verdicts,
                "judge_json_failed": out["json_failed"],
                "judge_attempts": out["attempts"],
                "judge_latency_ms": out["latency_ms"],
                "judge_error": out["error"],
            }
        )
    return judged