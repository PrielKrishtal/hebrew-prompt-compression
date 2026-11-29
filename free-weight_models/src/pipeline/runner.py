"""Run model compression with Test 3 prompts, retries, validation, and caching."""

import math
from dataclasses import dataclass
from typing import Any
from llm.chain import build_compression_chain, clean_model_output, timed_batch

from tqdm.auto import tqdm

# Reused directly from feasibility_test/src/hebrew_token_tax/compressors.py
from hebrew_token_tax.compressors import first_violation, is_valid_deletion

from config import ModelConfig, RetryPolicy
from llm.prompts import format_teacher_text, teacher_prompt_sha
from pipeline.cache import DiskCache
from pipeline.data import case_context, word_count


@dataclass
class CompressionJob:
    """Tracks one (case, keep_rate) across up to `max_attempts` retries (mirrors TeacherJob)."""

    case: dict[str, Any]
    rate: float
    best_text: str | None = None
    best_keep: float = math.nan
    long_words: int | None = None  # Set when a valid reply is > tolerance above target
    attempts: int = 0
    done: bool = False
    was_cleaned: bool = False
    last_violation: str | None = None
    total_latency_ms: float = 0.0
    cache_hits: int = 0

    @property
    def original_text(self) -> str:
        """Return the case's combined history and document text."""
        return case_context(self.case)

    def offer_valid(self, text: str, tolerance: float) -> None:
        """Keep the closest valid result and mark the job complete when within tolerance.

        Args:
            text: Valid compressed text produced by the model.
            tolerance: Maximum permitted excess keep rate.

        Returns:
            None.
        """
        keep = word_count(text) / word_count(self.original_text)
        if self.best_text is None or abs(keep - self.rate) < abs(self.best_keep - self.rate):
            self.best_text, self.best_keep = text, keep
        if keep - self.rate > tolerance:
            self.long_words = word_count(text)
        else:
            self.done = True

    def to_record(self, model_cfg: ModelConfig, prompt_sha: str, tolerance: float) -> dict[str, Any]:
        """Create the final result record for this compression job.

        Args:
            model_cfg: Configuration of the model used for the job.
            prompt_sha: Hash identifying the teacher prompt templates.
            tolerance: Maximum permitted excess keep rate.

        Returns:
            A result record containing the compressed text and run metadata.
        """
        failed = self.best_text is None
        return {
            "case_id": self.case["id"],
            "domain": self.case["domain"],
            "model_id": model_cfg.id,
            "provider": model_cfg.provider,
            "model": model_cfg.model,
            "reasoning": model_cfg.reasoning,
            "prompt_sha": prompt_sha,
            "requested_keep": self.rate,
            "original_text": self.original_text,
            "compressed_text": self.original_text if failed else self.best_text,
            "actual_keep": 1.0 if failed else self.best_keep,
            "teacher_failed": failed,
            "length_miss": (not failed) and (self.best_keep - self.rate > tolerance),
            "attempts": self.attempts,
            "was_cleaned": self.was_cleaned,
            "last_violation": self.last_violation if failed else None,
            "latency_ms": round(self.total_latency_ms, 1),
            "cache_hits": self.cache_hits,
        }


def run_model_compression(
    model_cfg: ModelConfig,
    cases: list[dict[str, Any]],
    keep_rates: list[float],
    prompts: dict[str, str],
    retry_policy: RetryPolicy,
    cache: DiskCache,
) -> list[dict[str, Any]]:
    """Compress each case at each requested keep rate using one configured model.

    Args:
        model_cfg: Model and provider settings.
        cases: Evaluation cases to compress.
        keep_rates: Requested proportions of words to retain.
        prompts: Teacher prompt templates.
        retry_policy: Attempt limit and accepted length tolerance.
        cache: Disk cache for model responses.

    Returns:
        One finalized result record for every case and keep-rate pair.
    """
    chain = build_compression_chain(model_cfg)
    prompt_sha = teacher_prompt_sha(prompts)
    jobs = [CompressionJob(case=case, rate=rate) for rate in keep_rates for case in cases]

    for attempt in range(retry_policy.max_attempts):
        pending = [job for job in jobs if not job.done]
        if not pending:
            break

        cached_results: dict[int, dict[str, Any]] = {}
        to_call_indices: list[int] = []
        to_call_inputs: list[dict[str, str]] = []
        to_call_keys: list[str] = []

        for idx, job in enumerate(pending):
            prompt_text = format_teacher_text(
                prompts=prompts,
                original_text=job.original_text,
                n_words=word_count(job.original_text),
                rate=job.rate,
                previous_words=job.long_words,
            )
            cache_key = cache.make_key(
                {
                    "provider": model_cfg.provider,
                    "model": model_cfg.model,
                    "temperature": model_cfg.temperature,
                    "reasoning": model_cfg.reasoning,
                    "prompt_sha": prompt_sha,
                    "case_id": job.case["id"],
                    "rate": job.rate,
                    "attempt": attempt,
                    "previous_words": job.long_words,
                }
            )
            hit = cache.get(model_cfg.id, cache_key)
            if hit is not None:
                cleaned_text, was_cleaned = clean_model_output(hit["raw_text"])
                cached_results[idx] = {**hit, "cleaned_text": cleaned_text, "was_cleaned": was_cleaned}
                job.cache_hits += 1
            else:
                to_call_indices.append(idx)
                to_call_inputs.append({"prompt_text": prompt_text})
                to_call_keys.append(cache_key)

        if to_call_inputs:
            desc = f"{model_cfg.id} | attempt {attempt + 1} ({len(to_call_inputs)} calls)"
            if model_cfg.max_concurrency == 1:
                # Persist each local-GPU response immediately so interruptions do not lose completed calls.
                items = list(zip(to_call_indices, to_call_keys, to_call_inputs, strict=True))
                for idx, key, inp in tqdm(items, desc=desc):
                    out = timed_batch(chain, [inp], max_concurrency=1)[0]
                    cache.set(model_cfg.id, key, out)
                    cached_results[idx] = out
            else:
                print(desc)
                fresh_outputs = timed_batch(chain, to_call_inputs, model_cfg.max_concurrency)
                for idx, key, out in zip(to_call_indices, to_call_keys, fresh_outputs, strict=True):
                    cache.set(model_cfg.id, key, out)
                    cached_results[idx] = out
                    
        for idx, job in enumerate(pending):
            out = cached_results[idx]
            text = out["cleaned_text"]
            job.attempts = attempt + 1
            job.was_cleaned = job.was_cleaned or out.get("was_cleaned", False)
            job.total_latency_ms += out.get("latency_ms", 0.0)

            if is_valid_deletion(job.original_text, text, "he"):
                job.offer_valid(text, retry_policy.length_tolerance)
            else:
                job.last_violation = first_violation(job.original_text, text, "he") or "<empty>"

    return [job.to_record(model_cfg, prompt_sha, retry_policy.length_tolerance) for job in jobs]