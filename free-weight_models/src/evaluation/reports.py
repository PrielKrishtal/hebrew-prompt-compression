"""Write JSONL records, readable Markdown previews/error logs, and summary CSV tables."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

STAGE1_AGG = {
    "cases": ("case_id", "count"),
    "savings_pct": ("savings_pct", "mean"),
    "tokens_saved": ("tokens_saved", "mean"),
    "actual_keep": ("actual_keep", "mean"),
    "facts_kept_pct": ("facts_kept_pct", "mean"),
    "failures": ("teacher_failed", "sum"),
    "length_misses": ("length_miss", "sum"),
    "avg_attempts": ("attempts", "mean"),
    "avg_latency_ms": ("latency_ms", "mean"),
}

QA_AGG = {
    "cases": ("case_id", "count"),
    "savings_pct": ("savings_pct", "mean"),
    "actual_keep": ("actual_keep", "mean"),
    "facts_kept_pct": ("facts_kept_pct", "mean"),
    "accuracy_pct": ("accuracy_pct", "mean"),
    "accuracy_drop": ("accuracy_drop", "mean"),
    "teacher_fails": ("teacher_failed", "sum"),
    "chatbot_json_fails": ("chatbot_json_failed", "sum"),
    "judge_json_fails": ("judge_json_failed", "sum"),
}


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    path.write_text(lines, encoding="utf-8")


def _save_summary_table(
    records: list[dict[str, Any]],
    agg_spec: dict[str, tuple[str, str]],
    csv_path: Path,
    title: str,
) -> pd.DataFrame:
    summary = (
        pd.DataFrame(records)
        .groupby(["model_id", "requested_keep"], sort=False)
        .agg(**agg_spec)
        .reset_index()
        .round(2)
    )
    summary.to_csv(csv_path, index=False)
    print(f"\n=== {title} ===")
    print(summary.to_string(index=False))
    return summary


def _write_readable_samples(records: list[dict[str, Any]], path: Path) -> None:
    sections = []
    for r in records:
        status = f"FAILED (`{r['last_violation']}`)" if r["teacher_failed"] else "VALID"
        sections.append(
            f"## {r['case_id']} | {r['model_id']} | target {r['requested_keep']:.0%} — {status}\n"
            f"- **Savings:** {r['savings_pct']}% ({r['tokens_original']} -> {r['tokens_compressed']}) | "
            f"**Keep:** {r['actual_keep']:.2f} | **Facts:** {r['facts_kept']}/{r['facts_total']} ({r['facts_kept_pct']}%) | "
            f"**Attempts:** {r['attempts']}\n\n{r['compressed_text']}\n\n---"
        )
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def _write_qa_errors(records: list[dict[str, Any]], cases: list[dict[str, Any]], path: Path) -> int:
    case_by_id = {c["id"]: c for c in cases}
    sections, missed = [], 0
    for r in records:
        if all(r["judge_correct"]):
            continue
        case = case_by_id[r["case_id"]]
        given = r["chatbot_answers"]
        lines = [f"## {r['case_id']} | {r['model_id']} | {r['requested_keep']:.0%} (acc {r['accuracy_pct']}%, drop {r['accuracy_drop']}%)"]
        for i, ok in enumerate(r["judge_correct"]):
            if not ok:
                missed += 1
                ans = given[i] if given is not None else "*(Chatbot JSON failed)*"
                lines.append(
                    f"- **Q{i + 1}:** {case['questions'][i]}\n"
                    f"  - **Correct:** {case['correct_answers'][i]}\n"
                    f"  - **Chatbot:** {ans}"
                )
        sections.append("\n".join(lines) + "\n\n---")
    body = "\n\n".join(sections) + "\n" if sections else "All questions answered correctly (0 errors).\n"
    path.write_text(body, encoding="utf-8")
    return missed


def save_and_print_report(records: list[dict[str, Any]], run_dir: Path) -> pd.DataFrame:
    """Save Stage 1 outputs (results.jsonl, samples.md, summary.csv) and print summary."""
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(records, run_dir / "results.jsonl")
    _write_readable_samples(records, run_dir / "samples.md")
    summary = _save_summary_table(records, STAGE1_AGG, run_dir / "summary.csv", "Stage 1: Compression Summary")
    print(f"\nSaved Stage 1 files -> {run_dir}")
    return summary


def save_and_print_qa_report(records: list[dict[str, Any]], cases: list[dict[str, Any]], run_dir: Path) -> pd.DataFrame:
    """Save QA outputs (qa_results.jsonl, qa_errors.md, qa_leaderboard.csv) and print leaderboard."""
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(records, run_dir / "qa_results.jsonl")
    missed = _write_qa_errors(records, cases, run_dir / "qa_errors.md")
    leaderboard = _save_summary_table(records, QA_AGG, run_dir / "qa_leaderboard.csv", "Unified QA Leaderboard")
    print(f"\nSaved QA files -> {run_dir} ({missed} missed question(s) logged in qa_errors.md)")
    return leaderboard