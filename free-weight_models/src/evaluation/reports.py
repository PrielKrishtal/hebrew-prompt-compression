"""Write detailed evaluation results, readable samples, and a summary leaderboard."""

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _write_readable_samples(records: list[dict[str, Any]], path: Path) -> None:
    """Write a Markdown preview of each compressed result.

    Args:
        records: Evaluation records to include in the preview.
        path: Destination path for the Markdown file.

    Returns:
        None.
    """
    sections = []
    for rec in records:
        status = f"FAILED (violation: `{rec['last_violation']}`)" if rec["teacher_failed"] else "VALID"
        header = (
            f"## {rec['case_id']} | {rec['model_id']} | target {rec['requested_keep']:.0%} — {status}\n"
            f"- **Savings:** {rec['savings_pct']}% ({rec['tokens_original']} -> {rec['tokens_compressed']} tokens) | "
            f"**Actual keep:** {rec['actual_keep']:.2f} | "
            f"**Facts kept:** {rec['facts_kept']}/{rec['facts_total']} ({rec['facts_kept_pct']}%) | "
            f"**Attempts:** {rec['attempts']}"
        )
        sections.append(f"{header}\n\n{rec['compressed_text']}\n\n---")
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def save_and_print_report(records: list[dict[str, Any]], run_dir: Path) -> pd.DataFrame:
    """Save detailed results and summary files, then print the leaderboard.

    Args:
        records: Per-case evaluation records to save and summarize.
        run_dir: Directory where the report files should be written.

    Returns:
        A DataFrame grouped by model and requested keep rate.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = run_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    samples_path = run_dir / "samples.md"
    _write_readable_samples(records, samples_path)

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["model_id", "requested_keep"], sort=False)
        .agg(
            cases=("case_id", "count"),
            savings_pct=("savings_pct", "mean"),
            tokens_saved=("tokens_saved", "mean"),
            actual_keep=("actual_keep", "mean"),
            facts_kept_pct=("facts_kept_pct", "mean"),
            failures=("teacher_failed", "sum"),
            length_misses=("length_miss", "sum"),
            avg_attempts=("attempts", "mean"),
            avg_latency_ms=("latency_ms", "mean"),
        )
        .reset_index()
        .round(2)
    )

    csv_path = run_dir / "summary.csv"
    summary.to_csv(csv_path, index=False)

    print("\n=== Experiment Summary ===")
    print(summary.to_string(index=False))
    print(f"\nSaved detailed records -> {jsonl_path}")
    print(f"Saved readable samples -> {samples_path}")
    print(f"Saved summary table    -> {csv_path}")
    return summary