"""Entry point for running open-weight Hebrew prompt compression experiments.

Usage (from repo root):
    python free-weight_models/run.py
    python free-weight_models/run.py --config free-weight_models/configs/experiment.json
"""

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv

# Make both `free-weight_models/src` and `feasibility_test/src` importable automatically
PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_ROOT.parent
for path in (PROJECT_ROOT / "src", REPO_ROOT / "feasibility_test" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config import load_config  # noqa: E402
from evaluation.metrics import enrich_with_metrics  # noqa: E402
from evaluation.reports import save_and_print_report  # noqa: E402
from llm.prompts import load_spec_prompts  # noqa: E402
from pipeline.cache import DiskCache  # noqa: E402
from pipeline.data import load_hebrew_cases  # noqa: E402
from pipeline.runner import run_model_compression  # noqa: E402


def resolve_repo_path(path: Path) -> Path:
    """Resolve relative config paths from the repository root."""
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(REPO_ROOT / ".env")

    parser = argparse.ArgumentParser(description="Run open-weight Hebrew prompt compression.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiment.json",
        help="Path to experiment JSON config.",
    )
    args = parser.parse_args()

    cfg = load_config(resolve_repo_path(args.config))
    cases = load_hebrew_cases(resolve_repo_path(cfg.data_path), limit=cfg.case_limit)
    case_by_id = {case["id"]: case for case in cases}
    prompts = load_spec_prompts(resolve_repo_path(cfg.spec_path))

    output_dir = resolve_repo_path(cfg.output_dir)
    cache = DiskCache(output_dir / "cache")

    print(
        f"Running '{cfg.experiment_name}': {len(cases)} Hebrew cases x "
        f"{len(cfg.keep_rates)} rates ({cfg.keep_rates}) x {len(cfg.models)} model(s)"
    )

    all_records = []
    for model_cfg in cfg.models:
        records = run_model_compression(
            model_cfg=model_cfg,
            cases=cases,
            keep_rates=cfg.keep_rates,
            prompts=prompts,
            retry_policy=cfg.retry_policy,
            cache=cache,
        )
        all_records.extend(enrich_with_metrics(rec, case_by_id[rec["case_id"]]) for rec in records)

    run_dir = output_dir / "runs" / cfg.experiment_name
    save_and_print_report(all_records, run_dir)


if __name__ == "__main__":
    main()