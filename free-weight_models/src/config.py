"""Load and validate experiment configs (Teacher, Chatbot, Judge) with Pydantic."""

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

KeepRate = Annotated[float, Field(gt=0.0, lt=1.0)]  # Must be between 0 and 1 (e.g. 0.7, not 70)


class StrictModel(BaseModel):
    """Base class that rejects misspelled/unknown keys in JSON or notebook configs."""

    model_config = ConfigDict(extra="forbid")


class RetryPolicy(StrictModel):
    """Stage 1 (Teacher) retry rules — matches feasibility Test 3 (03_spec.md)."""

    max_attempts: int = Field(default=3, ge=1)
    length_tolerance: float = Field(default=0.10, ge=0.0)


class QAPolicy(StrictModel):
    """Stages 2 & 3 (Chatbot + Judge) rules — matches feasibility Test 3."""

    max_json_retries: int = Field(default=1, ge=0)  # 1 initial call + 1 retry on bad JSON
    max_json_failure_rate: float = Field(default=0.20, gt=0.0, le=1.0)
    include_original_baseline: bool = True  # Run uncompressed Hebrew for accuracy_drop
    answer_language: str = "Hebrew"  # Fills {answer_language} in the Test 3 Chatbot prompt


class ModelConfig(StrictModel):
    """Reusable settings for any role: Teacher, Chatbot, or Judge."""

    id: str
    provider: Literal["ollama", "openai_compatible", "google"]
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.0
    reasoning: bool | None = None
    num_ctx: int = 8192
    max_output_tokens: int = 4096  # Caps runaway thinking loops (maps to Ollama `num_predict`)
    max_concurrency: int = Field(default=1, ge=1)


class ExperimentConfig(StrictModel):
    """Top-level control panel usable from both configs/*.json and the notebook."""

    experiment_name: str
    keep_rates: list[KeepRate]
    models: list[ModelConfig]  # Teacher compressor model(s)
    chatbot: ModelConfig | None = None  # Optional: Stage 2 exam-taker model
    judge: ModelConfig | None = None  # Optional: Stage 3 blind grader model
    case_limit: int | None = None
    data_path: Path = Path("feasibility_test/data/03/cases_he.json")
    spec_path: Path = Path("feasibility_test/notebooks/03_spec.md")
    output_dir: Path = Path("free-weight_models/outputs")
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    qa_policy: QAPolicy = Field(default_factory=QAPolicy)


def load_config(path: Path) -> ExperimentConfig:
    """Read a JSON config file and return a validated ExperimentConfig."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(raw)