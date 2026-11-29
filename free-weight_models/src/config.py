"""Define and load validated Pydantic schemas for experiment configuration."""

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

KeepRate = Annotated[float, Field(gt=0.0, lt=1.0)]  # Must be between 0 and 1 (e.g. 0.7, not 70)


class StrictModel(BaseModel):
    """Base class that rejects misspelled/unknown keys in JSON."""

    model_config = ConfigDict(extra="forbid")


class RetryPolicy(StrictModel):
    """Configure retry limits and acceptable output-length deviation."""

    max_attempts: int = Field(default=3, ge=1)
    length_tolerance: float = Field(default=0.10, ge=0.0)


class ModelConfig(StrictModel):
    """Configure a chat model, its provider, and its generation settings."""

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
    """Configure the experiment's data, models, targets, and output locations."""

    experiment_name: str
    keep_rates: list[KeepRate]
    models: list[ModelConfig]
    case_limit: int | None = None
    data_path: Path = Path("feasibility_test/data/03/cases_he.json")
    spec_path: Path = Path("feasibility_test/notebooks/03_spec.md")
    output_dir: Path = Path("free-weight_models/outputs")
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)


def load_config(path: Path) -> ExperimentConfig:
    """Read and validate an experiment configuration from JSON.

    Args:
        path: Path to the JSON configuration file.

    Returns:
        The validated experiment configuration.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(raw)