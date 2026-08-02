"""
Typed configuration loading for the EIDP ML pipeline.

Design decision: config lives in YAML (human-editable, diffable in
git) and is loaded into typed, validated Pydantic models. This means
a malformed config fails fast at startup with a clear error, rather
than causing a confusing failure mid-pipeline.

Expanding the dataset later (Sprint 1 subset -> full RVL-CDIP) is a
one-line change to dataset.samples_per_class in base.yaml -- no code
in this module or any downstream module needs to change.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, field_validator


class ProjectConfig(BaseModel):
    name: str
    sprint: int


class DatasetSplitConfig(BaseModel):
    train: float
    val: float
    test: float

    @field_validator("test")
    @classmethod
    def splits_sum_to_one(cls, v: float, info) -> float:
        train = info.data.get("train", 0.0)
        val = info.data.get("val", 0.0)
        total = train + val + v
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Dataset split ratios must sum to 1.0, got {total}"
            )
        return v


class DatasetConfig(BaseModel):
    name: str
    samples_per_class: Optional[int] = Field(
        default=None,
        description="Images sampled per class. None means use all "
        "available images for that class (full dataset mode).",
    )
    classes: list[str]
    split: DatasetSplitConfig
    raw_dir: Path
    manifest_path: Path
    processed_dir: Path

    @field_validator("samples_per_class")
    @classmethod
    def positive_if_set(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v <= 0:
            raise ValueError("samples_per_class must be positive or null")
        return v


class PreprocessingConfig(BaseModel):
    target_max_dimension: int
    denoise_strength: int
    deskew_max_angle_correction: float


class BlurQualityConfig(BaseModel):
    laplacian_variance_min: float


class SkewQualityConfig(BaseModel):
    max_acceptable_degrees: float


class ResolutionQualityConfig(BaseModel):
    # Redesigned in Sprint 2 (was min_dpi_equivalent): a direct pixel-
    # dimension floor, since the DPI-proxy formula assumed real
    # physical page size, which RVL-CDIP's pre-resized images don't
    # preserve. See base.yaml quality.resolution comment for the full
    # rationale and 02_EXPERIMENTS.md Sprint 2 EDA Findings.
    min_pixel_dimension: int


class BrightnessQualityConfig(BaseModel):
    min_mean: float
    max_mean: float


class ContrastQualityConfig(BaseModel):
    min_std: float


class OcrReadinessConfig(BaseModel):
    minimum_pass_score: float


class QualityConfig(BaseModel):
    blur: BlurQualityConfig
    skew: SkewQualityConfig
    resolution: ResolutionQualityConfig
    brightness: BrightnessQualityConfig
    contrast: ContrastQualityConfig
    ocr_readiness: OcrReadinessConfig


class FeaturesConfig(BaseModel):
    output_path: Path


class ModelHyperparameters(BaseModel):
    n_estimators: int
    max_depth: int
    learning_rate: float
    objective: str
    eval_metric: str


class ModelConfig(BaseModel):
    algorithm: str
    hyperparameters: ModelHyperparameters
    artifact_dir: Path


class MlflowConfig(BaseModel):
    # tracking_uri is str, NOT Path -- a tracking URI can be a bare
    # filesystem path, but is more often a URI scheme (sqlite:///,
    # http://, databricks) that Path() would silently corrupt. Caught
    # during real-machine verification: Path("sqlite:///x.db") 
    # collapses the required triple slash to a single one, breaking
    # the SQLAlchemy URI. This reverses the Sprint 1 review's earlier
    # "fix" of this field to Path -- that fix was wrong for this
    # specific field, even though the underlying instinct (type
    # consistency) was reasonable. See conversation history for the
    # MLflow filesystem-backend-deprecation story that surfaced this.
    tracking_uri: str
    experiment_name: str


class LoggingConfig(BaseModel):
    level: str
    format: str


class Settings(BaseModel):
    """Root configuration object for the EIDP ML pipeline."""

    project: ProjectConfig
    random_seed: int
    dataset: DatasetConfig
    preprocessing: PreprocessingConfig
    quality: QualityConfig
    features: FeaturesConfig
    model: ModelConfig
    mlflow: MlflowConfig
    logging: LoggingConfig


def load_settings(config_path: str | Path = "ml/config/base.yaml") -> Settings:
    """
    Load and validate pipeline configuration from a YAML file.

    Raises:
        FileNotFoundError: if config_path does not exist.
        pydantic.ValidationError: if the config is malformed or
            fails a validation rule (e.g. split ratios don't sum to 1).
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return Settings.model_validate(raw)
