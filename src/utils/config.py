"""Typed application settings, loaded from environment variables and `.env`.

Every field can be set with an environment variable of the same name in
upper case, e.g. ``MODEL_VERSION=v2.1`` or ``CORS_ORIGINS=https://a.com,https://b.com``.
"""

from pathlib import Path
from typing import Annotated, List, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent

RAW_FEATURE_COLUMNS: List[str] = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]

CommaList = Annotated[List[str], NoDecode]


class Config(BaseSettings):
    """Configuration for the fraud detection system."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
        protected_namespaces=(),
    )

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    models_dir: Path = BASE_DIR / "models"
    logs_dir: Path = BASE_DIR / "logs"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = Field(default=1, ge=1)
    api_debug: bool = False
    cors_origins: CommaList = Field(
        default_factory=list,
        description="Allowed browser origins. Empty = no cross-origin access.",
    )
    allowed_hosts: CommaList = Field(
        default_factory=lambda: ["*"],
        description="Accepted Host headers. Restrict in production, e.g. api.example.com",
    )

    # Model
    model_name: str = "xgboost_fraud_detector"
    model_version: str = "v2.1"
    random_state: int = 42
    test_size: float = Field(default=0.2, gt=0, lt=1)
    val_size: float = Field(default=0.2, gt=0, lt=1, description="Early stopping + threshold choice")
    feature_columns: List[str] = Field(default_factory=lambda: list(RAW_FEATURE_COLUMNS))
    target_column: str = "Class"
    fraud_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Override for the threshold saved with the model. Leave unset normally.",
    )

    # Logging and monitoring
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"
    enable_metrics: bool = True
    audit_log_enabled: bool = True
    audit_log_path: Path | None = None  # default: <logs_dir>/audit.jsonl

    # Prediction store (SQLite): every scored transaction + analyst feedback
    prediction_store_enabled: bool = True
    prediction_store_path: Path | None = None  # default: <data_dir>/predictions.db

    # Drift monitoring: PSI of recent requests vs. the training data
    drift_window_size: int = Field(default=1000, ge=10, description="Recent requests kept per process")
    drift_min_samples: int = Field(default=200, ge=1, description="Minimum window before PSI is reported")

    # Security
    enable_auth: bool = False
    api_key: SecretStr = SecretStr("")
    # Separate key for /api/v1/admin/* (header X-Admin-Key). Empty = admin endpoints disabled.
    admin_api_key: SecretStr = SecretStr("")

    # Model registry: how often each API process re-reads models/registry.json (0 = never)
    model_reload_interval: int = Field(default=30, ge=0)

    # Rate limiting, per client per minute (0 disables). Limits are kept in
    # memory, so each API worker process counts separately.
    rate_limit_per_minute: int = Field(default=100, ge=0)
    rate_limit_batch_per_minute: int = Field(default=20, ge=0)

    @field_validator("cors_origins", "allowed_hosts", mode="before")
    @classmethod
    def _split_commas(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper(cls, value):
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_splits(self) -> "Config":
        if self.test_size + self.val_size >= 1:
            raise ValueError("TEST_SIZE + VAL_SIZE must be below 1")
        return self

    @property
    def resolved_audit_log_path(self) -> Path:
        return self.audit_log_path or self.logs_dir / "audit.jsonl"

    @property
    def resolved_prediction_store_path(self) -> Path:
        return self.prediction_store_path or self.data_dir / "predictions.db"

    def ensure_dirs(self) -> None:
        """Create the data, models and logs directories if missing."""
        for directory in (self.data_dir, self.models_dir, self.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)
