from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProjectConfig(BaseModel):
    name: str
    random_state: int


class DataConfig(BaseModel):
    raw_path: Path
    dictionary_path: Path
    target_col: str
    test_size: float
    val_size: float


class SchemaConfig(BaseModel):
    numeric_cols: list[str]
    categorical_cols: list[str]
    boolean_cols: list[str]


class ModelingConfig(BaseModel):
    cv_folds: int
    primary_metric: str
    imbalance_strategy: str
    models_dir: Path
    artifact_name: str
    metadata_name: str


class MLflowConfig(BaseModel):
    experiment_name: str


class AppConfig(BaseModel):
    project: ProjectConfig
    data: DataConfig
    schema_cfg: SchemaConfig
    modeling: ModelingConfig
    mlflow: MLflowConfig


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_url: str = "http://localhost:8000"


def load_config(config_path: str | Path = "src/config/config.yaml") -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["schema_cfg"] = raw.pop("schema")
    return AppConfig(**raw)


env_settings = EnvSettings()
