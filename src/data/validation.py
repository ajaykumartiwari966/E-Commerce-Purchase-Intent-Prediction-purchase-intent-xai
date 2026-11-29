
import pandas as pd

from src.config.settings import AppConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


def validate_and_cast(
    df: pd.DataFrame,
    config: AppConfig,
    require_target: bool = True,
) -> pd.DataFrame:
    df = df.copy()
    expected_features: list[str] = (
        config.schema_cfg.numeric_cols
        + config.schema_cfg.categorical_cols
        + config.schema_cfg.boolean_cols
    )
    required_cols = expected_features + ([config.data.target_col] if require_target else [])
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for col in config.schema_cfg.numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in config.schema_cfg.categorical_cols:
        df[col] = df[col].astype(str)

    for col in config.schema_cfg.boolean_cols:
        df[col] = df[col].astype(bool).astype(int)

    if require_target:
        df[config.data.target_col] = df[config.data.target_col].astype(int)
        invalid_targets = set(df[config.data.target_col].unique()) - {0, 1}
        if invalid_targets:
            raise ValueError(f"Target column contains non-binary values: {invalid_targets}")

    for rate_col in ("BounceRates", "ExitRates", "SpecialDay"):
        if (df[rate_col].dropna() < 0).any() or (df[rate_col].dropna() > 1).any():
            raise ValueError(f"Column '{rate_col}' has values outside [0, 1].")

    selected: pd.DataFrame = df[list(required_cols)]
    null_counts = selected.isna().sum()
    if bool(null_counts.any()):
        logger.warning("Null values detected:\n%s", null_counts[null_counts > 0])

    return selected

