from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config.settings import AppConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_raw_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")
    df = pd.read_csv(path)
    logger.info("Loaded dataset from %s with shape %s", path, df.shape)
    return df


def split_data(
    df: pd.DataFrame,
    config: AppConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    target = config.data.target_col
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.data.test_size,
        random_state=config.project.random_state,
        stratify=y,
    )
    logger.info(
        "Stratified split complete | Train: %s (pos=%.3f) | Test: %s (pos=%.3f)",
        X_train.shape,
        y_train.mean(),
        X_test.shape,
        y_test.mean(),
    )
    return X_train, X_test, y_train, y_test