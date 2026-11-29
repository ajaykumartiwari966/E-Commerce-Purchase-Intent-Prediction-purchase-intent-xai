import pandas as pd
import pytest

from src.config.settings import load_config
from src.data.ingestion import load_raw_data, split_data
from src.data.validation import validate_and_cast


def test_load_and_validate_dataset():
    cfg = load_config()
    raw = load_raw_data(cfg.data.raw_path)
    clean = validate_and_cast(raw, cfg, require_target=True)
    assert len(clean) > 0
    assert cfg.data.target_col in clean.columns
    for col in cfg.schema_cfg.categorical_cols:
        assert clean[col].dtype == object or str(clean[col].dtype) in ("string", "str")


def test_missing_column_raises():
    cfg = load_config()
    bad_df = pd.DataFrame({"Administrative": [1]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_and_cast(bad_df, cfg, require_target=False)


def test_stratified_split_preserves_ratio():
    cfg = load_config()
    clean = validate_and_cast(load_raw_data(cfg.data.raw_path), cfg, require_target=True)
    _, _, y_train, y_test = split_data(clean, cfg)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
