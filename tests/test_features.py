from src.config.settings import load_config
from src.data.ingestion import load_raw_data
from src.data.validation import validate_and_cast
from src.features.engineering import BehavioralFeatureEngineer
from src.preprocessing.pipeline import ENGINEERED_BINARY_COLS, ENGINEERED_NUMERIC_COLS


def test_behavioral_feature_engineer_adds_expected_columns():
    cfg = load_config()
    df = validate_and_cast(load_raw_data(cfg.data.raw_path).head(20), cfg, require_target=False)
    transformed = BehavioralFeatureEngineer().fit_transform(df)
    for col in ENGINEERED_NUMERIC_COLS + ENGINEERED_BINARY_COLS:
        assert col in transformed.columns
        assert not transformed[col].isna().any()
