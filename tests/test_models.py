from pathlib import Path

from src.config.settings import load_config
from src.utils.io import load_joblib, load_json


def test_saved_model_artifact_and_metadata_exist():
    cfg = load_config()
    models_dir = Path(cfg.modeling.models_dir)
    artifact = models_dir / cfg.modeling.artifact_name
    meta_file = models_dir / cfg.modeling.metadata_name

    assert artifact.exists(), "Run `python -m src.models.selection` first."
    assert meta_file.exists(), "Metadata JSON missing."

    pipeline = load_joblib(artifact)
    meta = load_json(meta_file)
    assert hasattr(pipeline, "predict_proba")
    assert 0.0 < meta["threshold"] < 1.0
    assert meta["test_metrics"]["pr_auc"] > 0.5
