from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.config.settings import AppConfig, load_config
from src.data.ingestion import load_raw_data
from src.data.validation import validate_and_cast
from src.explain.lime_explainer import LimeExplainerWrapper
from src.explain.shap_explainer import ShapExplainer
from src.utils.io import load_joblib, load_json


@dataclass
class ModelBundle:
    config: AppConfig
    pipeline: Any
    metadata: dict[str, Any]
    shap_explainer: ShapExplainer
    lime_explainer: LimeExplainerWrapper


@lru_cache(maxsize=1)
def get_model_bundle() -> ModelBundle:
    config = load_config()
    models_dir = Path(config.modeling.models_dir)
    pipeline = load_joblib(models_dir / config.modeling.artifact_name)
    metadata = load_json(models_dir / config.modeling.metadata_name)
    shap_explainer = ShapExplainer(pipeline)

    bg_raw = load_raw_data(config.data.raw_path).sample(
        n=500, random_state=config.project.random_state
    )
    bg_clean = validate_and_cast(bg_raw, config, require_target=False)
    lime_explainer = LimeExplainerWrapper(
        pipeline, bg_clean, random_state=config.project.random_state
    )

    return ModelBundle(
        config=config,
        pipeline=pipeline,
        metadata=metadata,
        shap_explainer=shap_explainer,
        lime_explainer=lime_explainer,
    )
