from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI

from src.api.dependencies import ModelBundle, get_model_bundle
from src.api.schemas import (
    LimeExplanationResponse,
    LimeFeatureRule,
    ModelInfoResponse,
    PredictionResponse,
    SessionInput,
    ShapFeatureImpact,
)
from src.data.validation import validate_and_cast

app = FastAPI(
    title="Purchase-Intent XAI API",
    version="0.1.0",
    description="Real-time e-commerce purchase-intent scoring with SHAP & LIME explanations.",
)

BundleDep = Annotated[ModelBundle, Depends(get_model_bundle)]


def _confidence_tier(prob: float, threshold: float) -> str:
    margin = abs(prob - threshold)
    if margin >= 0.25:
        return "High"
    if margin >= 0.10:
        return "Medium"
    return "Low"


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info(bundle: BundleDep):
    return ModelInfoResponse(
        best_model=bundle.metadata["best_model"],
        threshold=bundle.metadata["threshold"],
        test_metrics=bundle.metadata["test_metrics"],
        leaderboard=bundle.metadata["leaderboard"],
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_session(payload: SessionInput, bundle: BundleDep):
    raw_df = pd.DataFrame([payload.model_dump()])
    clean_df = validate_and_cast(raw_df, bundle.config, require_target=False)

    prob = float(bundle.pipeline.predict_proba(clean_df)[0, 1])
    threshold = float(bundle.metadata["threshold"])
    pred = int(prob >= threshold)
    shap_drivers = bundle.shap_explainer.explain_instance(clean_df, top_n=8)

    return PredictionResponse(
        conversion_probability=round(prob, 4),
        predicted_conversion=pred,
        threshold=threshold,
        confidence=_confidence_tier(prob, threshold),
        top_shap_drivers=[ShapFeatureImpact(**d) for d in shap_drivers],
    )


@app.post("/explain/lime", response_model=LimeExplanationResponse)
def explain_session_lime(payload: SessionInput, bundle: BundleDep):
    raw_df = pd.DataFrame([payload.model_dump()])
    clean_df = validate_and_cast(raw_df, bundle.config, require_target=False)

    prob = float(bundle.pipeline.predict_proba(clean_df)[0, 1])
    rules = bundle.lime_explainer.explain_instance(clean_df, num_features=8)

    return LimeExplanationResponse(
        conversion_probability=round(prob, 4),
        lime_rules=[LimeFeatureRule(**r) for r in rules],
    )
