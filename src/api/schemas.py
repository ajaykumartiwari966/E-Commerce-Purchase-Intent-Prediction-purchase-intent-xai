
from pydantic import BaseModel, Field


class SessionInput(BaseModel):
    Administrative: int = Field(0, ge=0)
    Administrative_Duration: float = Field(0.0, ge=0.0)
    Informational: int = Field(0, ge=0)
    Informational_Duration: float = Field(0.0, ge=0.0)
    ProductRelated: int = Field(15, ge=0)
    ProductRelated_Duration: float = Field(450.0, ge=0.0)
    BounceRates: float = Field(0.01, ge=0.0, le=1.0)
    ExitRates: float = Field(0.02, ge=0.0, le=1.0)
    PageValues: float = Field(18.5, ge=0.0)
    SpecialDay: float = Field(0.0, ge=0.0, le=1.0)
    Month: str = Field("Nov")
    OperatingSystems: int = Field(2)
    Browser: int = Field(2)
    Region: int = Field(1)
    TrafficType: int = Field(2)
    VisitorType: str = Field("Returning_Visitor")
    Weekend: bool = Field(False)


class ShapFeatureImpact(BaseModel):
    feature: str
    shap_value: float
    feature_value: float


class LimeFeatureRule(BaseModel):
    feature_rule: str
    weight: float


class PredictionResponse(BaseModel):
    conversion_probability: float
    predicted_conversion: int
    threshold: float
    confidence: str
    top_shap_drivers: list[ShapFeatureImpact]


class LimeExplanationResponse(BaseModel):
    conversion_probability: float
    lime_rules: list[LimeFeatureRule]


class ModelInfoResponse(BaseModel):
    best_model: str
    threshold: float
    test_metrics: dict[str, float]
    leaderboard: dict[str, dict[str, float]]
