import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class BehavioralFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates leakage-safe session-level behavioral engagement features."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        eps = 1e-5

        df["TotalPages"] = (
            df["Administrative"] + df["Informational"] + df["ProductRelated"]
        )
        df["TotalDuration"] = (
            df["Administrative_Duration"]
            + df["Informational_Duration"]
            + df["ProductRelated_Duration"]
        )
        df["AvgDurationPerPage"] = df["TotalDuration"] / (df["TotalPages"] + 1.0)
        df["ProductPageShare"] = df["ProductRelated"] / (df["TotalPages"] + 1.0)
        df["ProductDurationShare"] = df["ProductRelated_Duration"] / (
            df["TotalDuration"] + eps
        )
        df["BounceToExitRatio"] = df["BounceRates"] / (df["ExitRates"] + eps)
        df["EngagementFriction"] = df["BounceRates"] * df["ExitRates"]
        df["HasPageValue"] = (df["PageValues"] > 0).astype(int)
        df["LogPageValues"] = np.log1p(np.clip(df["PageValues"], a_min=0, a_max=None))
        df["PageValuePerProductPage"] = df["PageValues"] / (df["ProductRelated"] + 1.0)

        return df
