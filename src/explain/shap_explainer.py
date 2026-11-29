from typing import Any

import numpy as np
import pandas as pd
import shap


class ShapExplainer:
    """Computes global and per-session SHAP explanations for the fitted pipeline."""

    def __init__(self, fitted_pipeline):
        self.pipeline = fitted_pipeline
        self.feature_engineer = fitted_pipeline.named_steps["features"]
        self.preprocessor = fitted_pipeline.named_steps["preprocessor"]
        self.model = fitted_pipeline.named_steps["model"]
        self.feature_names: list[str] = list(self.preprocessor.get_feature_names_out())

        model_name = type(self.model).__name__.lower()
        if any(k in model_name for k in ("xgb", "lgbm", "catboost", "forest", "tree")):
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.Explainer(self.model)

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        engineered = self.feature_engineer.transform(df)
        return self.preprocessor.transform(engineered)

    def _extract_positive_shap(self, shap_vals: Any) -> np.ndarray:
        if isinstance(shap_vals, list):
            arr = np.asarray(shap_vals[1])
        else:
            arr = np.asarray(shap_vals)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
        return arr

    def explain_instance(self, df_row: pd.DataFrame, top_n: int = 8) -> list[dict[str, Any]]:
        X_trans = self._transform(df_row)
        raw_shap = self.explainer.shap_values(X_trans)
        values = self._extract_positive_shap(raw_shap)[0]

        contributions = [
            {
                "feature": name,
                "shap_value": round(float(val), 5),
                "feature_value": round(float(fval), 4),
            }
            for name, val, fval in zip(self.feature_names, values, X_trans[0])
        ]
        contributions.sort(key=lambda x: abs(float(str(x["shap_value"]))), reverse=True)
        return contributions[:top_n]

    def global_importance(self, df_sample: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
        X_trans = self._transform(df_sample)
        raw_shap = self.explainer.shap_values(X_trans)
        values = self._extract_positive_shap(raw_shap)
        mean_abs = np.abs(values).mean(axis=0)
        return (
            pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
