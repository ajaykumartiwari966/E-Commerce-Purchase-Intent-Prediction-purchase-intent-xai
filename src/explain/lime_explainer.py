from typing import Any

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer


class LimeExplainerWrapper:
    """Computes local LIME explanations on preprocessed session features."""

    def __init__(self, fitted_pipeline, X_background: pd.DataFrame, random_state: int = 42):
        self.feature_engineer = fitted_pipeline.named_steps["features"]
        self.preprocessor = fitted_pipeline.named_steps["preprocessor"]
        self.model = fitted_pipeline.named_steps["model"]
        self.feature_names: list[str] = list(self.preprocessor.get_feature_names_out())

        X_bg_trans = self._transform(X_background)
        self.explainer = LimeTabularExplainer(
            training_data=X_bg_trans,
            feature_names=self.feature_names,
            class_names=["No_Purchase", "Purchase"],
            mode="classification",
            random_state=random_state,
        )

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.preprocessor.transform(self.feature_engineer.transform(df))

    def explain_instance(self, df_row: pd.DataFrame, num_features: int = 8) -> list[dict[str, Any]]:
        X_row = self._transform(df_row)[0]
        exp = self.explainer.explain_instance(
            data_row=X_row,
            predict_fn=self.model.predict_proba,
            num_features=num_features,
        )
        return [
            {"feature_rule": rule, "weight": round(float(weight), 5)}
            for rule, weight in exp.as_list()
        ]
