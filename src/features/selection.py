
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif


def rank_features_mutual_info(
    X_transformed: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    random_state: int = 42,
) -> pd.DataFrame:
    scores = mutual_info_classif(X_transformed, y, random_state=random_state)
    return (
        pd.DataFrame({"feature": feature_names, "mi_score": scores})
        .sort_values("mi_score", ascending=False)
        .reset_index(drop=True)
    )


def select_top_k_features(
    ranking_df: pd.DataFrame,
    k: int = 25,
) -> tuple[list[str], pd.DataFrame]:
    top_df = ranking_df.head(k).copy()
    return top_df["feature"].tolist(), top_df
