
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config.settings import AppConfig
from src.utils.metrics import compute_classification_metrics, find_optimal_threshold


def evaluate_cv(
    pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: AppConfig,
) -> tuple[dict[str, float], float]:
    cv = StratifiedKFold(
        n_splits=config.modeling.cv_folds,
        shuffle=True,
        random_state=config.project.random_state,
    )
    oof_probs = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    best_threshold = find_optimal_threshold(y_train.to_numpy(), oof_probs, metric="f1")
    cv_metrics = compute_classification_metrics(
        y_train.to_numpy(), oof_probs, threshold=best_threshold
    )
    return cv_metrics, best_threshold


def evaluate_holdout(
    fitted_pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict[str, float]:
    test_probs = fitted_pipeline.predict_proba(X_test)[:, 1]
    return compute_classification_metrics(
        y_test.to_numpy(), test_probs, threshold=threshold
    )
