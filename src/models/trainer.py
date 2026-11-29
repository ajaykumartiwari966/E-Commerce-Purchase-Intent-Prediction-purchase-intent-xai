from typing import Any

import mlflow
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config.settings import AppConfig, env_settings
from src.models.evaluation import evaluate_cv
from src.preprocessing.pipeline import build_training_pipeline
from src.utils.logging import get_logger

logger = get_logger(__name__)


def get_candidate_models(random_state: int) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=random_state, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            random_seed=random_state,
            verbose=0, allow_writing_files=False,
        ),
    }


def train_and_evaluate_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: AppConfig,
) -> dict[str, dict[str, Any]]:
    mlflow.set_tracking_uri(env_settings.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)

    candidates = get_candidate_models(config.project.random_state)
    results: dict[str, dict[str, Any]] = {}

    for name, estimator in candidates.items():
        logger.info("Running %d-fold CV for model: %s", config.modeling.cv_folds, name)
        pipeline = build_training_pipeline(estimator, config)

        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "model_name": name,
                    "imbalance_strategy": config.modeling.imbalance_strategy,
                    "cv_folds": config.modeling.cv_folds,
                }
            )
            cv_metrics, best_threshold = evaluate_cv(pipeline, X_train, y_train, config)
            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items()})

            results[name] = {
                "pipeline": pipeline,
                "cv_metrics": cv_metrics,
                "threshold": best_threshold,
            }
            logger.info(
                "Model: %-20s | CV PR-AUC: %.4f | ROC-AUC: %.4f | F1: %.4f | Thr: %.2f",
                name,
                cv_metrics["pr_auc"],
                cv_metrics["roc_auc"],
                cv_metrics["f1"],
                best_threshold,
            )

    return results
