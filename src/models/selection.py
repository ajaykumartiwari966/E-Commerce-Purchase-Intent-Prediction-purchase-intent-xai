from pathlib import Path
from typing import Any

import mlflow

from src.config.settings import AppConfig, load_config
from src.data.ingestion import load_raw_data, split_data
from src.data.validation import validate_and_cast
from src.models.evaluation import evaluate_holdout
from src.models.trainer import train_and_evaluate_candidates
from src.utils.io import save_joblib, save_json
from src.utils.logging import get_logger

logger = get_logger(__name__)


def run_training_pipeline(config: AppConfig | None = None) -> dict[str, Any]:
    config = config or load_config()
    raw_df = load_raw_data(config.data.raw_path)
    clean_df = validate_and_cast(raw_df, config, require_target=True)
    X_train, X_test, y_train, y_test = split_data(clean_df, config)

    results = train_and_evaluate_candidates(X_train, y_train, config)

    metric = config.modeling.primary_metric
    best_name = max(results, key=lambda m: results[m]["cv_metrics"][metric])
    best_entry = results[best_name]
    best_pipeline = best_entry["pipeline"]
    best_threshold = best_entry["threshold"]

    logger.info("Selected best model: %s (CV %s=%.4f)", best_name, metric, best_entry["cv_metrics"][metric])
    best_pipeline.fit(X_train, y_train)
    test_metrics = evaluate_holdout(best_pipeline, X_test, y_test, best_threshold)

    logger.info(
        "Holdout Test Metrics | PR-AUC: %.4f | ROC-AUC: %.4f | F1: %.4f | Recall: %.4f | Precision: %.4f",
        test_metrics["pr_auc"],
        test_metrics["roc_auc"],
        test_metrics["f1"],
        test_metrics["recall"],
        test_metrics["precision"],
    )

    models_dir = Path(config.modeling.models_dir)
    artifact_path = save_joblib(best_pipeline, models_dir / config.modeling.artifact_name)

    leaderboard = {
        name: entry["cv_metrics"] for name, entry in results.items()
    }
    metadata = {
        "best_model": best_name,
        "primary_metric": metric,
        "threshold": best_threshold,
        "cv_metrics": best_entry["cv_metrics"],
        "test_metrics": test_metrics,
        "leaderboard": leaderboard,
        "artifact_path": str(artifact_path),
    }
    save_json(metadata, models_dir / config.modeling.metadata_name)

    with mlflow.start_run(run_name=f"best_{best_name}_holdout"):
        mlflow.log_param("selected_model", best_name)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    return metadata


if __name__ == "__main__":
    run_training_pipeline()
