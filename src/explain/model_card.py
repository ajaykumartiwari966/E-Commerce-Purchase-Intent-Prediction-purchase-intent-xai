from pathlib import Path

from src.config.settings import load_config
from src.utils.io import load_json


def generate_model_card(output_path: str | Path = "docs/model_card.md") -> Path:
    cfg = load_config()
    meta_path = Path(cfg.modeling.models_dir) / cfg.modeling.metadata_name
    meta = load_json(meta_path)

    test_m = meta["test_metrics"]
    cv_m = meta["cv_metrics"]

    rows = "\n".join(
        f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['f1']:.4f} | {m['recall']:.4f} | {m['precision']:.4f} |"
        for name, m in meta["leaderboard"].items()
    )

    content = f"""# Model Card — Purchase-Intent XAI

## Model Details
- **Selected Model:** `{meta['best_model']}`
- **Primary Selection Metric:** `{meta['primary_metric']}`
- **Decision Threshold (OOF-tuned):** `{meta['threshold']:.2f}`
- **Imbalance Handling:** `{cfg.modeling.imbalance_strategy}` (applied strictly inside CV folds)

## Holdout Test Performance
| Metric | CV (OOF) | Holdout Test |
| :--- | :---: | :---: |
| PR-AUC | {cv_m['pr_auc']:.4f} | {test_m['pr_auc']:.4f} |
| ROC-AUC | {cv_m['roc_auc']:.4f} | {test_m['roc_auc']:.4f} |
| F1 Score | {cv_m['f1']:.4f} | {test_m['f1']:.4f} |
| Recall | {cv_m['recall']:.4f} | {test_m['recall']:.4f} |
| Precision | {cv_m['precision']:.4f} | {test_m['precision']:.4f} |

## Candidate Model Leaderboard (5-Fold CV)
| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
{rows}

## Intended Use & Limitations
- **Intended Use:** Real-time e-commerce session conversion scoring and marketing intervention prioritization.
- **Limitations:** Trained on historical session aggregates; performance may drift during major promotional shifts or site redesigns. Re-evaluate PR-AUC and threshold quarterly.
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out


if __name__ == "__main__":
    path = generate_model_card()
    print(f"Model card generated at: {path.resolve()}")
