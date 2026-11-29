# Model Card — Purchase-Intent XAI

## Model Details
- **Selected Model:** `xgboost`
- **Primary Selection Metric:** `pr_auc`
- **Decision Threshold (OOF-tuned):** `0.54`
- **Imbalance Handling:** `smote` (applied strictly inside CV folds)

## Holdout Test Performance
| Metric | CV (OOF) | Holdout Test |
| :--- | :---: | :---: |
| PR-AUC | 0.8370 | 0.8599 |
| ROC-AUC | 0.9664 | 0.9713 |
| F1 Score | 0.7670 | 0.7824 |
| Recall | 0.7853 | 0.8011 |
| Precision | 0.7495 | 0.7646 |

## Candidate Model Leaderboard (5-Fold CV)
| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| logistic_regression | 0.8325 | 0.9653 | 0.7624 | 0.8058 | 0.7234 |
| decision_tree | 0.7557 | 0.9510 | 0.7323 | 0.8231 | 0.6596 |
| random_forest | 0.8238 | 0.9655 | 0.7638 | 0.8317 | 0.7062 |
| xgboost | 0.8370 | 0.9664 | 0.7670 | 0.7853 | 0.7495 |
| lightgbm | 0.8309 | 0.9644 | 0.7616 | 0.7906 | 0.7346 |
| catboost | 0.8368 | 0.9657 | 0.7599 | 0.8264 | 0.7033 |

## Intended Use & Limitations
- **Intended Use:** Real-time e-commerce session conversion scoring and marketing intervention prioritization.
- **Limitations:** Trained on historical session aggregates; performance may drift during major promotional shifts or site redesigns. Re-evaluate PR-AUC and threshold quarterly.
