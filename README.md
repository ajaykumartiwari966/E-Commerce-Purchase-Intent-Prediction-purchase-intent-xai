# E-Commerce Purchase-Intent Prediction (`purchase-intent-xai`)

End-to-end machine learning and Explainable AI (XAI) system that predicts online shopper purchase intent from session-level behavioral data, served via FastAPI and an interactive Streamlit dashboard.

## Architecture & Tech Stack

- **Language & Environment:** Python 3.11 (`.venv`)
- **Data & Preprocessing:** Pandas, NumPy, Scikit-learn (`ColumnTransformer`), `imbalanced-learn` (leakage-safe SMOTE pipeline)
- **Modeling & Tracking:** Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, MLflow (SQLite backend)
- **Explainable AI (XAI):** SHAP (global & local attributions), LIME (per-session local explanations)
- **Serving & UI:** FastAPI + Uvicorn (REST API), Streamlit (3-tab interactive dashboard)
- **MLOps & Quality:** Docker, Docker Compose, GitHub Actions CI, Ruff, Pytest

---

## Key Results

- **Validation Strategy:** 5-fold Stratified Cross-Validation with out-of-fold (OOF) probability threshold tuning.
- **Selection Metric:** PR-AUC (Precision-Recall Area Under Curve) to handle class imbalance properly.
- **Best Model:** XGBoost — **0.8599 Test PR-AUC**.
- **Feature Engineering:** 10 custom behavioral features (`BehavioralFeatureEngineer`) + Mutual Information feature selection.

---

## Project Structure

```text
purchase-intent-xai/
├── .github/workflows/ci.yml      # GitHub Actions: Ruff lint, model training, pytest, Docker build
├── dashboard/app.py              # 3-tab Streamlit UI
├── dataset/                      # Raw & processed session data
├── docker/
│   ├── Dockerfile.api            # FastAPI container
│   └── Dockerfile.dashboard      # Streamlit container
├── docs/model_card.md            # Model card & governance documentation
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   ├── 02_features.ipynb         # Feature engineering & Mutual Info selection
│   ├── 03_modeling.ipynb         # 6-model 5-fold CV & MLflow tracking
│   └── 04_xai.ipynb              # Global/local SHAP & LIME analysis
├── src/
│   ├── api/                      # FastAPI app & schemas
│   ├── data/                     # Loading & schema validation
│   ├── features/                 # Behavioral feature engineering & selection
│   ├── models/                   # Training, CV selection & artifact persistence
│   ├── preprocessing/            # Leakage-safe ColumnTransformer + SMOTE pipeline
│   └── xai/                      # SHAP & LIME explainers
├── tests/                        # Unit & API integration tests (9/9 passing)
├── docker-compose.yml            # Multi-container API + Dashboard stack
└── requirements.txt
```

---

## Local Setup (Windows PowerShell)

```powershell
# 1. Clone and enter the repository
git clone [https://github.com/ajaykumartiwari966/purchase-intent-xai.git](https://github.com/ajaykumartiwari966/purchase-intent-xai.git)
cd purchase-intent-xai

# 2. Create and activate the Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies and package in editable mode
pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

---

## Usage

### 1. Train & Select the Best Model
Trains all 6 candidate models with 5-fold CV, logs runs to MLflow, and saves the best artifact to `models/`:
```powershell
python -m src.models.selection
```

### 2. Run the FastAPI Service
```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
- Health check: `GET http://localhost:8000/health`
- Interactive Swagger docs: `http://localhost:8000/docs`
- Includes prediction, SHAP explanation, and `/explain/lime` endpoints.

### 3. Run the Streamlit Dashboard
In a second terminal with `.venv` activated:
```powershell
streamlit run dashboard/app.py --server.port 8501
```
Open `http://localhost:8501`.

### 4. Run with Docker Compose
```powershell
docker compose up --build -d
```
- API: `http://localhost:8000/health`
- Dashboard: `http://localhost:8501`
- Stop containers: `docker compose down`

---

## Testing & Linting

```powershell
ruff check src tests dashboard
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) automatically runs linting, model training, the full `pytest` suite, and `docker compose build` on every push and pull request to `main`.
