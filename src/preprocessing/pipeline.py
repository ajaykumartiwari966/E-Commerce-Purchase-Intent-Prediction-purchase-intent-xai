
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config.settings import AppConfig
from src.features.engineering import BehavioralFeatureEngineer

ENGINEERED_NUMERIC_COLS: list[str] = [
    "TotalPages",
    "TotalDuration",
    "AvgDurationPerPage",
    "ProductPageShare",
    "ProductDurationShare",
    "BounceToExitRatio",
    "EngagementFriction",
    "LogPageValues",
    "PageValuePerProductPage",
]

ENGINEERED_BINARY_COLS: list[str] = ["HasPageValue"]


def build_preprocessor(config: AppConfig) -> ColumnTransformer:
    numeric_cols = config.schema_cfg.numeric_cols + ENGINEERED_NUMERIC_COLS
    categorical_cols = config.schema_cfg.categorical_cols
    boolean_cols = config.schema_cfg.boolean_cols + ENGINEERED_BINARY_COLS

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    boolean_pipe = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
            ("bool", boolean_pipe, boolean_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_training_pipeline(
    estimator,
    config: AppConfig,
) -> ImbPipeline:
    steps = [
        ("features", BehavioralFeatureEngineer()),
        ("preprocessor", build_preprocessor(config)),
    ]

    if config.modeling.imbalance_strategy.lower() == "smote":
        steps.append(("smote", SMOTE(random_state=config.project.random_state)))

    steps.append(("model", estimator))
    return ImbPipeline(steps=steps)
