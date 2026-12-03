"""Configurations used in the original comparison."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, FEATURES, CreditFeatures


def build_model(algorithm="hist_gradient_boosting", seed=42):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if algorithm == "logistic_regression":
        numeric_steps.append(("scaler", StandardScaler()))
        classifier = LogisticRegression(C=0.1, max_iter=1500, random_state=seed)
    elif algorithm == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=160, min_samples_leaf=10, max_depth=None,
            max_features="sqrt", n_jobs=2, random_state=seed,
        )
    elif algorithm == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.07, max_leaf_nodes=15,
            l2_regularization=5, early_stopping=False, random_state=seed,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    numeric = [c for c in FEATURES if c not in CATEGORICAL_FEATURES]
    preprocess = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("category", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL_FEATURES),
    ], remainder="drop", sparse_threshold=0)
    return Pipeline([
        ("features", CreditFeatures()),
        ("preprocess", preprocess),
        ("model", classifier),
    ])

