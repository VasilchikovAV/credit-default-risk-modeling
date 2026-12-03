"""Deterministic feature construction from the 23 original UCI predictors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
] + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]
ENGINEERED_FEATURES = [
    "MAX_DELAY", "N_DELAY", "N_DELAY_2PLUS", "BILL_TO_LIMIT",
    "MEAN_PAYMENT_TO_LIMIT", "LAST_PAYMENT_TO_LIMIT", "BILL_CHANGE_TO_LIMIT",
]
FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


def canonical_columns(frame):
    aliases = dict(zip([f"X{i}" for i in range(1, 24)], RAW_FEATURES))
    aliases["Y"] = "DEFAULT"
    # Accept either original UCI X1...X23 names or descriptive names.
    aliases = {a: b for a, b in aliases.items() if a in frame and b not in frame}
    result = frame.rename(columns=aliases).copy()
    if result.columns.duplicated().any():
        raise ValueError("Duplicate column names are not supported")
    return result


class CreditFeatures(TransformerMixin, BaseEstimator):
    """Include feature construction in the persisted model."""
    def fit(self, X, y=None):
        self.transform(X)
        self.n_features_in_ = len(RAW_FEATURES)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("Expected a non-empty pandas DataFrame")
        frame = canonical_columns(X)
        missing = sorted(set(RAW_FEATURES) - set(frame.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        result = frame[RAW_FEATURES].apply(pd.to_numeric, errors="raise").copy()
        if np.isinf(result.to_numpy(dtype=float)).any():
            raise ValueError("Input contains infinite values")
        if (result["LIMIT_BAL"].dropna() <= 0).any():
            raise ValueError("LIMIT_BAL must be positive")
        result["EDUCATION"] = result["EDUCATION"].where(
            result["EDUCATION"].isin([1, 2, 3, 4]), 0,
        )
        result["MARRIAGE"] = result["MARRIAGE"].where(
            result["MARRIAGE"].isin([1, 2, 3]), 0,
        )
        delays = result[["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]]
        result["MAX_DELAY"] = delays.clip(lower=0).max(axis=1)
        result["N_DELAY"] = (delays > 0).sum(axis=1)
        result["N_DELAY_2PLUS"] = (delays >= 2).sum(axis=1)
        result["BILL_TO_LIMIT"] = result["BILL_AMT1"] / result["LIMIT_BAL"]
        result["MEAN_PAYMENT_TO_LIMIT"] = (
            result[[f"PAY_AMT{i}" for i in range(1, 7)]].mean(axis=1) / result["LIMIT_BAL"]
        )
        result["LAST_PAYMENT_TO_LIMIT"] = result["PAY_AMT1"] / result["LIMIT_BAL"]
        result["BILL_CHANGE_TO_LIMIT"] = (
            result["BILL_AMT1"] - result["BILL_AMT6"]
        ) / result["LIMIT_BAL"]
        return result.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURES, dtype=object)

