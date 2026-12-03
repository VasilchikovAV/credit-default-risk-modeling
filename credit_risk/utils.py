"""Utilities for recording a reproducible local run."""
from __future__ import annotations

import hashlib
import json
import platform
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score,
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(url, destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def environment():
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib"]
    return {
        "python": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "packages": {name: version(name) for name in packages},
    }


def read_records(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(value, dict):
            value = [value]
        if not isinstance(value, list) or not value or not all(isinstance(x, dict) for x in value):
            raise ValueError("JSON input must be an object or a non-empty array of objects")
        return pd.DataFrame(value)
    return pd.read_csv(path)


def save_predictions(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        write_json(path, frame.to_dict(orient="records"))
    else:
        frame.to_csv(path, index=False, encoding="utf-8")


def classification_metrics(target, probabilities, threshold):
    predicted = np.asarray(probabilities) >= threshold
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "average_precision": float(average_precision_score(target, probabilities)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "log_loss": float(log_loss(target, probabilities, labels=[0, 1])),
        "f1": float(f1_score(target, predicted, zero_division=0)),
        "precision": float(precision_score(target, predicted, zero_division=0)),
        "recall": float(recall_score(target, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(target, predicted)),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(target, predicted, labels=[0, 1]).tolist(),
    }


def save_quality_plot(target, probabilities, threshold, path):
    import os
    cache = Path(path).resolve().parent / ".matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    RocCurveDisplay.from_predictions(target, probabilities, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(target, probabilities, ax=axes[1])
    ConfusionMatrixDisplay.from_predictions(
        target, np.asarray(probabilities) >= threshold, ax=axes[2],
        colorbar=False, values_format="d",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

