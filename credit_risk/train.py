"""Retrain and package the previously selected configuration."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .data import DATA_URL, load_dataset, make_split
from .features import RAW_FEATURES
from .models import build_model
from .utils import (
    classification_metrics, download, environment, save_quality_plot,
    sha256, write_json,
)

DEFAULT_THRESHOLD = 0.24  # Frozen choice from the original validation experiment.


def run(data_path, out, seed=42, bootstrap=200):
    data = load_dataset(data_path)
    parts, group_keys = make_split(data, seed)
    train_idx, test_idx = parts["train"], parts["test"]
    model = build_model(seed=seed)
    with threadpool_limits(limits=2):
        model.fit(data.loc[train_idx, RAW_FEATURES], data.loc[train_idx, "DEFAULT"])
        probabilities = model.predict_proba(data.loc[test_idx, RAW_FEATURES])[:, 1]
    target = data.loc[test_idx, "DEFAULT"].to_numpy()
    metrics = classification_metrics(target, probabilities, DEFAULT_THRESHOLD)
    metrics["gini"] = 2 * metrics["roc_auc"] - 1

    test_groups = group_keys.loc[test_idx].to_numpy()
    unique_groups = np.unique(test_groups)
    positions = {group: np.flatnonzero(test_groups == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(bootstrap):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([positions[group] for group in sampled])
        if len(np.unique(target[indices])) == 2:
            aucs.append(roc_auc_score(target[indices], probabilities[indices]))
    if aucs:
        metrics["roc_auc_bootstrap_95"] = np.quantile(aucs, [0.025, 0.975]).tolist()

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = {"pipeline": model, "threshold": DEFAULT_THRESHOLD, "positive_class": 1}
    joblib.dump(bundle, out / "model.joblib", compress=3)
    reloaded = joblib.load(out / "model.joblib")
    with threadpool_limits(limits=2):
        reloaded_p = reloaded["pipeline"].predict_proba(data.loc[test_idx, RAW_FEATURES])[:, 1]
    np.testing.assert_allclose(probabilities, reloaded_p, rtol=1e-12, atol=1e-12)
    # The wrapper accepts raw columns, their original aliases and any column order.
    reversed_input = data.loc[test_idx[:3], RAW_FEATURES[::-1]]
    with threadpool_limits(limits=2):
        np.testing.assert_allclose(
            probabilities[:3], reloaded["pipeline"].predict_proba(reversed_input)[:, 1],
            rtol=1e-12, atol=1e-12,
        )
    pd.DataFrame({
        "ID": data.loc[test_idx, "ID"], "DEFAULT": target,
        "probability_default": probabilities,
        "predicted_default": (probabilities >= DEFAULT_THRESHOLD).astype(int),
    }).to_csv(out / "test_predictions.csv", index=False)
    split = pd.Series(index=data.index, dtype="object")
    for name, indices in parts.items():
        split.loc[indices] = name
    pd.DataFrame({"ID": data["ID"], "part": split}).to_csv(out / "split_ids.csv", index=False)
    metadata = {
        "run_type": "retrain_previously_selected_configuration",
        "selection": "Original notebook: 7 manual configurations; winner fixed before this run",
        "calibration": "Not applied: rejected by original validation experiment",
        "threshold_source": "Original validation scenario; fixed at 0.24, not retuned on test",
        "data": {"source": DATA_URL, "sha256": sha256(data_path), "rows": len(data)},
        "split_sizes": {name: len(indices) for name, indices in parts.items()},
        "raw_features": RAW_FEATURES, "seed": seed, "bootstrap_repeats": bootstrap,
        "model_parameters": model.named_steps["model"].get_params(),
        "environment": environment(),
        "checks": {"serialization_equal": True, "column_order_equal": True, "groups_disjoint": True},
    }
    write_json(out / "metrics.json", metrics)
    write_json(out / "metadata.json", metadata)
    save_quality_plot(target, probabilities, DEFAULT_THRESHOLD, out / "test_quality.png")
    sample = data.loc[test_idx[:3], RAW_FEATURES]
    write_json(out.parent / "examples" / "input.json", sample.to_dict(orient="records"))
    print(f"Test ROC-AUC: {metrics['roc_auc']:.6f}; artifacts: {out}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/default_credit_card.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=200)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be non-negative")
    if not args.data.exists():
        if not args.download:
            parser.error("Dataset missing; provide --data or use --download")
        download(DATA_URL, args.data)
    run(args.data, args.out, bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()

