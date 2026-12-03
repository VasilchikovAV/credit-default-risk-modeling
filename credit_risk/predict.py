"""Predict from a raw CSV or JSON file with the persisted pipeline."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .utils import read_records, save_predictions


def predict(model_path, input_path, output_path):
    bundle = joblib.load(model_path)
    records = read_records(input_path)
    with threadpool_limits(limits=2):
        probabilities = bundle["pipeline"].predict_proba(records)[:, 1]
    result = pd.DataFrame({
        "probability_default": probabilities,
        "predicted_default": (probabilities >= bundle["threshold"]).astype(int),
    })
    save_predictions(output_path, result)
    print(f"Saved {len(result)} predictions to {output_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/example_predictions.json"))
    args = parser.parse_args()
    predict(args.model, args.input, args.output)


if __name__ == "__main__":
    main()

