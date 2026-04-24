from __future__ import annotations

import argparse

import joblib
import pandas as pd

from src.iris_classifier.config import FEATURE_COLUMNS, MODEL_PATH


def predict_species(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
    model_path=MODEL_PATH,
) -> str:
    model = joblib.load(model_path)

    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURE_COLUMNS,
    )

    prediction = model.predict(input_data)[0]
    return str(prediction)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict Iris species using a trained model.")
    parser.add_argument("--sepal-length", type=float, required=True)
    parser.add_argument("--sepal-width", type=float, required=True)
    parser.add_argument("--petal-length", type=float, required=True)
    parser.add_argument("--petal-width", type=float, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    species = predict_species(
        sepal_length=args.sepal_length,
        sepal_width=args.sepal_width,
        petal_length=args.petal_length,
        petal_width=args.petal_width,
    )
    print(f"Predicted species: {species}")
