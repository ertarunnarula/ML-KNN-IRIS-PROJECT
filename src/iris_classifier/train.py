from __future__ import annotations

import argparse
import json

import joblib

from src.iris_classifier.config import (
    CONFUSION_MATRIX_PATH,
    DEFAULT_K,
    K_SELECTION_PLOT_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
)
from src.iris_classifier.data_loader import load_data
from src.iris_classifier.evaluation import evaluate_classifier, save_confusion_matrix, save_metrics
from src.iris_classifier.model import find_best_k, train_knn_model, train_logistic_regression_model
from src.iris_classifier.preprocessing import clean_data, create_train_test_split, split_features_target
from src.iris_classifier.visualization import plot_k_selection


def train_pipeline(data_path: str | None = None, model_type: str = "knn", k: int = DEFAULT_K) -> dict:
    df = load_data(data_path)
    df = clean_data(df)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)

    if model_type == "knn":
        k_results = find_best_k(X_train, X_test, y_train, y_test)
        plot_k_selection(k_results, K_SELECTION_PLOT_PATH)
        model = train_knn_model(X_train, y_train, n_neighbors=k)
    elif model_type == "logistic_regression":
        model = train_logistic_regression_model(X_train, y_train)
        k_results = None
    else:
        raise ValueError("model_type must be either 'knn' or 'logistic_regression'")

    evaluation = evaluate_classifier(model, X_test, y_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metrics = evaluation["metrics"]
    metrics["model_type"] = model_type
    if model_type == "knn":
        metrics["n_neighbors"] = k
        metrics["k_selection_results"] = k_results

    save_metrics(metrics, METRICS_PATH)
    save_confusion_matrix(evaluation["confusion_matrix"], evaluation["labels"], CONFUSION_MATRIX_PATH)

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train an Iris classification model.")
    parser.add_argument("--data-path", default=None, help="Optional path to iris.csv")
    parser.add_argument(
        "--model-type",
        default="knn",
        choices=["knn", "logistic_regression"],
        help="Model to train",
    )
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Number of neighbors for KNN")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = train_pipeline(data_path=args.data_path, model_type=args.model_type, k=args.k)
    print(json.dumps(results, indent=4))
