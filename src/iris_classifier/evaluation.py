from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_classifier(model, X_test, y_test) -> dict:
    predictions = model.predict(X_test)

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, predictions, labels=labels)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "labels": labels,
    }

    return {
        "predictions": predictions,
        "metrics": metrics,
        "confusion_matrix": cm,
        "labels": labels,
    }


def save_metrics(metrics: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)


def save_confusion_matrix(matrix, labels, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(matrix, index=labels, columns=labels)
    df.to_csv(output_path)
