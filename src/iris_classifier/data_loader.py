from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.datasets import load_iris

from src.iris_classifier.config import FEATURE_COLUMNS, TARGET_COLUMN


def load_data(data_path: Optional[str] = "../data/raw/iris.csv") -> pd.DataFrame:
    """
    Load the Iris dataset.

    If a CSV path is provided, the function loads the dataset from that file.
    If no CSV path is provided, it loads the built-in Iris dataset from scikit-learn.

    Expected CSV columns:
    - SepalLengthCm
    - SepalWidthCm
    - PetalLengthCm
    - PetalWidthCm
    - Species
    """
    if data_path:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path}")
        df = pd.read_csv(path)
    else:
        iris = load_iris(as_frame=True)
        df = iris.frame.rename(
            columns={
                "sepal length (cm)": "SepalLengthCm",
                "sepal width (cm)": "SepalWidthCm",
                "petal length (cm)": "PetalLengthCm",
                "petal width (cm)": "PetalWidthCm",
                "target": TARGET_COLUMN,
            }
        )
        target_names = dict(enumerate(iris.target_names))
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map(target_names)

    validate_columns(df)
    return df


def validate_columns(df: pd.DataFrame) -> None:
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
