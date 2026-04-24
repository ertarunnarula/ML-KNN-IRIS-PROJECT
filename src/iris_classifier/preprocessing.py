from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.iris_classifier.config import FEATURE_COLUMNS, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the Iris dataset.

    Steps based on the original notebook:
    - remove duplicate rows
    - handle extreme SepalWidthCm values by replacing them with a reasonable value
    """
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()

    if "SepalWidthCm" in cleaned.columns:
        outlier_mask = (cleaned["SepalWidthCm"] < 2.2) | (cleaned["SepalWidthCm"] > 4.0)
        cleaned.loc[outlier_mask, "SepalWidthCm"] = 3.1

    return cleaned


def split_features_target(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return X, y


def create_train_test_split(X, y):
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
