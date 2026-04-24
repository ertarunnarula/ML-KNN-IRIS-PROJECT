from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


def train_knn_model(X_train, y_train, n_neighbors: int = 2) -> KNeighborsClassifier:
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    return model


def train_logistic_regression_model(X_train, y_train) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


def find_best_k(X_train, X_test, y_train, y_test, max_k: int = 20) -> list[dict]:
    """
    Train KNN models with different K values and return train/test scores.
    """
    results = []

    for k in range(1, max_k + 1):
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)

        results.append(
            {
                "k": k,
                "train_score": round(model.score(X_train, y_train), 4),
                "test_score": round(model.score(X_test, y_test), 4),
            }
        )

    return results
