from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_k_selection(k_results: list[dict], output_path: Path) -> None:
    """
    Save a train/test accuracy plot across different K values.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(k_results)

    plt.figure(figsize=(9, 5))
    plt.plot(results_df["k"], results_df["train_score"], marker="o", label="Train Accuracy")
    plt.plot(results_df["k"], results_df["test_score"], marker="^", label="Test Accuracy")
    plt.xticks(results_df["k"])
    plt.xlabel("K Value")
    plt.ylabel("Accuracy")
    plt.title("KNN Accuracy across K Values")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
