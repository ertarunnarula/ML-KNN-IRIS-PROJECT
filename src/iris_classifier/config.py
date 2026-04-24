from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"

MODEL_PATH = MODEL_DIR / "iris_knn_model.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = REPORT_DIR / "confusion_matrix.csv"
K_SELECTION_PLOT_PATH = PLOT_DIR / "k_selection_plot.png"

FEATURE_COLUMNS = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]

TARGET_COLUMN = "Species"

RANDOM_STATE = 42
TEST_SIZE = 0.30
DEFAULT_K = 2
