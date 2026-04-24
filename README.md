# Iris Classification – Productionized KNN Model

This project converts an exploratory Jupyter notebook into clean, reusable, production-style Python code for classifying Iris flower species.

The original notebook performed exploratory data analysis, duplicate removal, outlier handling, Logistic Regression training, KNN model selection, model evaluation, and manual prediction. This version organizes the same workflow into modular Python files that are easier to maintain, test, and upload to GitHub.

---

## Project Objective

Build a machine learning classification pipeline that predicts the Iris species using flower measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

The primary production model is **K-Nearest Neighbors (KNN)**. Logistic Regression is also included as an optional model for comparison.

---

## Project Structure

```text
iris-knn-production/
│
├── notebooks/
│   └── iris_knn_exploration.ipynb
│
├── src/
│   └── iris_classifier/
│       ├── __init__.py
│       ├── config.py
│       ├── data_loader.py
│       ├── preprocessing.py
│       ├── model.py
│       ├── evaluation.py
│       ├── visualization.py
│       ├── train.py
│       └── predict.py
│
├── data/
│   └── raw/
│
├── models/
│
├── outputs/
│   ├── plots/
│   └── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Workflow

The production pipeline follows these steps:

1. Load dataset
2. Validate required columns
3. Remove duplicate rows
4. Handle SepalWidthCm outliers
5. Split features and target
6. Create train-test split
7. Train KNN or Logistic Regression model
8. Evaluate model accuracy and confusion matrix
9. Save trained model
10. Generate prediction from command line

---

## Setup Instructions

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Make the source package available

From the project root, run:

```bash
export PYTHONPATH=src
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH="src"
```

---

## Train the Model

By default, the project uses the built-in Iris dataset from scikit-learn.

```bash
python src/iris_classifier/train.py
```

Train KNN with a specific K value:

```bash
python src/iris_classifier/train.py --model-type knn --k 2
```

Train Logistic Regression:

```bash
python src/iris_classifier/train.py --model-type logistic_regression
```

Use your own `iris.csv` file:

```bash
python src/iris_classifier/train.py --data-path data/raw/iris.csv
```

Expected CSV columns:

```text
SepalLengthCm
SepalWidthCm
PetalLengthCm
PetalWidthCm
Species
```

---

## Predict Species

After training, run:

```bash
python src/iris_classifier/predict.py \
  --sepal-length 5.1 \
  --sepal-width 3.5 \
  --petal-length 1.4 \
  --petal-width 0.2
```

Example output:

```text
Predicted species: setosa
```

---

## Outputs

After training, the project generates:

```text
models/iris_knn_model.joblib
outputs/reports/metrics.json
outputs/reports/confusion_matrix.csv
outputs/plots/k_selection_plot.png
```

---

## Original Notebook Logic Converted

| Notebook Step | Production Code |
|---|---|
| Load CSV | `data_loader.py` |
| Clean duplicates/outliers | `preprocessing.py` |
| Train Logistic Regression/KNN | `model.py` |
| Evaluate accuracy/confusion matrix | `evaluation.py` |
| Plot K-value accuracy | `visualization.py` |
| Manual prediction input | `predict.py` |

---

## Skills Demonstrated

- Machine Learning pipeline design
- KNN classification
- Logistic Regression comparison
- Data preprocessing
- Model evaluation
- Modular Python coding
- CLI-based training and prediction
- GitHub-ready ML project structure

---

## Future Improvements

- Add unit tests
- Add MLflow experiment tracking
- Add FastAPI prediction endpoint
- Add Streamlit UI
- Add Dockerfile
- Add GitHub Actions CI workflow

---

## Author

**Your Name**

QA Automation Engineer transitioning into Machine Learning and GenAI.
