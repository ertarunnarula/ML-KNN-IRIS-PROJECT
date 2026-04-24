# 🌸 Iris Classification using K-Nearest Neighbors (KNN)

A production-ready machine learning project that demonstrates how to **train, evaluate, and deploy a KNN classification model** using the famous **Iris dataset**.

This project converts exploratory notebook-based ML work into a **modular, reusable, and scalable Python codebase**.

---

## 🚀 Project Overview

This project solves a **multi-class classification problem**:

> Predict the species of an Iris flower based on its features:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

---

## 🧠 Machine Learning Algorithm

* **K-Nearest Neighbors (KNN)**
* Distance-based classification
* Non-parametric supervised learning algorithm

---

## 📁 Project Structure

```text
iris-knn-production/
│
├── src/iris_classifier/        # Core ML modules
│   ├── preprocess.py           # Data preprocessing
│   ├── train_model.py          # Model training logic
│   ├── predict_model.py        # Prediction logic
│
├── notebooks/                  # Original notebook (for reference)
│   └── iris_classification.ipynb
│
├── outputs/
│   ├── models/                 # Saved trained models
│   │   └── knn_model.pkl
│   ├── plots/                  # Visualizations (future use)
│   └── reports/                # Evaluation reports
│
├── train.py                    # Training entry point
├── predict.py                  # Prediction entry point
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Tech Stack

* Python 3.x
* NumPy
* Pandas
* Scikit-learn
* Joblib (for model persistence)

---

## 🔬 Workflow

### 1️⃣ Data Loading

* Load Iris dataset from `sklearn.datasets`

### 2️⃣ Data Preprocessing

* Feature selection
* Train-test split
* Feature scaling (if applied)

### 3️⃣ Model Training

* Train KNN model using training data
* Choose number of neighbors (k)

### 4️⃣ Model Evaluation

* Evaluate using accuracy and confusion matrix

### 5️⃣ Model Persistence

* Save trained model using `joblib`

### 6️⃣ Prediction

* Load saved model
* Predict class for new input data

---

## 📦 Installation

### Clone repository

```bash
git clone https://github.com/your-username/ML-KNN-IRIS-PROJECT.git
cd ML-KNN-IRIS-PROJECT
```

### Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train the model

```bash
python train.py
```

Output:

* Model is trained
* Saved to:

```text
outputs/models/knn_model.pkl
```

---

### Run prediction

```bash
python predict.py
```

Output example:

```text
Predicted class: [0]
```

---

## 🧪 Sample Input

```python
[5.1, 3.5, 1.4, 0.2]
```

Represents:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

---

## 📊 Model Output

| Class | Species    |
| ----- | ---------- |
| 0     | Setosa     |
| 1     | Versicolor |
| 2     | Virginica  |

---


## 💼 Why This Project Matters

This project demonstrates:

* Modular and maintainable ML architecture
* Model persistence and reuse
* Real-world ML engineering practices

---

## 👨‍💻 Author

**Tarun Narula**

* QA Automation Lead transitioning into Machine Learning & GenAI
* Focus: Intelligent automation and applied ML systems


---

## ⭐ If you found this useful

Give this repo a ⭐ and connect on LinkedIn!

---
