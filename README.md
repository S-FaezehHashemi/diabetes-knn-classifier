# 🩺 End-to-End Pima Indians Diabetes Classification with KNN

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning pipeline built with Scikit-Learn to predict diabetes onset using the **Pima Indians Diabetes Dataset**. This project emphasizes sound data preprocessing principles (handling biologically invalid zero measurements, strictly preventing data leakage) and comprehensive model evaluation using **K-Nearest Neighbors (KNN)**.

---

##  Executive Summary & Key Highlights
- **Biological Zero Handling:** Uncovered that features such as `Insulin` (48.70%) and `SkinThickness` (29.56%) contained structurally missing values recorded as zeros.
- **Leakage-Free Preprocessing:** Split train and test partitions (`stratify=y`) before computing statistical medians and scaling parameters. All imputations and standardizations were fitted solely on training splits.
- **Hyperparameter Optimization:** Employed `GridSearchCV` with **Stratified 5-Fold Cross-Validation** optimizing over $K \in [1, 31]$, distance metrics (Euclidean vs. Manhattan), and weighting schemes.
- **Balanced Diagnostic Assessment:** Evaluated beyond raw accuracy by inspecting Recall, Specificity, Precision, and ROC-AUC curve diagnostics.

---

##  Exploratory Data Analysis (EDA)

### 1. Biological Zeros as Missing Values
Physiologically, blood glucose, diastolic blood pressure, triceps skinfold thickness, 2-hour serum insulin, and body mass index cannot be zero in living subjects. Treating them as valid numerical zeros severely distorts distance calculations in metric-based learners like KNN.

| Feature | Zero Count | Percentage of Dataset | Imputation Strategy |
| :--- | :---: | :---: | :--- |
| **Insulin** | 374 | 48.70% | Median (Train split only) |
| **SkinThickness** | 227 | 29.56% | Median (Train split only) |
| **BloodPressure** | 35 | 4.56% | Median (Train split only) |
| **BMI** | 11 | 1.43% | Median (Train split only) |
| **Glucose** | 5 | 0.65% | Median (Train split only) |
| *Pregnancies* | 111 | 14.45% | *Kept as valid zero (nulliparous)* |

<p align="center">
  <img src="results/missing_values_barplot.png" width="70%" alt="Missing Values Distribution"/>
</p>

### 2. Feature Correlation Matrix
A Pearson correlation matrix was computed to understand linear relationships with the target `Outcome`:
- **Glucose** demonstrates the strongest correlation ($r \approx 0.47$) with diabetes incidence.
- **BMI** ($r \approx 0.29$) and **Age** ($r \approx 0.24$) serve as significant secondary factors.

<p align="center">
  <img src="results/correlation_matrix.png" width="65%" alt="Correlation Matrix Heatmap"/>
</p>

---

##  Preprocessing & Methodology

1. **Splitting:** 80% train (614 instances), 20% test (154 instances) using stratified sampling to preserve the 65.1% : 34.9% target distribution.
2. **Imputation:** Median was preferred over mean to mitigate the effect of skewed biomarker distributions.
3. **Feature Scaling:** Since KNN relies on Minkowski/Euclidean distances, standard scaling ensures higher-magnitude features (e.g., Insulin) do not dominate smaller-magnitude features (e.g., Diabetes Pedigree Function).

---

##  Model Optimization & Hyperparameter Tuning

Grid search with `StratifiedKFold(n_splits=5)` was conducted across:
- `n_neighbors`: Odd integers from 1 to 31
- `weights`: `['uniform', 'distance']`
- `metric`: `['euclidean', 'manhattan']`

The bias-variance tradeoff across varying $K$ values was tracked:

<p align="center">
  <img src="results/k_neighbors_optimization_curve.png" width="70%" alt="Hyperparameter Optimization Curve"/>
</p>

---

##  Final Model Performance (Test Set Evaluation)

The optimal model was evaluated on the completely unseen holdout test set (154 samples: 100 non-diabetic, 54 diabetic):

| Evaluation Metric | Test Set Score | Note / Clinical Implication |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.8078** | Demonstrates strong class-separation capacity across thresholds |
| **Accuracy** | **0.7468** | Overall percentage of correct predictions |
| **Specificity** | **0.8500** | High true negative rate (85 / 100 healthy individuals correctly identified) |
| **Precision (Class 1)** | **0.6667** | Positive predictive value (30 true positives out of 45 positive predictions) |
| **Recall (Class 1)** | **0.5556** | Sensitivity: Identifies 30 of 54 actual diabetic cases |
| **F1-Score (Class 1)** | **0.6061** | Harmonic mean of Precision and Recall |

### Diagnostic Confusion Matrix & ROC Curve
<p align="center">
  <img src="results/confusion_matrix.png" width="48%" alt="Confusion Matrix"/>
  <img src="results/roc_curve.png" width="48%" alt="ROC Curve"/>
</p>

### Classification Breakdown
```text
precision    recall  f1-score   support

Non-Diabetic (0)       0.78      0.85      0.81       100
Diabetic (1)       0.67      0.56      0.61        54

accuracy                           0.75       154
macro avg       0.72      0.70      0.71       154
weighted avg       0.74      0.75      0.74       154

diabetes-knn-classifier/
├── data/
│   ├── raw/
│   │   └── pima_indians_diabetes.csv
│   └── processed/
│       ├── train_processed.csv
│       └── test_processed.csv
├── notebooks/
│   └── 01_eda.py
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── models/
│   └── best_knn_model.joblib
├── results/
│   ├── missing_values_barplot.png
│   ├── correlation_matrix.png
│   ├── k_neighbors_optimization_curve.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── evaluation_metrics.txt
├── requirements.txt
├── .gitignore
└── README.md
