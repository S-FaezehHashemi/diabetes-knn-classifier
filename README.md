# 🩺 End-to-End Diabetes Classification using K-Nearest Neighbors (KNN)

A professional, production-ready machine learning pipeline for predicting diabetes in Pima Indian women, featuring leakage-free preprocessing, biological invalid-zero imputation, and hyperparameter tuning with GridSearchCV.

---

## 📌 Problem Statement
The dataset is originally from the **National Institute of Diabetes and Digestive and Kidney Diseases**. The objective is to predict whether a patient has diabetes (`1`) or not (`0`) based on certain diagnostic measurements.

### ⚠️ Biological Zero-Value Challenge
In the Pima Indians Diabetes dataset, values of `0` in biological features like:
- **Glucose**
- **Blood Pressure**
- **Skin Thickness**
- **Insulin**
- **BMI**

are physically impossible and represent hidden missing values. In this project, these are handled rigorously using median imputation derived **strictly from the training set** to prevent data leakage.

---

## 📂 Project Structure
```text
diabetes-knn-classifier/
├── data/
│   ├── raw/             # Original immutable dataset
│   └── processed/       # Scaled and imputed splits (train/test)
├── notebooks/           # Exploratory data analysis scripts
├── src/                 # Reusable pipeline scripts (preprocessing, modeling)
├── results/             # Generated plots, confusion matrix, and metrics
├── models/              # Serialized trained models (.joblib)
├── .gitignore
├── requirements.txt
└── README.md
