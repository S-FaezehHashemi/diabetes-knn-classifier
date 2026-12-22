import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report,confusion_matrix,roc_curve,auc, accuracy_score,precision_score,recall_score, f1_score)

def evaluate_model():
    os.makedirs("results", exist_ok=True)

    # لود مدل نهایی
    model_path = os.path.join("models", "best_knn_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"مدل یافت نشد: {model_path}")
    model = joblib.load(model_path)

    # لود دیتاهای تست
    test_path = os.path.join("data", "processed", "test_processed.csv")
    df_test = pd.read_csv(test_path)

    X_test = df_test.drop(columns=["Outcome"])
    y_test = df_test["Outcome"]

    # پیش بینی لیبل ها و احتمالات
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    #  محاسبه معیارهای ارزیابی کلیدی و ماتریس درهم‌ ریختگی
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    print("=" * 65)
    print("نتایج ارزیابی مدل روی داده‌ های آزمون (Test Set):")
    print("=" * 65)
    print(f"Accuracy:    {acc:.4f}")
    print(f"Precision:   {prec:.4f}")
    print(f"Recall:      {rec:.4f}  (حساسیت / شناسایی مبتلایان واقعی)")
    print(f"Specificity: {specificity:.4f}  (ویژگی / شناسایی افراد سالم)")
    print(f"F1-Score:    {f1:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print("\nگزارش دسته‌بندی کامل:\n")
    print(classification_report(y_test, y_pred, target_names=["Non-Diabetic (0)", "Diabetic (1)"]))
    print("=" * 65)

    # رسم و ذخیره ماتریس  Confusion Matrix
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=["Non-Diabetic (0)", "Diabetic (1)"],
                yticklabels=["Non-Diabetic (0)", "Diabetic (1)"],
                annot_kws={"size": 14})
    plt.title("Confusion Matrix on Test Set", fontsize=13, pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.tight_layout()

    cm_path = os.path.join("results", "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f" ماتریس درهم‌ ریختگی ذخیره شد : {cm_path}")

    #  رسم و ذخیره منحنی ROC
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'KNN ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random Chance')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    plt.ylabel('True Positive Rate (Recall)', fontsize=11)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=13, pad=12)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    roc_path = os.path.join("results", "roc_curve.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f" منحنی ROC ذخیره شد در: {roc_path}")

    #  ذخیره گزارش متنی عملکرد
    metrics_summary_path = os.path.join("results", "evaluation_metrics.txt")
    with open(metrics_summary_path, "w", encoding="utf-8") as f:
        f.write("K-NEAREST NEIGHBORS (KNN) EVALUATION SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"Accuracy:    {acc:.4f}\n")
        f.write(f"Precision:   {prec:.4f}\n")
        f.write(f"Recall:      {rec:.4f}\n")
        f.write(f"Specificity: {specificity:.4f}\n")
        f.write(f"F1-Score:    {f1:.4f}\n")
        f.write(f"ROC-AUC:     {roc_auc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, y_pred, target_names=["Non-Diabetic", "Diabetic"]))
    print(f" خلاصه معیارها ذخیره شد : {metrics_summary_path}")
    print("=" * 65)

if __name__ == "__main__":
    evaluate_model()
