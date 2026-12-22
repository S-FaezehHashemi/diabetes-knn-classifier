import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

def train_and_tune_knn():
    #  پوشه‌ های خروجی
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # لود کردن دیتاهای پیش پردازش شده
    train_path = os.path.join("data", "processed", "train_processed.csv")
    df_train = pd.read_csv(train_path)

    X_train = df_train.drop(columns=["Outcome"])
    y_train = df_train["Outcome"]

    print("=" * 65)
    print(f"آموزش مدل با {X_train.shape[0]} نمونه و {X_train.shape[1]} ویژگی آغاز شد.")
    print("=" * 65)

    #  تعریف فضای هایپر پارامترها و بررسی دیتاهای فرد برای جلوگیری از تساوی  Kها
    param_grid = {
        'n_neighbors': list(range(1, 32, 2)),  
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    #   Stratified 5-Fold برای حفظ نسبت کلاس‌ها
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # جستجوی شبکه‌ای (Grid Search) با معیار ارزیابی F1-weighted یا ROC-AUC / Accuracy
    grid_search = GridSearchCV(
        estimator=KNeighborsClassifier(),
        param_grid=param_grid,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        return_train_score=True
    )

    grid_search.fit(X_train, y_train)

    #  استخراج بهترین پارامترها و بهترین امتیاز CV
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    print(f" بهترین هایپر پارامترها: {best_params}")
    print(f" میانگین ROC-AUC در اعتبارسنجی متقاطع: {best_score:.4f}")
    print("=" * 65)

    #  رسم نمودار اثر تغییرات K بر دقت (برای تحلیل Bias-Variance Tradeoff)
    results_df = pd.DataFrame(grid_search.cv_results_)
    # فیلتر نتایج بر اساس بهترین ترکیب وزن و متریک برای مقایسه شفاف k
    best_metric = best_params['metric']
    best_weight = best_params['weights']
    subset = results_df[(results_df['param_metric'] == best_metric) & 
                        (results_df['param_weights'] == best_weight)]

    plt.figure(figsize=(10, 6))
    plt.plot(subset['param_n_neighbors'], subset['mean_train_score'], 
             marker='o', label='Train Score (Mean ROC-AUC)', color='navy', linestyle='--')
    plt.plot(subset['param_n_neighbors'], subset['mean_test_score'], 
             marker='s', label='Validation Score (Mean ROC-AUC)', color='crimson', linewidth=2)
    
    plt.axvline(x=best_params['n_neighbors'], color='green', linestyle=':', 
                label=f"Optimal K = {best_params['n_neighbors']}")
    plt.title(f"KNN Bias-Variance Trade-off Curve (Metric: {best_metric}, Weight: {best_weight})", fontsize=13)
    plt.xlabel("Number of Neighbors (K)", fontsize=11)
    plt.ylabel("ROC-AUC Score", fontsize=11)
    plt.xticks(list(range(1, 32, 2)))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    k_curve_path = os.path.join("results", "k_neighbors_optimization_curve.png")
    plt.savefig(k_curve_path, dpi=300)
    plt.close()
    print(f" نمودار بهینه ‌سازی K ذخیره شد در: {k_curve_path}")

    # ۷. ذخیره بهترین مدل نهایی
    best_model = grid_search.best_estimator_
    model_path = os.path.join("models", "best_knn_model.joblib")
    joblib.dump(best_model, model_path)
    print(f"مدل ذخیره شد :  {model_path}")
    print("=" * 65)

if __name__ == "__main__":
    train_and_tune_knn()
