import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def run_preprocessing():
    # ساخت مسیرهای ذخیره‌سازی
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    
    # خواندن داده‌های خام
    raw_data_path = os.path.join("data", "raw", "pima_indians_diabetes.csv")
    df = pd.read_csv(raw_data_path)
    
    # تفکیک ویژگی ها و لیبل های  x  و y 
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]
    
    # تبدیل صفرهای غیرممکن از نظر بیولوژیکی به NaN
    # ستون Pregnancies صفر معتبر داره (فردی که بارداری نداشته) ولی بقیه ۵ ستون نباید صفر باشند
    zero_invalid_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    X[zero_invalid_cols] = X[zero_invalid_cols].replace(0, np.nan)
    
    #  تقسیم به مجموعه‌های Train و Test 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("=" * 60)
    print("تقسیم داده‌ها انجام شد:")
    print(f"تعداد نمونه‌ های آموزش (Train): {X_train.shape[0]}")
    print(f"تعداد نمونه‌ های آزمون (Test):   {X_test.shape[0]}")
    print("=" * 60)
    
    #  پر کردن مقادیر گمشده 
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    #  مقیاس‌ بندی ویژگی‌ ها (Fit فقط روی Train و Transform روی هر دو)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)
    
    # تبدیل آرایه‌های نامپای به DataFrame با نام ستون‌ ها جهت خوانایی بهتر
    feature_names = X.columns
    df_train_processed = pd.DataFrame(X_train_scaled, columns=feature_names)
    df_train_processed['Outcome'] = y_train.values
    
    df_test_processed = pd.DataFrame(X_test_scaled, columns=feature_names)
    df_test_processed['Outcome'] = y_test.values
    
    # ذخیره داده‌های تمیز و مقیاس‌ شده
    train_save_path = os.path.join("data", "processed", "train_processed.csv")
    test_save_path = os.path.join("data", "processed", "test_processed.csv")
    
    df_train_processed.to_csv(train_save_path, index=False)
    df_test_processed.to_csv(test_save_path, index=False)
    
    print("داده‌ های پیش‌ پردازش‌ شده بدون نشت با موفقیت ذخیره شدند:")
    print(f" - {train_save_path}")
    print(f" - {test_save_path}")
    print("=" * 60)

if __name__ == "__main__":
    run_preprocessing()
