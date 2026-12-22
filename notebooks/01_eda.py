import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ساخت پوشه نتایج برای ذخیره نتایج
os.makedirs("results", exist_ok=True)

# لود کردن دیتاها
DATA_PATH = os.path.join("data", "raw", "pima_indians_diabetes.csv")
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("۱. مشخصات کلی دیتاست:")
print("=" * 60)
print(df.info())
print("\n۵ سطر ابتدایی دیتاست:")
print(df.head())

#  تحلیل صفرهای غیرممکن از نظر پزشکی (Biological Invalid Zeros)
zero_invalid_cols = [ "Glucose","BloodPressure","SkinThickness","Insulin", "BMI",]

print("\n" + "=" * 60)
print("۲. تحلیل مقادیر صفر نامعتبر (Missing Values پنهان):")
print("=" * 60)

missing_counts = {}
for col in zero_invalid_cols:
    zeros = (df[col] == 0).sum()
    pct = (zeros / len(df)) * 100
    missing_counts[col] = zeros
    print(f"ویژگی {col:15s}: {zeros:3d} مقدار صفر ({pct:5.2f}% کل داده‌ها)")

#  بررسی تعادل کلاس متغیر هدف (Outcome)
target_counts = df["Outcome"].value_counts()
print("\n" + "=" * 60)
print("۳. توزیع کلاس هدف (Outcome):")
print("=" * 60)
print(
    f"کلاس ۰ (عدم ابتلا): {target_counts[0]} نفر ({(target_counts[0]/len(df))*100:.2f}%)"
)
print(
    f"کلاس ۱ (مبتلا به دیابت): {target_counts[1]} نفر ({(target_counts[1]/len(df))*100:.2f}%)"
)

#  رسم و ذخیره نمودار میله‌ای مقادیر صفر نامعتبر
plt.figure(figsize=(9, 5))
colors = sns.color_palette("mako", len(missing_counts))
bars = plt.bar(missing_counts.keys(),missing_counts.values(),color=colors,edgecolor="black",)
plt.title(
    "Count of Biologically Invalid Zeros per Feature",
    fontsize=14,
    fontweight="bold",
)
plt.xlabel("Features", fontsize=12)
plt.ylabel("Number of Zero Values", fontsize=12)
plt.grid(axis="y", linestyle="--", alpha=0.7)

# درج ارقام بالای هر ستون
for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        yval + 4,
        int(yval),
        ha="center",
        va="bottom",
        fontweight="bold",
    )

plt.tight_layout()
plt.savefig("results/missing_values_barplot.png", dpi=300)
plt.close()

# رسم ماتریس همبستگی (Correlation Heatmap)
plt.figure(figsize=(10, 8))
corr_matrix = df.corr()
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.8},
)
plt.title(
    "Pearson Correlation Matrix of Features", fontsize=14, fontweight="bold"
)
plt.tight_layout()
plt.savefig("results/correlation_matrix.png", dpi=300)
plt.close()

print("\n" + "=" * 60)
print(" تحلیل EDA با موفقیت انجام شد!")
print(" نمودارها با کیفیت بالا در پوشه results/ ذخیره شدند:")
print("  - results/missing_values_barplot.png")
print("  - results/correlation_matrix.png")
print("=" * 60)
