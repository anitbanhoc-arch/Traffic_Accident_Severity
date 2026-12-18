
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import prepare_features

os.makedirs("results", exist_ok=True)

print("=" * 60)
print("DU DOAN MUC DO NGHIEM TRONG TAI NAN")
print("=" * 60)

# ======================================
# 1. DOC DU LIEU TEST
# ======================================

test = pd.read_csv("data/test.csv")

print("\nKich thuoc du lieu test:")
print(test.shape)

# ======================================
# 2. TAI MO HINH DA HUAN LUYEN
# ======================================

model = joblib.load(
    "models/decision_tree.pkl"
)

print("\nTai mo hinh thanh cong!")

# ======================================
# 3. TIEN XU LY DU LIEU
# ======================================

X_test = prepare_features(test)

# Kiem tra cac thuoc tinh dau vao
required_columns = list(
    model.feature_names_in_
)

missing_columns = [
    col for col in required_columns
    if col not in X_test.columns
]

if missing_columns:
    raise ValueError(
        f"Thieu thuoc tinh: {missing_columns}"
    )

X_test = X_test[required_columns]

print("\nKich thuoc du lieu dau vao:")
print(X_test.shape)

# ======================================
# 4. DU DOAN MUC DO TAI NAN
# ======================================

predictions = model.predict(X_test)

probabilities = model.predict_proba(
    X_test
)

print("\nDu doan thanh cong!")

# ======================================
# 5. TAO BANG KET QUA
# ======================================

result = pd.DataFrame({
    "Num": test["Num"],
    "Accident_severity": predictions
})

# Luu file ket qua theo dinh dang Kaggle
result.to_csv(
    "results/predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ======================================
# 6. TAO BANG KET QUA CHI TIET
# ======================================

detailed_result = test.copy()

detailed_result["Predicted_severity"] = (
    predictions
)

for i, label in enumerate(model.classes_):

    detailed_result[f"Score_{label}"] = (
        probabilities[:, i]
    )

detailed_result["Prediction_score"] = (
    probabilities.max(axis=1)
)

detailed_result.to_csv(
    "results/detailed_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ======================================
# 7. THONG KE KET QUA DU DOAN
# ======================================

distribution = result[
    "Accident_severity"
].value_counts()

percentage = result[
    "Accident_severity"
].value_counts(
    normalize=True
) * 100

print("\n10 ket qua du doan dau tien:")
print(result.head(10))

print("\nPhan bo cac lop du doan:")
print(distribution)

print("\nTy le phan tram:")
print(percentage.round(2))

summary = pd.DataFrame({
    "Count": distribution,
    "Percentage": percentage.round(2)
})

summary.to_csv(
    "results/prediction_summary.csv",
    encoding="utf-8-sig"
)

# ======================================
# 8. VE BIEU DO COT
# ======================================

plt.figure(figsize=(10, 6))

ax = sns.countplot(
    data=result,
    x="Accident_severity",
    order=distribution.index,
    color="steelblue"
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Predicted Accident Severity")
plt.xlabel("Accident Severity")
plt.ylabel("Number of Accidents")
plt.tight_layout()

plt.savefig(
    "results/prediction_distribution.png",
    dpi=300
)

plt.close()

# ======================================
# 9. VE BIEU DO TRON
# ======================================

plt.figure(figsize=(8, 8))

distribution.plot(
    kind="pie",
    autopct="%1.2f%%",
    startangle=90
)

plt.title("Predicted Severity Proportion")
plt.ylabel("")
plt.tight_layout()

plt.savefig(
    "results/prediction_pie_chart.png",
    dpi=300
)

plt.close()

# ======================================
# 10. KIEM TRA KET QUA
# ======================================

assert len(result) == len(test)

assert result[
    "Accident_severity"
].notna().all()

print("\nTong so mau du doan:", len(result))

print("\n" + "=" * 60)
print("HOAN THANH DU DOAN!")
print("Ket qua da duoc luu trong results.")
print("=" * 60)
