
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Tao thu muc luu ket qua
os.makedirs("results", exist_ok=True)

# ======================================
# 1. DOC BO DU LIEU
# ======================================

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("=" * 60)
print("PHAN TICH DU LIEU TAI NAN GIAO THONG")
print("=" * 60)

# ======================================
# 2. THONG TIN TONG QUAN
# ======================================

print("\n1. Kich thuoc bo du lieu")

print("Train:", train.shape)
print("Test:", test.shape)

print("\n2. Nam dong du lieu dau tien")
print(train.head())

print("\n3. Danh sach cac thuoc tinh")

for i, col in enumerate(train.columns, start=1):
    print(f"{i}. {col}")

print("\n4. Kieu du lieu")
train.info()

# ======================================
# 3. KIEM TRA DU LIEU THIEU
# ======================================

missing = train.isnull().sum()

missing = missing[missing > 0].sort_values(
    ascending=False
)

print("\n5. Du lieu bi thieu")
print(missing)

# ======================================
# 4. KIEM TRA DU LIEU TRUNG LAP
# ======================================

duplicates = train.drop(
    columns=["Num"],
    errors="ignore"
).duplicated().sum()

print("\n6. So dong trung lap:", duplicates)

# ======================================
# 5. PHAN BO NHAN PHAN LOP
# ======================================

target = "Accident_severity"

distribution = train[target].value_counts()

percentage = train[target].value_counts(
    normalize=True
) * 100

print("\n7. Phan bo muc do tai nan")
print(distribution)

print("\n8. Ty le phan tram")
print(percentage.round(2))

# ======================================
# 6. BIEU DO PHAN BO CAC LOP
# ======================================

plt.figure(figsize=(10, 6))

ax = sns.countplot(
    data=train,
    x=target,
    order=distribution.index,
    color="steelblue"
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Accident Severity Distribution")
plt.xlabel("Accident Severity")
plt.ylabel("Number of Accidents")
plt.tight_layout()

plt.savefig(
    "results/class_distribution.png",
    dpi=300
)

plt.close()

# ======================================
# 7. BIEU DO DU LIEU THIEU
# ======================================

plt.figure(figsize=(12, 8))

missing.sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.title("Missing Values by Attribute")
plt.xlabel("Number of Missing Values")
plt.ylabel("Attributes")
plt.tight_layout()

plt.savefig(
    "results/missing_values.png",
    dpi=300
)

plt.close()

# ======================================
# 8. PHAN TICH DIEU KIEN ANH SANG
# ======================================

plt.figure(figsize=(12, 6))

sns.countplot(
    data=train,
    x="Light_conditions",
    hue=target
)

plt.title("Accident Severity by Light Conditions")
plt.xlabel("Light Conditions")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    "results/light_conditions.png",
    dpi=300
)

plt.close()

# ======================================
# 9. PHAN TICH DIEU KIEN THOI TIET
# ======================================

plt.figure(figsize=(12, 6))

sns.countplot(
    data=train,
    x="Weather_conditions",
    hue=target
)

plt.title("Accident Severity by Weather Conditions")
plt.xlabel("Weather Conditions")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "results/weather_conditions.png",
    dpi=300
)

plt.close()

# ======================================
# 10. XUAT BANG THONG KE
# ======================================

summary = pd.DataFrame({
    "Data_type": train.dtypes.astype(str),
    "Missing_count": train.isnull().sum(),
    "Missing_percent": train.isnull().mean() * 100,
    "Unique_values": train.nunique()
})

summary.to_csv(
    "results/data_summary.csv",
    encoding="utf-8-sig"
)

class_summary = pd.DataFrame({
    "Count": distribution,
    "Percentage": percentage.round(2)
})

class_summary.to_csv(
    "results/class_summary.csv",
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("HOAN THANH PHAN TICH DU LIEU!")
print("Ket qua da duoc luu trong thu muc results.")
print("=" * 60)
