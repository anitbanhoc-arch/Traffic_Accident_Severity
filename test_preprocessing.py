
import os
import pandas as pd

from sklearn.model_selection import train_test_split

from preprocessing import (
    clean_data,
    prepare_features,
    create_preprocessor,
    TARGET
)

os.makedirs("results", exist_ok=True)

# 1. Doc du lieu
df = pd.read_csv("data/train.csv")

print("=" * 60)
print("KIEM TRA TIEN XU LY DU LIEU")
print("=" * 60)

print("\nKich thuoc du lieu ban dau:")
print(df.shape)

# 2. Lam sach du lieu
df_clean = clean_data(df)

df_clean = df_clean.dropna(
    subset=[TARGET]
)

# 3. Tach thuoc tinh va nhan
X = prepare_features(df_clean)
y = df_clean[TARGET]

print("\nKich thuoc du lieu dau vao:")
print(X.shape)

print("\nDanh sach thuoc tinh duoc su dung:")

for i, col in enumerate(X.columns, start=1):
    print(f"{i}. {col}")

# 4. Chia du lieu phan tang
X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
)

print("\nKich thuoc tap huan luyen:")
print(X_train.shape)

print("\nKich thuoc tap kiem thu:")
print(X_test.shape)

# 5. Kiem tra bo tien xu ly
preprocessor = create_preprocessor(X_train)

X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)

print("\nKich thuoc sau One-Hot Encoding:")

print("Train:", X_train_processed.shape)
print("Test:", X_test_processed.shape)

# 6. Kiem tra phan bo cac lop
print("\nPhan bo nhan tap huan luyen:")
print(y_train.value_counts())

print("\nPhan bo nhan tap kiem thu:")
print(y_test.value_counts())

# 7. Luu du lieu da lam sach
df_clean.to_csv(
    "results/cleaned_data.csv",
    index=False,
    encoding="utf-8-sig"
)

# 8. Luu danh sach dac trung sau ma hoa
feature_names = preprocessor.get_feature_names_out()

pd.DataFrame({
    "Feature": feature_names
}).to_csv(
    "results/encoded_features.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("TIEN XU LY DU LIEU THANH CONG!")
print("=" * 60)
