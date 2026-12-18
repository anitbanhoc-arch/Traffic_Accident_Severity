
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# ======================================
# 1. KHAI BAO THUOC TINH MUC TIEU
# ======================================

TARGET = "Accident_severity"


# ======================================
# 2. CAC THUOC TINH CAN LOAI BO
# ======================================

DROP_COLUMNS = [
    "Num",
    "Time",
    "Number_of_casualties",
    "Casualty_severity",
    "Casualty_class",
    "Sex_of_casualty",
    "Age_band_of_casualty",
    "Work_of_casuality",
    "Fitness_of_casuality",
    "Cause_of_accident"
]


# ======================================
# 3. HAM LAM SACH DU LIEU
# ======================================

def clean_data(df):

    df = df.copy()

    # Loai bo khoang trang thua
    for col in df.select_dtypes(
        include=["object", "string", "category"]
    ).columns:

        df[col] = df[col].astype(object)

        df[col] = df[col].map(
            lambda x: x.strip()
            if isinstance(x, str)
            else x
        )

    # Chuan hoa cac gia tri bi thieu
    df = df.replace(
        ["na", "NA", "N/A", "?", ""],
        np.nan
    )

    # Chuyen doi thoi gian thanh gio
    if "Time" in df.columns:

        df["Hour"] = pd.to_datetime(
            df["Time"],
            format="%H:%M:%S",
            errors="coerce"
        ).dt.hour

    # Kiem tra du lieu so
    col = "Number_of_vehicles_involved"

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        # So phuong tien phai la so nguyen duong
        invalid = (
            (df[col] <= 0) |
            (df[col] % 1 != 0)
        )

        df.loc[invalid, col] = np.nan

    return df


# ======================================
# 4. HAM CHUAN BI THUOC TINH DAU VAO
# ======================================

def prepare_features(df):

    df = clean_data(df)

    X = df.drop(
        columns=DROP_COLUMNS + [TARGET],
        errors="ignore"
    )

    return X


# ======================================
# 5. XAY DUNG BO TIEN XU LY
# ======================================

def create_preprocessor(X):

    # Xac dinh cac cot dinh tinh
    categorical_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    # Xac dinh cac cot dinh luong
    numerical_cols = X.select_dtypes(
        include="number"
    ).columns.tolist()

    # Xu ly du lieu dinh tinh
    categorical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )

    ])

    # Xu ly du lieu dinh luong
    numerical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )

    ])

    # Ket hop cac buoc tien xu ly
    preprocessor = ColumnTransformer([

        (
            "categorical",
            categorical_pipeline,
            categorical_cols
        ),

        (
            "numerical",
            numerical_pipeline,
            numerical_cols
        )

    ])

    return preprocessor
