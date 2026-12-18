
import os
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from preprocessing import (
    clean_data,
    prepare_features,
    create_preprocessor,
    TARGET
)

# Tao thu muc luu ket qua
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ======================================
# 1. DOC VA LAM SACH DU LIEU
# ======================================

print("=" * 60)
print("HUAN LUYEN MO HINH CAY QUYET DINH")
print("=" * 60)

df = pd.read_csv("data/train.csv")

df = clean_data(df)

df = df.dropna(subset=[TARGET])

X = prepare_features(df)
y = df[TARGET]

print("\nKich thuoc du lieu:", X.shape)

# ======================================
# 2. CHIA DU LIEU PHAN TANG
# ======================================

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
)

print("\nTap huan luyen:", X_train.shape)
print("Tap kiem thu:", X_test.shape)

print("\nPhan bo lop huan luyen:")
print(y_train.value_counts())

print("\nPhan bo lop kiem thu:")
print(y_test.value_counts())

# Thu tu cac nhan
labels = sorted(y.unique())

# ======================================
# 3. HAM XAY DUNG MO HINH
# ======================================

def build_model(class_weight=None):

    model = Pipeline([

        (
            "preprocessor",
            create_preprocessor(X_train)
        ),

        (
            "classifier",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=6,
                min_samples_leaf=10,
                class_weight=class_weight,
                random_state=42
            )
        )

    ])

    return model


# ======================================
# 4. HAM DANH GIA MO HINH
# ======================================

results = []


def evaluate_model(model, name, duration):

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision Macro: {precision:.4f}")
    print(f"Recall Macro: {recall:.4f}")
    print(f"F1 Macro: {f1:.4f}")
    print(f"Time: {duration:.2f} seconds")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )

    # Luu bang ket qua chi tiet
    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    report_df.to_csv(
        f"results/{name}_report.csv",
        encoding="utf-8-sig"
    )

    # Luu ket qua tong hop
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision_macro": precision,
        "Recall_macro": recall,
        "F1_macro": f1,
        "Fatal_recall": report.get(
            "Fatal injury", {}
        ).get("recall", 0),
        "Time_seconds": duration
    })

    # Tao ma tran nham lan
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(name)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(
        f"results/{name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()


# ======================================
# 5. MO HINH 1: CAY QUYET DINH CO BAN
# ======================================

print("\nDang huan luyen mo hinh 1...")

model1 = build_model()

start = time.time()

model1.fit(X_train, y_train)

duration = time.time() - start

evaluate_model(
    model1,
    "Decision_Tree_Basic",
    duration
)


# ======================================
# 6. MO HINH 2: CAN BANG TRONG SO LOP
# ======================================

print("\nDang huan luyen mo hinh 2...")

model2 = build_model(
    class_weight="balanced"
)

start = time.time()

model2.fit(X_train, y_train)

duration = time.time() - start

evaluate_model(
    model2,
    "Decision_Tree_Balanced",
    duration
)


# ======================================
# 7. MO HINH 3: TOI UU THAM SO
# ======================================

print("\nDang toi uu mo hinh 3...")

param_grid = {

    "classifier__criterion": [
        "gini",
        "entropy"
    ],

    "classifier__max_depth": [
        4, 6, 8, 10
    ],

    "classifier__min_samples_split": [
        10, 20
    ],

    "classifier__min_samples_leaf": [
        5, 10, 20
    ],

    "classifier__class_weight": [
        None,
        "balanced"
    ]

}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=build_model(),
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

start = time.time()

grid_search.fit(X_train, y_train)

duration = time.time() - start

best_model = grid_search.best_estimator_

print("\nTham so tot nhat:")
print(grid_search.best_params_)

print("\nBest CV F1 Macro:")
print(grid_search.best_score_)

evaluate_model(
    best_model,
    "Decision_Tree_Optimized",
    duration
)

# Luu ket qua GridSearchCV
pd.DataFrame(
    grid_search.cv_results_
).to_csv(
    "results/grid_search_results.csv",
    index=False
)

with open(
    "results/best_parameters.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        str(grid_search.best_params_)
    )

    file.write(
        f"\nBest CV F1: {grid_search.best_score_}"
    )


# ======================================
# 8. SO SANH CAC MO HINH
# ======================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("BANG SO SANH CAC MO HINH")
print("=" * 60)

print(
    results_df.to_string(index=False)
)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

results_df.set_index("Model")[
    [
        "Accuracy",
        "Precision_macro",
        "Recall_macro",
        "F1_macro"
    ]
].plot(
    kind="bar",
    figsize=(13, 7)
)

plt.title("Decision Tree Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="best")
plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=300
)

plt.close()


# ======================================
# 9. TRUC QUAN HOA CAY QUYET DINH
# ======================================

classifier = best_model.named_steps[
    "classifier"
]

preprocessor = best_model.named_steps[
    "preprocessor"
]

feature_names = (
    preprocessor.get_feature_names_out()
)

print("\nDo sau cua cay:")
print(classifier.get_depth())

print("\nSo nut la:")
print(classifier.get_n_leaves())

plt.figure(figsize=(28, 15))

plot_tree(
    classifier,
    feature_names=feature_names,
    class_names=classifier.classes_,
    filled=True,
    rounded=True,
    fontsize=8,
    max_depth=3
)

plt.title("Optimized Decision Tree")

plt.savefig(
    "results/decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ======================================
# 10. XUAT CAC LUAT QUYET DINH
# ======================================

rules = export_text(
    classifier,
    feature_names=list(feature_names),
    max_depth=classifier.get_depth()
)

with open(
    "results/decision_rules.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(rules)


# ======================================
# 11. DO QUAN TRONG CUA DAC TRUNG
# ======================================

importance = pd.Series(
    classifier.feature_importances_,
    index=feature_names
).sort_values(
    ascending=False
)

importance.to_csv(
    "results/feature_importance.csv",
    encoding="utf-8-sig"
)

importance.head(15).sort_values().plot(
    kind="barh",
    figsize=(13, 8),
    color="steelblue"
)

plt.title("Top 15 Important Features")
plt.xlabel("Feature Importance")
plt.tight_layout()

plt.savefig(
    "results/feature_importance.png",
    dpi=300
)

plt.close()


# ======================================
# 12. LUU CAC MO HINH
# ======================================

joblib.dump(
    model1,
    "models/decision_tree_basic.pkl"
)

joblib.dump(
    model2,
    "models/decision_tree_balanced.pkl"
)

joblib.dump(
    best_model,
    "models/evaluated_model.pkl"
)

# Huan luyen lai tren toan bo train.csv
final_model = clone(best_model)

final_model.fit(X, y)

joblib.dump(
    final_model,
    "models/decision_tree.pkl"
)

print("\n" + "=" * 60)
print("HUAN LUYEN MO HINH THANH CONG!")
print("Da luu mo hinh trong thu muc models.")
print("Da luu ket qua trong thu muc results.")
print("=" * 60)
