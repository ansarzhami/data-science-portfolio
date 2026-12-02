"""Homework 2 - Logistic Regression on Real Data.

Put 'default of credit card clients.csv' in the same directory as this script.
Install dependencies: pip install pandas numpy scikit-learn matplotlib
Run: python HW2_Surname_Name.py

Creates a HW2_results folder with metrics and charts for the report.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 1. Read the CSV
DATA_FILE = Path(__file__).resolve().parent / "default of credit card clients.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "HW2_results"
OUTPUT_DIR.mkdir(exist_ok=True)


def clean_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def load_data(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find: {path}\n"
            "Put 'default of credit card clients.csv' next to this .py file, "
            "or change DATA_FILE to the correct path."
        )

    # The original UCI export sometimes has two header rows.
    target_names = {"defaultpaymentnextmonth", "default", "y", "target"}
    for header_row in (0, 1):
        df = pd.read_csv(path, header=header_row, encoding="utf-8-sig")
        df.columns = [str(c).strip() for c in df.columns]
        target_col = next((c for c in df.columns if clean_name(c) in target_names), None)
        if target_col is None:
            continue
        y_numeric = pd.to_numeric(df[target_col], errors="coerce")
        # A text first value means that the real column names may be on row 2.
        if len(y_numeric) == 0 or pd.isna(y_numeric.iloc[0]):
            continue
        if not y_numeric.notna().all() or not set(y_numeric.unique()).issubset({0, 1}):
            continue
        df[target_col] = y_numeric.astype(int)
        return df, target_col

    raise ValueError(
        "Target column was not found. Expected a binary 0/1 column such as "
        "'default.payment.next.month', 'default payment next month', or 'Y'.\n"
        "Check df.head() and df.columns in your downloaded file."
    )


df, target_column = load_data(DATA_FILE)
print("Dataset shape:", df.shape)
print("\nFirst five rows:\n", df.head().to_string(index=False))
print("\nTarget column:", target_column)
print("\nTarget distribution:\n", df[target_column].value_counts().sort_index().to_string())
print("\nMissing values:", int(df.isna().sum().sum()))

# 2. Define features X and target y. ID is only an identifier; never use it.
drop_columns = [
    c for c in df.columns
    if c == target_column or clean_name(c) == "id" or c.lower().startswith("unnamed")
]
X = df.drop(columns=drop_columns).copy()
X = X.apply(pd.to_numeric, errors="coerce")
X = X.dropna(axis=1, how="all")
y = df[target_column]

if X.empty:
    raise ValueError("No numeric input features found in the CSV.")
if y.nunique() != 2:
    raise ValueError("The target must have two classes: 0 and 1.")

# 3. Split into training (80%) and testing (20%); preserve class balance.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTraining samples: {len(X_train)}; testing samples: {len(X_test)}")

# 4. Prepare numeric and categorical inputs without data leakage.
categorical = [c for c in X.columns if clean_name(c) in {"sex", "education", "marriage"}]
numeric = [c for c in X.columns if c not in categorical]
transformers = []
if numeric:
    transformers.append(("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), numeric))
if categorical:
    transformers.append(("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ]), categorical))
preprocessor = ColumnTransformer(transformers)

# 5. Train the Logistic Regression model.
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
])
model.fit(X_train, y_train)

# 6. Predict probabilities and classes for the held-out test set.
probabilities = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, probabilities)


def measure(y_true, y_pred, name):
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }


pred_05 = (probabilities >= 0.50).astype(int)
pred_03 = (probabilities >= 0.30).astype(int)
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

metrics = pd.DataFrame([
    measure(y_test, baseline_pred, "Always predict majority class"),
    measure(y_test, pred_05, "Logistic Regression (threshold 0.50)"),
    measure(y_test, pred_03, "Logistic Regression (threshold 0.30)"),
])
metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

print("\nMODEL RESULTS (test set):\n", metrics.round(4).to_string(index=False))
print(f"\nROC AUC (Logistic Regression): {roc_auc:.4f}")
print("\nConfusion matrix (threshold 0.50):\n", confusion_matrix(y_test, pred_05))
print("\nClassification report (threshold 0.50):\n")
print(classification_report(y_test, pred_05, zero_division=0))

# 7. Save figures for the PDF report.
ConfusionMatrixDisplay.from_predictions(
    y_test, pred_05, display_labels=["No default (0)", "Default (1)"],
    cmap="Blues", values_format="d"
)
plt.title("Logistic Regression - Confusion Matrix (threshold 0.50)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
plt.close()

RocCurveDisplay.from_predictions(y_test, probabilities, name=f"Logistic Regression (AUC={roc_auc:.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray", label="Random classifier")
plt.legend()
plt.title("Credit default: sensitivity vs. false positives")
plt.xlabel("False positive rate (proportion)")
plt.ylabel("True positive rate (proportion)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=160)
plt.close()

# 8. Model coefficients (odds ratios describe association, not causation).
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
coefficients = model.named_steps["classifier"].coef_[0]
coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
    "odds_ratio": np.exp(np.clip(coefficients, -20, 20)),
}).sort_values("coefficient", ascending=False)
coef_df.to_csv(OUTPUT_DIR / "coefficients.csv", index=False)

print("\nTop coefficients (positive association with default):\n")
print(coef_df.head(8).round(3).to_string(index=False))
print("\nTop coefficients (negative association with default):\n")
print(coef_df.tail(8).round(3).to_string(index=False))

with open(OUTPUT_DIR / "summary.txt", "w", encoding="utf-8") as out:
    out.write("Homework 2 - Logistic Regression on Credit Card Default\n")
    out.write(f"Dataset: {DATA_FILE.name}\n")
    out.write(f"Observations: {len(df)}; input features: {len(X.columns)}\n")
    out.write(f"Target: {target_column}; 0 = no default, 1 = default\n")
    out.write(f"Train/test split: 80%/20%, stratified, random_state=42\n")
    out.write(f"Test ROC AUC: {roc_auc:.4f}\n\n")
    out.write(metrics.round(4).to_string(index=False) + "\n\n")
    out.write("Confusion matrix at threshold 0.50, rows=actual and columns=predicted:\n")
    out.write(str(confusion_matrix(y_test, pred_05)) + "\n")
    out.write("Lowering the threshold may increase recall but also false positives.\n")
    out.write("Associations in this model should not be interpreted as causal effects.\n")
    out.write("Dataset reference: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients\n")

print(f"\nDone! Results and charts are saved in: {OUTPUT_DIR}")
