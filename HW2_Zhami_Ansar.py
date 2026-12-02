# %% Imports
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Source: https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5
# Downloaded: 24.11.2026 (file Food_Inspections_20261124.csv)

# %% 1. Describe the data
# Each row is one food inspection of one business in Chicago.
# "Violations" is not loaded: it explains the result, so it would be data leakage.
columns = ["Inspection ID", "License #", "Facility Type", "Risk", "Inspection Date",
           "Inspection Type", "Results", "Latitude", "Longitude"]
folder = Path(__file__).parent if "__file__" in globals() else Path(".")  # the CSV must be in the same folder
raw = pd.read_csv(folder / "Food_Inspections_20261124.csv", usecols=columns, decimal=",")  # coordinates use a decimal comma

# Keep real decisions of the inspector. Target: Fail = 1, Pass and Pass w/ Conditions = 0.
df = raw[raw["Results"].isin(["Pass", "Pass w/ Conditions", "Fail"])].copy()
df["fail"] = (df["Results"] == "Fail").astype(int)
print("All records:", len(raw), "| Records in this study:", len(df))
print("Class counts (0 = passed, 1 = failed):")
print(df["fail"].value_counts().sort_index())
print("Fails (%):", round(df["fail"].mean() * 100, 2))

# %% 2. Clean the data
df = df.drop_duplicates(subset="Inspection ID")
print("Missing values:")
print(df.isna().sum())
df = df.dropna(subset=["License #", "Risk", "Latitude", "Longitude"])
df = df[df["Risk"] != "All"]
print("Rows after cleaning:", len(df))

# Data types: date text -> date
df["Inspection Date"] = pd.to_datetime(df["Inspection Date"], format="%m/%d/%Y")

# Group rare categories into a few simple groups
inspection = df["Inspection Type"].fillna("").str.lower()
df["Inspect"] = "Other"
for word, name in [("license", "License"), ("complaint", "Complaint"),
                   ("canvass", "Canvass"), ("re-inspection", "Re-inspection")]:
    df.loc[inspection.str.contains(word), "Inspect"] = name  # a later line overwrites the earlier one

df["Facility"] = df["Facility Type"].fillna("Other")
df.loc[~df["Facility"].isin(["Restaurant", "Grocery Store", "School", "Bakery"]), "Facility"] = "Other"

# History of the same license: only EARLIER inspections (the current result is not included)
df = df.sort_values(["License #", "Inspection Date", "Inspection ID"])
by_license = df.groupby("License #")
df["prev_inspections"] = by_license.cumcount()
df["prev_fails"] = by_license["fail"].cumsum() - df["fail"]

# Dummy variables (the first category of each feature is dropped as the base)
dummies = pd.get_dummies(df[["Risk", "Facility", "Inspect"]], drop_first=True, dtype=int)
numeric = ["Latitude", "Longitude", "prev_inspections", "prev_fails"]
X = pd.concat([df[numeric], dummies], axis=1)
y = df["fail"]
print("Features:", X.shape[1], list(X.columns))

# %% 3. Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

# Scale the numeric features only (fit on train only)
scaler = StandardScaler()
X_train_s, X_test_s = X_train.copy(), X_test.copy()
X_train_s[numeric] = scaler.fit_transform(X_train[numeric])
X_test_s[numeric] = scaler.transform(X_test[numeric])

# %% 4. Select two features and fit the simple model
# Correlation of every feature with fail, training set only
correlations = X_train_s.corrwith(y_train)
print("Correlation with fail:")
print(correlations.sort_values(key=abs, ascending=False).round(4))

# Figure: share of fails for each inspection type
(df.groupby("Inspect")["fail"].mean().sort_values() * 100).plot(kind="barh", color="gray", figsize=(4.5, 2.2))
plt.xlabel("Failed inspections (%)")
plt.ylabel("Inspection type")
plt.tight_layout()
plt.savefig("HW2_fail_rate.png", dpi=200)
plt.close()

# The two features with the strongest correlation (absolute value) on the training set
simple_features = list(correlations.abs().sort_values(ascending=False).index[:2])
simple = LogisticRegression(C=1, max_iter=1000)
simple.fit(X_train_s[simple_features], y_train)
beta = pd.Series(simple.coef_[0], index=simple_features)
print("Simple model:")
print(pd.DataFrame({"coefficient": beta, "odds_ratio": np.exp(beta)}).round(4))

# %% 5. Full model: use every feature prepared in step 2
full = LogisticRegression(C=1, max_iter=1000)
full.fit(X_train_s, y_train)
full_beta = pd.Series(full.coef_[0], index=X_train_s.columns)
print("Full model coefficients and odds ratios:")
print(pd.DataFrame({"coefficient": full_beta, "odds_ratio": np.exp(full_beta)}).round(4))

probability = pd.Series(full.predict_proba(X_test_s)[:, 1], index=X_test.index)
prediction = (probability >= 0.5).astype(int)

# Five test rows: 3 that really passed and 2 that really failed
rows = list(y_test[y_test == 0].sample(3, random_state=42).index) + list(y_test[y_test == 1].sample(2, random_state=42).index)
examples = pd.DataFrame({"actual": y_test, "probability": probability, "predicted": prediction}).loc[rows]
print("Five test records:")
print(examples.round(4))

print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, prediction))  # Class order: 0 = passed, 1 = failed
print("Test accuracy:", round(accuracy_score(y_test, prediction), 5),
      "| Recall of fails:", round(recall_score(y_test, prediction), 5))
print("Always predicting pass would give:", round(1 - y_test.mean(), 5))

# %% 6. Compare three regularization strengths (C = 1 / lambda, small C = strong penalty)
results = []
for C in [0.01, 1, 100]:
    model = LogisticRegression(C=C, max_iter=1000)
    model.fit(X_train_s, y_train)
    predicted = model.predict(X_test_s)
    results.append({"C": C, "accuracy": accuracy_score(y_test, predicted),
                    "recall": recall_score(y_test, predicted),
                    "coef_size": np.linalg.norm(model.coef_[0])})
print(pd.DataFrame(results).set_index("C").round(6))

# All three C values give almost the same accuracy (less than 0.2 percentage points apart).
# C=0.01 has the smallest coefficients (the simplest model), so I choose it.
# With every C the model almost never predicts a fail (recall is close to 0),
# so it is not better than always predicting pass (accuracy about 0.787).
print("Choice: C=0.01.")
