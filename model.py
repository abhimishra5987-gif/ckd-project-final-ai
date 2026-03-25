


import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import joblib


from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("ckd.csv", engine="python", encoding="latin1", on_bad_lines="skip")

if "id" in df.columns:
    df.drop("id", axis=1, inplace=True)


# ----------------------------
# Fix Target Column
# ----------------------------
df["classification"] = (
    df["classification"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", "", regex=True)
)

df["classification"] = df["classification"].replace({
    "ckd": 1,
    "notckd": 0,
    "1": 1,
    "0": 0
})

df["classification"] = pd.to_numeric(df["classification"], errors="coerce")
df = df.dropna(subset=["classification"])
df["classification"] = df["classification"].astype(int)


# ----------------------------
# Separate Features & Target
# ----------------------------
X = df.drop("classification", axis=1)
y = df["classification"]


# ----------------------------
# Handle Missing Values
# ----------------------------
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

num_imputer = SimpleImputer(strategy="mean")
X[num_cols] = num_imputer.fit_transform(X[num_cols])

cat_imputer = SimpleImputer(strategy="most_frequent")
X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])


# ----------------------------
# Encode Categorical Columns
# ----------------------------
# ----------------------------
# Encode Categorical Columns
# ----------------------------

label_encoders = {}

for col in cat_cols:

    le = LabelEncoder()

    X[col] = (
        X[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    X[col] = le.fit_transform(X[col])

    label_encoders[col] = le

# ----------------------------
# Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


# ----------------------------
# Train Random Forest Model
# ----------------------------
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)



# ----------------------------
# SHAP Explainability
# ----------------------------
# ----------------------------
# SHAP Explainability
# ----------------------------
print("\nGenerating SHAP Feature Importance Plot...")

sample_data = X_test.sample(min(100, len(X_test)))

explainer = shap.TreeExplainer(rf_model)

shap_values = explainer.shap_values(sample_data)

plt.figure()
shap.summary_plot(shap_values, sample_data, show=False)
plt.savefig("shap_summary_plot.png")
plt.close()

# ----------------------------
# Train AdaBoost Model
# ----------------------------
ab_model = AdaBoostClassifier(n_estimators=200, random_state=42)
ab_model.fit(X_train, y_train)

ab_pred = ab_model.predict(X_test)
ab_acc = accuracy_score(y_test, ab_pred)


# ----------------------------
# Cross Validation
# ----------------------------
rf_cv_score = cross_val_score(rf_model, X, y, cv=5).mean()
ab_cv_score = cross_val_score(ab_model, X, y, cv=5).mean()


# ----------------------------
# Results
# ----------------------------
print("\n================ RANDOM FOREST RESULTS ================\n")
print(f"Accuracy: {rf_acc*100:.2f}%")
print(f"Cross Validation Score: {rf_cv_score*100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("\nClassification Report:\n", classification_report(y_test, rf_pred))

print("\n================ ADABOOST RESULTS ================\n")
print(f"Accuracy: {ab_acc*100:.2f}%")
print(f"Cross Validation Score: {ab_cv_score*100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, ab_pred))
print("\nClassification Report:\n", classification_report(y_test, ab_pred))


# ----------------------------
# Save Models
# ----------------------------
joblib.dump(rf_model, "ckd_rf_model.pkl")
joblib.dump(ab_model, "ckd_ab_model.pkl")

joblib.dump(num_imputer, "num_imputer.pkl")
joblib.dump(cat_imputer, "cat_imputer.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

model_columns = X.columns
joblib.dump(model_columns, "model_columns.pkl")


# ----------------------------
# Save Test Data
# ----------------------------
test_data = X_test.copy()
test_data.to_csv("test_ckd.csv", index=False)

print("\n✅ Models and preprocessors saved successfully!")




