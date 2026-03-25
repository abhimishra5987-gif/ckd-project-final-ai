import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import confusion_matrix
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


# -------------------------------
# Load Model and Preprocessing
# -------------------------------

@st.cache_resource
def load_files():
    model = joblib.load("ckd_rf_model.pkl")
    num_imputer = joblib.load("num_imputer.pkl")
    cat_imputer = joblib.load("cat_imputer.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    model_columns = joblib.load("model_columns.pkl")
    return model, num_imputer, cat_imputer, label_encoders, model_columns

model, num_imputer, cat_imputer, label_encoders, model_columns = load_files()


# -------------------------------
# Load Dataset for Explainability
# -------------------------------

data = pd.read_csv("ckd.csv")

if "id" in data.columns:
    data = data.drop("id", axis=1)

X = data.drop("classification", axis=1)
y = data["classification"]

# Encode dataset for model usage
# Encode dataset for model usage safely
for col, le in label_encoders.items():
    if col in X.columns:

        # fill missing values
        X[col] = X[col].fillna("missing")

        # convert to string
        X[col] = X[col].astype(str).str.strip()

        # replace unknown values with first class
        X[col] = X[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])

        # label encode
        X[col] = le.transform(X[col])


# -------------------------------
# Streamlit Title
# -------------------------------

st.title("Chronic Kidney Disease Prediction System")

st.write("Machine Learning based CKD Prediction with Explainable AI")

# -------------------------------
# User Input
# -------------------------------

st.sidebar.header("Patient Medical Details")

input_data = {}

for col in model_columns:

    # categorical features
    if col in label_encoders:
        options = list(label_encoders[col].classes_)
        input_data[col] = st.sidebar.selectbox(f"Select {col}", options)

    # numerical features
    else:
        input_data[col] = st.sidebar.number_input(f"Enter {col}", value=0.0)

input_df = pd.DataFrame([input_data])


# -------------------------------
# Preprocessing
# -------------------------------

# -------------------------------
# Preprocessing
# -------------------------------

# label encoding
for col, le in label_encoders.items():
    if col in input_df.columns:
        input_df[col] = le.transform(input_df[col].astype(str))

# numerical columns
num_cols = num_imputer.feature_names_in_

# categorical columns
cat_cols = cat_imputer.feature_names_in_

# apply imputers
input_df[num_cols] = num_imputer.transform(input_df[num_cols])
input_df[cat_cols] = cat_imputer.transform(input_df[cat_cols])


# -------------------------------
# Prediction
# -------------------------------

# -------------------------------
# Prediction
# -------------------------------

result = ""

if st.button("Predict CKD"):

    prediction = model.predict(input_df)

    if prediction[0] == 1:
        result = "CKD Detected"
        st.error(result)
    else:
        result = "No CKD Detected"
        st.success(result)


    # -------------------------------
    # Feature Importance
    # -------------------------------

    st.subheader("Feature Importance")

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": model_columns,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    st.bar_chart(importance_df.set_index("Feature"))


    # -------------------------------
    # SHAP Explanation
    # -------------------------------

    st.subheader("SHAP Model Explanation")

    explainer = shap.TreeExplainer(model)

    sample_data = X.sample(50)

    shap_values = explainer.shap_values(sample_data)

    fig = plt.figure()

    shap.summary_plot(shap_values, sample_data, show=False)

    st.pyplot(plt.gcf())


    # -------------------------------
    # PDP Plot
    # -------------------------------

    st.subheader("Partial Dependence Plot")

    feature = st.selectbox("Select Feature", model_columns)

    fig, ax = plt.subplots()

    PartialDependenceDisplay.from_estimator(
        model,
        X,
        [feature],
        ax=ax
    )

    st.pyplot(fig)


    # -------------------------------
    # ICE Plot
    # -------------------------------

    st.subheader("ICE Plot")

    feature2 = st.selectbox("Select Feature for ICE", model_columns)

    fig, ax = plt.subplots()

    PartialDependenceDisplay.from_estimator(
        model,
        X,
        [feature2],
        kind="individual",
        ax=ax
    )

    st.pyplot(fig)

# -------------------------------
# Feature Importance
# -------------------------------

st.subheader("Feature Importance")

importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": model_columns,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

st.bar_chart(importance_df.set_index("Feature"))


# -------------------------------
# SHAP Explanation
# -------------------------------

st.subheader("SHAP Model Explanation")

explainer = shap.TreeExplainer(model)

sample_data = X.sample(100)

shap_values = explainer.shap_values(sample_data)

fig = plt.figure()

shap.summary_plot(shap_values, sample_data, show=False)
st.pyplot(plt.gcf())


# -------------------------------
# PDP Plot
# -------------------------------
st.subheader("Partial Dependence Plot")

feature = st.selectbox("Select Feature", model_columns)

fig, ax = plt.subplots()

PartialDependenceDisplay.from_estimator(
    model,
    X,
    [feature],
    ax=ax
)

st.pyplot(fig)



# -------------------------------
# ICE Plot
# -------------------------------

st.subheader("ICE Plot")

feature2 = st.selectbox("Select Feature for ICE", model_columns)

fig, ax = plt.subplots()

PartialDependenceDisplay.from_estimator(
    model,
    X,
    [feature2],
    kind="individual",
    ax=ax
)

st.pyplot(fig)


# -------------------------------
# Confusion Matrix
# -------------------------------

st.subheader("Confusion Matrix")

y_pred = model.predict(X)

y = y.str.strip()
y = y.map({'ckd':1, 'notckd':0})

cm = confusion_matrix(y, y_pred)
print(cm)

fig, ax = plt.subplots()

sns.heatmap(cm, annot=True, fmt="d")

plt.xlabel("Predicted")
plt.ylabel("Actual")

st.pyplot(fig)


# -------------------------------
# PDF Report
# -------------------------------

def generate_pdf(result):

    buffer = io.BytesIO()

    c = canvas.Canvas(buffer, pagesize=letter)

    c.drawString(100, 750, "CKD Prediction Report")

    c.drawString(100, 720, f"Prediction Result: {result}")

    c.save()

    buffer.seek(0)

    return buffer


if st.button("Download Prediction Report"):

    pdf = generate_pdf(result)

    st.download_button(
        label="Download PDF",
        data=pdf,
        file_name="ckd_prediction_report.pdf",
        mime="application/pdf"
    )



    