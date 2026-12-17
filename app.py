import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="Student Punctuality Prediction", layout="wide")

st.title("Student Punctuality Prediction (class project)")
st.write(
    "This interactive Streamlit app explores the **Young People Survey (`responses.csv`)** dataset "
    "and trains a machine learning model to predict respondent punctuality habits."
)

# File upload or default local file
uploaded_file = st.sidebar.file_uploader("Upload responses.csv", type=["csv"])

@st.cache_data
def load_data(file_or_path):
    return pd.read_csv(file_or_path)

df = None
if uploaded_file is not None:
    df = load_data(uploaded_file)
elif os.path.exists("responses.csv"):
    df = load_data("responses.csv")

if df is None:
    st.info("Please upload `responses.csv` in the sidebar (or place it in the same folder as `app.py`) to begin.")
    st.stop()

# -------------------------------------------------
# 1. Dataset Graphs & Overview
# -------------------------------------------------
st.header("Dataset graphs")
st.write(f"**{df.shape[0]} people, {df.shape[1]} columns**")

with st.expander("Preview raw dataset (`responses.csv`)"):
    st.dataframe(df.head(10))

# Punctuality answers
if "Punctuality" in df.columns:
    st.subheader("Punctuality answers")
    punct_counts = df["Punctuality"].value_counts()
    st.bar_chart(punct_counts)
else:
    st.warning("Column 'Punctuality' not found in the uploaded dataset.")

# Age distribution
if "Age" in df.columns:
    st.subheader("Age")
    age_counts = df["Age"].dropna().value_counts().sort_index()
    st.bar_chart(age_counts)

# Columns with the most missing values
st.subheader("Columns with the most missing values")
missing_counts = df.isnull().sum()
top_missing = missing_counts[missing_counts > 0].sort_values(ascending=False).head(15)
if not top_missing.empty:
    st.bar_chart(top_missing)
else:
    st.write("No missing values found in the dataset.")

# -------------------------------------------------
# 2. Machine Learning Prediction
# -------------------------------------------------
st.header("Prediction summary")

if "Punctuality" in df.columns:
    # Drop rows where target is missing
    model_df = df.dropna(subset=["Punctuality"]).copy()
    X = model_df.drop(columns=["Punctuality"])
    y = model_df["Punctuality"]

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Sidebar hyperparameters
    st.sidebar.header("Model Settings")
    test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20, 5) / 100.0
    max_depth = st.sidebar.slider("Decision Tree max_depth", 2, 20, 5, 1)

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])

    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(max_depth=max_depth, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.metric("Model Accuracy (Test Set)", f"{acc * 100:.2f}%")

    # Prediction distribution chart
    pred_counts = pd.Series(y_pred).value_counts()
    st.bar_chart(pred_counts)

    with st.expander("View Classification Report"):
        st.text(classification_report(y_test, y_pred))
