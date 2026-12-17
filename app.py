import pickle
import pandas as pd
import streamlit as st

st.title("Student Punctuality Prediction (class project)")

df = pd.read_csv("data/responses.csv")
st.header("Dataset graphs")
st.write(f"{df.shape[0]} people, {df.shape[1]} columns")

st.subheader("Punctuality answers")
st.bar_chart(df["Punctuality"].value_counts())

if "Age" in df:
    st.subheader("Age")
    st.bar_chart(df["Age"].value_counts().sort_index())

st.subheader("Columns with the most missing values")
st.bar_chart(df.isna().sum().sort_values(ascending=False).head(15))

st.header("Prediction")
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

file = st.file_uploader("Upload student data (CSV)", type="csv")

if file:
    data = pd.read_csv(file)
    out = pd.DataFrame({"prediction": model.predict(data)})
    out["prediction"] = out["prediction"].map({0: "Not often late", 1: "Often late"})

    result = data.copy()
    result["prediction"] = out["prediction"].values
    st.dataframe(result)

    st.subheader("Prediction summary")
    st.bar_chart(out["prediction"].value_counts())
    