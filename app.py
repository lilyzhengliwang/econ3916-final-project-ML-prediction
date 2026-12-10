import streamlit as st
import pandas as pd

st.set_page_config(page_title="Chicago Beach Bacteria Risk", layout="wide")
st.title("Chicago Beach Bacteria Risk")
st.markdown("Predicting, each morning, whether enterococci levels at a Chicago beach "
            "will exceed the 1,000 CCE swim-advisory threshold, before lab results are posted.")

@st.cache_data
def load_data():
    return pd.read_csv("beach_data.csv", parse_dates=["date"])

df = load_data()

st.subheader("How often each beach exceeds the advisory threshold (2017–2026)")
rates = (df.groupby("beach")["exceed"].mean() * 100).sort_values(ascending=False)
st.bar_chart(rates, y_label="% of beach-days over 1,000 CCE")
