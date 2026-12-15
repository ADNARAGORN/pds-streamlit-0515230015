import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="NBA Shot Prediction", page_icon="🏀", layout="wide")

# ---------------- Constants ----------------
TARGET = "FGM"
FEATURES = ["LOCATION", "SHOT_NUMBER", "PERIOD", "GAME_CLOCK_SEC", "SHOT_CLOCK",
            "DRIBBLES", "TOUCH_TIME", "SHOT_DIST", "PTS_TYPE", "CLOSE_DEF_DIST"]
SAMPLE_SIZE = 20000
RANDOM_STATE = 42


# ---------------- Data loading ----------------
@st.cache_data
def load_raw():
    return pd.read_csv("data/shot_logs.csv")


def clock_to_sec(t):
    # Convert "mm:ss" text to total seconds, e.g. "1:09" -> 69
    minutes, seconds = t.split(":")
    return int(minutes) * 60 + int(seconds)


@st.cache_data
def prepare_data():
    df = load_raw().copy()
    # 1) Negative TOUCH_TIME is a measurement error -> drop those rows
    df = df[df["TOUCH_TIME"] >= 0]
    # 2) GAME_CLOCK "mm:ss" -> seconds remaining in the period
    df["GAME_CLOCK_SEC"] = df["GAME_CLOCK"].apply(clock_to_sec)
    # 3) Shot clock is turned off in the last 24 s of a period
    #    -> fill those missing values with the remaining game clock (domain rule)
    mask = df["SHOT_CLOCK"].isna() & (df["GAME_CLOCK_SEC"] <= 24)
    df.loc[mask, "SHOT_CLOCK"] = df.loc[mask, "GAME_CLOCK_SEC"]
    # 4) Random sample to keep the app fast on Streamlit Cloud
    df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
    return df[FEATURES + [TARGET]].reset_index(drop=True)


raw = load_raw()
df = prepare_data()

# ---------------- Page ----------------
st.title("🏀 Will the Shot Go In? NBA Shot Outcome Prediction")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview", "2. Visualization", "3. Pre-processing",
    "4. Feature Importance", "5. Model", "6. Make a Prediction"
])

with tab1:
    st.write("Coming soon...")
    st.write("Raw data shape:", raw.shape, "| Model data shape:", df.shape)
with tab2:
    st.write("Coming soon...")
with tab3:
    st.write("Coming soon...")
with tab4:
    st.write("Coming soon...")
with tab5:
    st.write("Coming soon...")
with tab6:
    st.write("Coming soon...")

st.sidebar.header("📊 Model Performance")
st.sidebar.info("Model not trained yet.")