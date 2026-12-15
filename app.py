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
    st.header("1. Data Overview")

    # ---- Dataset & problem ----
    st.subheader("Dataset and problem")
    st.markdown("""
**Dataset:** NBA Shot Logs – 2014-15 regular season  
**Source:** [Kaggle – dansbecker/nba-shot-logs](https://www.kaggle.com/datasets/dansbecker/nba-shot-logs)
(also available on [OpenML, ID 42806](https://www.openml.org/d/42806))  
**Origin:** collected by the NBA's SportVU player-tracking cameras.

**Question:** *Given the situation at the moment a shot is taken, will the shot go in?*

**Why does it matter today?** Modern NBA teams judge decisions by *shot quality*, not only by
whether a single shot went in. A model that estimates the chance of a make from distance,
defender distance, dribbles and time pressure can help **coaches** design better plays,
**analysts** evaluate shot selection, and **players** understand which shots are worth taking.
""")

    # ---- What is a row, target, predictors ----
    st.subheader("Rows, target and predictive variables")
    st.markdown("""
- **Each row = one field-goal attempt** (one shot) by an NBA player.  
- **Target:** `FGM` – Field Goal Made (**1 = made, 0 = missed**).  
- **Predictive variables (10):** information that is known **at the moment the shot is taken**.
""")

    feature_info = pd.DataFrame({
        "Variable": FEATURES,
        "Type": ["categorical (H/A)", "numeric", "numeric", "numeric (seconds)", "numeric (seconds)",
                 "numeric", "numeric (seconds)", "numeric (feet)", "categorical (2 / 3)", "numeric (feet)"],
        "Description": [
            "Home (H) or away (A) game for the shooter",
            "Shooter's n-th shot in this game",
            "Period of the game (1-4, 5+ = overtime)",
            "Seconds left in the period (converted from GAME_CLOCK mm:ss)",
            "Seconds left on the 24-second shot clock",
            "Number of dribbles before the shot",
            "Seconds the shooter held the ball before shooting",
            "Distance from the basket",
            "2-point or 3-point attempt",
            "Distance to the closest defender",
        ],
    })
    st.dataframe(feature_info, hide_index=True, use_container_width=True)

    st.markdown("**Columns removed from the model and why:**")
    dropped_info = pd.DataFrame({
        "Column": ["SHOT_RESULT", "PTS", "W", "FINAL_MARGIN",
                   "GAME_ID, MATCHUP", "player_name, player_id, CLOSEST_DEFENDER, CLOSEST_DEFENDER_PLAYER_ID",
                   "GAME_CLOCK"],
        "Reason": ["Same information as the target (made/missed) → leakage",
                   "Derived from the target (0 if missed) → leakage",
                   "Game result, known only after the game → leakage",
                   "Final score difference, known only after the game → leakage",
                   "Game identifiers, no predictive meaning",
                   "Names / IDs of real people: no numeric meaning, too many categories, privacy",
                   "Replaced by GAME_CLOCK_SEC (numeric version)"],
    })
    st.dataframe(dropped_info, hide_index=True, use_container_width=True)

    # ---- Raw data ----
    st.subheader("Raw data preview")
    st.write(f"Shape of the original dataset: **{raw.shape[0]:,} rows × {raw.shape[1]} columns**")
    st.dataframe(raw.head(20), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Data types**")
        st.dataframe(raw.dtypes.astype(str).rename("dtype"), use_container_width=True)
    with col_b:
        st.markdown("**Summary statistics (numeric columns)**")
        st.dataframe(raw.describe().T.round(2), use_container_width=True)

    # ---- Model data ----
    st.subheader("Data used for modelling")
    st.info(f"""
After cleaning (see Tab 3) we work with a **random sample of {SAMPLE_SIZE:,} shots**
(`random_state={RANDOM_STATE}`) so that the app stays fast on the free Streamlit Cloud server.
Because the sample is random and large, it keeps the same patterns as the full data.
""")
    st.dataframe(df.head(10), use_container_width=True)

    # ---- Class distribution ----
    st.subheader("Class distribution of the target")
    counts = df[TARGET].value_counts().sort_index()   # index 0 = missed, 1 = made

    col_c, col_d = st.columns([1, 1])
    with col_c:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(["Missed (0)", "Made (1)"], counts.values, color=["#d62728", "#2ca02c"])
        for i, v in enumerate(counts.values):
            ax.text(i, v, f"{v:,} ({v / counts.sum():.1%})", ha="center", va="bottom")
        ax.set_title("Number of missed vs. made shots (model sample)")
        ax.set_xlabel("Shot result")
        ax.set_ylabel("Number of shots")
        ax.set_ylim(0, counts.max() * 1.15)
        st.pyplot(fig)
    with col_d:
        st.markdown(f"""
- Missed shots: **{counts[0]:,}** ({counts[0] / counts.sum():.1%})  
- Made shots: **{counts[1]:,}** ({counts[1] / counts.sum():.1%})

The classes are **fairly balanced** (roughly 55 / 45), so accuracy is a meaningful
measure for this problem and no re-balancing technique is needed.
""")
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