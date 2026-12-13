import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hip-Hop Analytics", page_icon="🎤", layout="wide")


@st.cache_data
def load_data():
    raw = pd.read_csv("data/dataset.csv")
    report = {"Raw rows": len(raw)}

    df = raw.drop(columns=["Unnamed: 0"], errors="ignore")

    # Rule 2: drop rows with no artist or track name
    before = len(df)
    df = df.dropna(subset=["artists", "track_name"])
    report["Rows missing artist/track name"] = before - len(df)

    # Rule 3: same song twice in the SAME genre = duplicate
    before = len(df)
    df = df.drop_duplicates(subset=["track_id", "track_genre"])
    report["Duplicate tracks within a genre"] = before - len(df)

    # Rule 4: zeros that really mean "unknown"
    report["Tempo = 0 set to missing"] = int((df["tempo"] == 0).sum())
    df["tempo"] = df["tempo"].replace(0, np.nan)
    df["time_signature"] = df["time_signature"].replace(0, np.nan)

    # Rule 5: helper columns
    df["duration_min"] = (df["duration_ms"] / 60000).round(2)
    df["main_artist"] = df["artists"].str.split(";").str[0]
    df["popularity_band"] = pd.cut(
        df["popularity"],
        bins=[-1, 20, 40, 60, 80, 100],
        labels=["0-20", "21-40", "41-60", "61-80", "81-100"],
    )

    report["Clean rows"] = len(df)
    return df, report


df, report = load_data()
hiphop = df[df["track_genre"] == "hip-hop"]

# ---------- Header ----------
st.title("🎤 Hip-Hop Analytics")
st.caption("What makes a hip-hop track hit? Exploring 1,000 Spotify hip-hop tracks against 124 other genres.")

# ---------- KPI cards ----------
c1, c2, c3, c4 = st.columns(4)

c1.metric("Hip-hop tracks", f"{len(hiphop):,}")
c2.metric("Artists", f"{hiphop['main_artist'].nunique():,}")
c3.metric("Avg popularity", f"{hiphop['popularity'].mean():.1f}")
c4.metric("Avg tempo (BPM)", f"{hiphop['tempo'].mean():.0f}")

# ---------- Data quality ----------
with st.expander("🧹 Data quality: how the data was cleaned"):
    st.table(pd.DataFrame(report.items(), columns=["Step", "Rows"]))
    st.caption(
        "Songs tagged with more than one genre are kept once per genre, so genre "
        "comparisons stay fair. Tempo and time signature of 0 are treated as missing."
    )

# ---------- Preview ----------
st.subheader("Hip-hop tracks")
st.dataframe(
    hiphop[["main_artist", "track_name", "popularity", "danceability",
            "energy", "tempo", "duration_min"]]
    .sort_values("popularity", ascending=False),
    width="stretch",
    hide_index=True,
)