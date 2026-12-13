import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Hip-Hop Analytics", page_icon="🎤", layout="wide")

# Audio features measured on a 0–1 scale (easy to compare side by side)
FEATURES = ["danceability", "energy", "speechiness", "valence", "acousticness", "liveness"]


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
    df["lyrics"] = np.where(df["explicit"], "Explicit", "Clean")
    df["popularity_band"] = pd.cut(
        df["popularity"],
        bins=[-1, 20, 40, 60, 80, 100],
        labels=["0-20", "21-40", "41-60", "61-80", "81-100"],
    )

    report["Clean rows"] = len(df)
    return df, report


def apply_filters(data, pop_range, lyrics):
    """Filters that apply to every genre, so comparisons stay fair."""
    data = data[data["popularity"].between(pop_range[0], pop_range[1])]
    if lyrics == "Explicit only":
        data = data[data["explicit"]]
    elif lyrics == "Clean only":
        data = data[~data["explicit"]]
    return data


def feature_averages(data, group_col):
    """Average of each audio feature per group, reshaped for a grouped bar chart."""
    return (
        data.groupby(group_col)[FEATURES]
        .mean()
        .reset_index()
        .melt(id_vars=group_col, var_name="feature", value_name="average")
    )


df, report = load_data()
hiphop_all = df[df["track_genre"] == "hip-hop"]

# ---------- Sidebar filters ----------
st.sidebar.header("🎛️ Filters")

pop_range = st.sidebar.slider("Popularity range", 0, 100, (0, 100))

lyrics = st.sidebar.radio("Lyrics", ["All", "Explicit only", "Clean only"])

artists = st.sidebar.multiselect(
    "Artists (optional)",
    sorted(hiphop_all["main_artist"].unique()),
)

other_genres = sorted(g for g in df["track_genre"].unique() if g != "hip-hop")
default_compare = [g for g in ["pop", "rock", "r-n-b"] if g in other_genres]
compare_genres = st.sidebar.multiselect(
    "Compare hip-hop with",
    other_genres,
    default=default_compare,
)

# ---------- Apply filters ----------
hiphop = apply_filters(hiphop_all, pop_range, lyrics)
if artists:
    hiphop = hiphop[hiphop["main_artist"].isin(artists)]

compare = apply_filters(
    df[df["track_genre"].isin(["hip-hop"] + compare_genres)], pop_range, lyrics
)

# ---------- Header ----------
st.title("🎤 Hip-Hop Analytics")
st.caption(
    f"What makes a hip-hop track hit? Exploring {len(hiphop_all):,} Spotify "
    f"hip-hop tracks against {len(other_genres)} other genres."
)

if hiphop.empty:
    st.warning("No hip-hop tracks match these filters. Try widening them.")
    st.stop()

# ---------- KPI cards (always visible) ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Hip-hop tracks", f"{len(hiphop):,}")
c2.metric("Artists", f"{hiphop['main_artist'].nunique():,}")
c3.metric("Avg popularity", f"{hiphop['popularity'].mean():.1f}")
c4.metric("Avg tempo (BPM)", f"{hiphop['tempo'].mean():.0f}")

tab_overview, tab_hit, tab_genres, tab_quality = st.tabs(
    ["📊 Overview", "🔥 What makes a hit", "🆚 Hip-hop vs genres", "🧹 Data quality"]
)

# ---------- Tab 1: Overview ----------
with tab_overview:
    st.subheader("Top artists by average popularity")
    artist_stats = (
        hiphop.groupby("main_artist")
        .agg(tracks=("track_id", "count"), avg_popularity=("popularity", "mean"))
        .reset_index()
    )
    top_artists = artist_stats[artist_stats["tracks"] >= 3]
    if top_artists.empty:  # small selections: show everyone instead
        top_artists = artist_stats
    top_artists = top_artists.sort_values("avg_popularity", ascending=False).head(10)

    fig = px.bar(
        top_artists.sort_values("avg_popularity"),
        x="avg_popularity",
        y="main_artist",
        orientation="h",
        hover_data=["tracks"],
        labels={"avg_popularity": "Average popularity", "main_artist": ""},
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Artists with at least 3 tracks (when enough data is selected).")

    st.subheader("Hip-hop tracks")
    st.dataframe(
        hiphop[["main_artist", "track_name", "popularity", "lyrics", "danceability",
                "energy", "tempo", "duration_min"]]
        .sort_values("popularity", ascending=False),
        width="stretch",
        hide_index=True,
    )

# ---------- Tab 2: What makes a hit ----------
with tab_hit:
    hit_threshold = st.slider("A 'hit' has popularity of at least", 50, 90, 70)
    grouped = hiphop.assign(
        group=np.where(hiphop["popularity"] >= hit_threshold, "Hits", "Other tracks")
    )

    if grouped["group"].nunique() < 2:
        st.info("With these filters, every track lands in one group. "
                "Widen the popularity range to compare hits with other tracks.")
    else:
        st.subheader("Hits vs other tracks: average audio profile")
        fig = px.bar(
            feature_averages(grouped, "group"),
            x="feature",
            y="average",
            color="group",
            barmode="group",
            labels={"feature": "", "average": "Average (0–1)", "group": ""},
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Does one feature drive popularity?")
    feature = st.selectbox("Pick a feature", FEATURES + ["tempo", "duration_min"])
    fig = px.scatter(
        hiphop,
        x=feature,
        y="popularity",
        color="lyrics",
        hover_data=["main_artist", "track_name"],
        opacity=0.6,
    )
    st.plotly_chart(fig, width="stretch")

# ---------- Tab 3: Hip-hop vs genres ----------
with tab_genres:
    if not compare_genres:
        st.info("Pick genres in the sidebar under 'Compare hip-hop with'.")
    else:
        st.subheader("Average audio profile by genre")
        fig = px.bar(
            feature_averages(compare, "track_genre"),
            x="feature",
            y="average",
            color="track_genre",
            barmode="group",
            labels={"feature": "", "average": "Average (0–1)", "track_genre": "Genre"},
        )
        st.plotly_chart(fig, width="stretch")

        st.subheader("Popularity spread by genre")
        fig = px.box(
            compare,
            x="track_genre",
            y="popularity",
            color="track_genre",
            labels={"track_genre": "", "popularity": "Popularity"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

# ---------- Tab 4: Data quality ----------
with tab_quality:
    st.subheader("How the data was cleaned")
    st.table(pd.DataFrame(report.items(), columns=["Step", "Rows"]))
    st.caption(
        "Songs tagged with more than one genre are kept once per genre, so genre "
        "comparisons stay fair. Tempo and time signature of 0 are treated as missing."
    )