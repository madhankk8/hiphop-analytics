import os
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

load_dotenv()

st.set_page_config(page_title="Hip-Hop Analytics", page_icon="🎤", layout="wide")

# ---------- Design settings (one place, used by every chart) ----------
# Fixed colour order: slot 1 is always hip-hop / "the thing we focus on".
PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
FOCUS = PALETTE[0]      # hip-hop, hits, "average hit"
ACCENT = PALETTE[1]     # "your track", clean lyrics
MUTED = "#6b6b6b"       # "everything else"

# Audio features measured on a 0–1 scale (easy to compare side by side)
FEATURES = ["danceability", "energy", "speechiness", "valence", "acousticness", "liveness"]


def style(fig, title=None, height=340):
    """Give every chart the same clean, dashboard-style look."""
    # Title sits at the very top; the legend gets its own row just below it,
    # so the two never overlap (positions are in pixels of the whole chart box).
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=80 if title else 40, b=10),
        title=dict(text=title, x=0, xref="container", xanchor="left", pad=dict(l=12),
                   y=1 - 8 / height, yref="container", yanchor="top", font=dict(size=15)),
        font=dict(size=12),
        legend=dict(orientation="h", x=0.01, xref="container", xanchor="left",
                    y=1 - (38 if title else 6) / height, yref="container", yanchor="top",
                    title_text=""),
        barcornerradius=4,
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    return fig


def show(fig):
    """Draw a chart inside a bordered card, without the Plotly toolbar."""
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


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

    # Rule 4: popularity 0 means Spotify has no score for the track, not "unpopular".
    # The whole app is about popularity, so these tracks are left out.
    before = len(df)
    df = df[df["popularity"] > 0]
    report["Popularity = 0 (no score) removed"] = before - len(df)

    # Rule 5: other zeros that really mean "unknown"
    report["Tempo = 0 set to missing"] = int((df["tempo"] == 0).sum())
    df["tempo"] = df["tempo"].replace(0, np.nan)
    df["time_signature"] = df["time_signature"].replace(0, np.nan)

    # Rule 6: helper columns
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


def build_stats_text(hiphop, grouped, compare):
    """Turn the current filtered data into a compact text summary for Claude."""
    parts = [
        f"Hip-hop tracks in view: {len(hiphop)}",
        f"Average popularity: {hiphop['popularity'].mean():.1f}",
        f"Explicit share: {hiphop['explicit'].mean() * 100:.0f}%",
    ]

    if grouped["group"].nunique() == 2:
        hit_profile = grouped.groupby("group")[FEATURES + ["tempo", "duration_min"]].mean().round(2)
        parts.append("Hits vs other hip-hop tracks (averages):\n" + hit_profile.to_string())

    if compare["track_genre"].nunique() > 1:
        genre_profile = compare.groupby("track_genre")[FEATURES + ["popularity"]].mean().round(2)
        parts.append("Genre comparison (averages):\n" + genre_profile.to_string())

    top = (
        hiphop.groupby("main_artist")["popularity"].agg(["count", "mean"]).round(1)
        .query("count >= 3").sort_values("mean", ascending=False).head(5)
    )
    if not top.empty:
        parts.append("Top artists (3+ tracks), track count and avg popularity:\n" + top.to_string())

    return "\n\n".join(parts)


@st.cache_data(show_spinner=False)  # same numbers = reuse the answer, no extra API cost
def ai_insights(stats_text):
    llm = ChatAnthropic(model="claude-haiku-5-5", max_tokens=4000)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a music data analyst. Use ONLY the numbers provided; never invent "
         "figures. Write 3-5 short bullet-point findings about what separates hit "
         "hip-hop tracks and how hip-hop differs from the other genres, quoting the "
         "numbers. End with one line starting 'Tip for an aspiring rapper:'. "
         "Keep it under 200 words."),
        ("human", "{stats}"),
    ])
    response = (prompt | llm).invoke({"stats": stats_text})
    return get_text(response)


def get_text(response):
    """Pull out only the text parts of Claude's reply (skip any thinking)."""
    if isinstance(response.content, str):
        return response.content
    return "".join(
        block.get("text", "")
        for block in response.content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def find_outliers(data, max_per_feature=5):
    """Tracks far outside the normal range for each feature (the 1.5 x IQR rule)."""
    rows = []
    for f in FEATURES + ["tempo", "duration_min"]:
        values = data[f].dropna()
        if len(values) < 10:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = data[(data[f] < low) | (data[f] > high)]
        if out.empty:
            continue
        # keep the most extreme ones (furthest from the median)
        out = out.assign(gap=(out[f] - values.median()).abs()).nlargest(max_per_feature, "gap")
        for _, r in out.iterrows():
            rows.append({
                "feature": f,
                "artist": r["main_artist"],
                "track": r["track_name"],
                "value": round(r[f], 2),
                "normal range": f"{low:.2f} to {high:.2f}",
                "popularity": r["popularity"],
            })
    return pd.DataFrame(rows)


GROUP_COLUMNS = ["track_genre", "main_artist", "lyrics", "popularity_band", "key", "mode", "time_signature"]
NUMBER_COLUMNS = FEATURES + ["popularity", "tempo", "duration_min", "loudness", "instrumentalness"]
SHOW_COLUMNS = ["main_artist", "track_name", "track_genre", "popularity", "lyrics"] + FEATURES + ["tempo", "duration_min"]


def make_query_tool(data_all):
    """Build a safe data tool Claude can call. It runs fixed pandas steps, never free-form code."""

    @tool
    def query_tracks(
        genres: Optional[List[str]] = None,
        artist: Optional[str] = None,
        track: Optional[str] = None,
        min_popularity: int = 0,
        max_popularity: int = 100,
        lyrics: str = "all",
        group_by: Optional[str] = None,
        metric: str = "popularity",
        agg: str = "list",
        sort: str = "desc",
        limit: int = 10,
    ) -> str:
        """Query the cleaned Spotify dataset (113,549 tracks, 125 genres) with exact pandas results.

        Args:
            genres: genre names to include, e.g. ["hip-hop"] or ["hip-hop", "pop"]. None = all genres.
            artist: text to match in the artists field (case-insensitive), e.g. "Eminem".
            track: text to match in the track name (case-insensitive).
            min_popularity: lowest popularity to include (0-100).
            max_popularity: highest popularity to include (0-100).
            lyrics: "all", "explicit" or "clean".
            group_by: one of track_genre, main_artist, lyrics, popularity_band, key, mode, time_signature. None = no grouping.
            metric: numeric column to rank or aggregate: danceability, energy, speechiness, valence, acousticness, liveness, popularity, tempo, duration_min, loudness, instrumentalness.
            agg: "list" (show tracks sorted by metric), "count", "mean", "median", "min", "max" or "sum".
            sort: "desc" or "asc".
            limit: how many rows to return (max 50).
        """
        d = data_all
        if genres:
            d = d[d["track_genre"].isin(genres)]
        if artist:
            d = d[d["artists"].str.contains(artist, case=False, na=False, regex=False)]
        if track:
            d = d[d["track_name"].str.contains(track, case=False, na=False, regex=False)]
        d = d[d["popularity"].between(min_popularity, max_popularity)]
        if lyrics == "explicit":
            d = d[d["explicit"]]
        elif lyrics == "clean":
            d = d[~d["explicit"]]

        if d.empty:
            return "No tracks match these conditions."
        if metric not in NUMBER_COLUMNS:
            return f"Unknown metric '{metric}'. Use one of: {', '.join(NUMBER_COLUMNS)}."
        limit = max(1, min(int(limit), 50))
        ascending = sort == "asc"
        header = f"{len(d):,} tracks matched.\n"

        if group_by:
            if group_by not in GROUP_COLUMNS:
                return f"Unknown group_by '{group_by}'. Use one of: {', '.join(GROUP_COLUMNS)}."
            grouped = d.groupby(group_by, observed=True)
            if agg in ("count", "list"):
                result = grouped.size().rename("tracks")
            else:
                result = grouped[metric].agg(agg).round(3).rename(f"{agg} {metric}")
            result = result.sort_values(ascending=ascending).head(limit)
            return header + result.to_string()

        if agg == "list":
            rows = d.sort_values(metric, ascending=ascending).head(limit)[SHOW_COLUMNS].round(3)
            return header + rows.to_string(index=False)
        if agg == "count":
            return header.strip()
        value = d[metric].agg(agg)
        return header + f"{agg} {metric}: {value:.3f}"

    return query_tracks


CHAT_SYSTEM = (
    "You are a friendly music data analyst inside a Hip-Hop Analytics dashboard built on a "
    "cleaned Spotify dataset. ALWAYS use the query_tracks tool to get numbers; never guess "
    "or estimate figures. You may call it several times (for example once per genre or "
    "artist). If the user doesn't name a genre, assume hip-hop. Audio features run 0-1; "
    "popularity runs 0-100. Quote the exact numbers from the tool results. If the data "
    "can't answer the question (e.g. lyrics content, release years, streams), say so plainly. "
    "Keep answers under 150 words."
)


def ask_data(data_all, history, max_rounds=6):
    """Let Claude call the query tool as many times as it needs, then answer."""
    query_tool = make_query_tool(data_all)
    llm = ChatAnthropic(model="claude-haiku-5-5", max_tokens=4000).bind_tools([query_tool])

    messages = [SystemMessage(CHAT_SYSTEM)]
    for m in history:
        messages.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))

    queries = []
    for _ in range(max_rounds):
        response = llm.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return get_text(response), queries
        for call in response.tool_calls:
            result = query_tool.invoke(call["args"])
            queries.append(call["args"])
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    return "I needed too many lookups for that one. Try asking a narrower question.", queries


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
    "Compare hip-hop with (up to 3)",
    other_genres,
    default=default_compare,
    max_selections=3,
)

# Hip-hop is always blue; compared genres take the next colours in order.
GENRE_COLORS = {"hip-hop": FOCUS}
GENRE_COLORS.update({g: PALETTE[i + 1] for i, g in enumerate(compare_genres)})
LYRICS_COLORS = {"Explicit": FOCUS, "Clean": ACCENT}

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
c1.metric("Hip-hop tracks", f"{len(hiphop):,}", border=True)
c2.metric("Artists", f"{hiphop['main_artist'].nunique():,}", border=True)
c3.metric("Avg popularity", f"{hiphop['popularity'].mean():.1f}", border=True)
c4.metric("Avg tempo (BPM)", f"{hiphop['tempo'].mean():.0f}", border=True)

tab_overview, tab_hit, tab_genres, tab_dna, tab_ai, tab_quality = st.tabs(
    ["📊 Overview", "🔥 What makes a hit", "🆚 Hip-hop vs genres",
     "🧬 Hit DNA", "🤖 AI insights", "🧹 Data quality"]
)

# ---------- Tab: Overview (2 x 2 dashboard grid) ----------
with tab_overview:
    left, right = st.columns(2)

    with left:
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
            x="avg_popularity", y="main_artist", orientation="h",
            hover_data=["tracks"],
            color_discrete_sequence=[FOCUS],
            labels={"avg_popularity": "Average popularity", "main_artist": ""},
        )
        show(style(fig, "Top artists by average popularity"))
        st.caption("Artists with at least 3 tracks in the current selection.")

    with right:
        fig = px.histogram(
            hiphop, x="popularity", nbins=20,
            color_discrete_sequence=[FOCUS],
            labels={"popularity": "Popularity", "count": "Tracks"},
        )
        fig.update_yaxes(title="Tracks")
        show(style(fig, "How popular are hip-hop tracks?"))

    left, right = st.columns(2)

    with left:
        lyrics_stats = (
            hiphop.groupby("lyrics")
            .agg(tracks=("track_id", "count"), avg_popularity=("popularity", "mean"))
            .reset_index()
        )
        fig = px.bar(
            lyrics_stats, x="avg_popularity", y="lyrics", orientation="h",
            color="lyrics", color_discrete_map=LYRICS_COLORS,
            hover_data=["tracks"], text_auto=".1f",
            labels={"avg_popularity": "Average popularity", "lyrics": ""},
        )
        fig.update_layout(showlegend=False)
        show(style(fig, "Explicit vs clean popularity"))

    with right:
        fig = px.histogram(
            hiphop.dropna(subset=["tempo"]), x="tempo", nbins=25,
            color_discrete_sequence=[FOCUS],
            labels={"tempo": "Tempo (BPM)"},
        )
        fig.update_yaxes(title="Tracks")
        show(style(fig, "Tempo spread (BPM)"))

    with st.expander("📋 Browse all hip-hop tracks"):
        st.dataframe(
            hiphop[["main_artist", "track_name", "popularity", "lyrics", "danceability",
                    "energy", "tempo", "duration_min"]]
            .sort_values("popularity", ascending=False),
            width="stretch",
            hide_index=True,
        )

# ---------- Tab: What makes a hit ----------
with tab_hit:
    hit_threshold = st.slider("A 'hit' has popularity of at least", 50, 90, 70)
    grouped = hiphop.assign(
        group=np.where(hiphop["popularity"] >= hit_threshold, "Hits", "Other tracks")
    )

    left, right = st.columns(2)

    with left:
        if grouped["group"].nunique() < 2:
            st.info("With these filters, every track lands in one group. "
                    "Widen the popularity range to compare hits with other tracks.")
        else:
            fig = px.bar(
                feature_averages(grouped, "group"),
                x="feature", y="average", color="group", barmode="group",
                color_discrete_map={"Hits": FOCUS, "Other tracks": MUTED},
                labels={"feature": "", "average": "Average (0–1)", "group": ""},
            )
            show(style(fig, "Audio profile: hits vs others", height=400))

    with right:
        feature = st.selectbox("Feature vs popularity", FEATURES + ["tempo", "duration_min"])
        rated = hiphop[hiphop["popularity"] > 0]  # popularity 0 usually means "no data"
        fig = px.scatter(
            rated, x=feature, y="popularity",
            color="lyrics", color_discrete_map=LYRICS_COLORS,
            hover_data=["main_artist", "track_name"], opacity=0.7,
            labels={feature: feature.replace("_", " ").capitalize(), "popularity": "Popularity"},
        )
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color="#191919")))
        show(style(fig, f"Does {feature.replace('_', ' ')} drive popularity?", height=400))
        hidden = len(hiphop) - len(rated)
        if hidden:
            st.caption(f"{hidden} tracks with popularity 0 are hidden here: on Spotify that "
                       "usually means missing data rather than a real score.")

# ---------- Tab: Hip-hop vs genres ----------
with tab_genres:
    if not compare_genres:
        st.info("Pick genres in the sidebar under 'Compare hip-hop with'.")
    else:
        left, right = st.columns(2)

        with left:
            fig = px.bar(
                feature_averages(compare, "track_genre"),
                x="feature", y="average", color="track_genre", barmode="group",
                color_discrete_map=GENRE_COLORS,
                category_orders={"track_genre": ["hip-hop"] + compare_genres},
                labels={"feature": "", "average": "Average (0–1)", "track_genre": ""},
            )
            show(style(fig, "Average audio profile by genre", height=400))

        with right:
            fig = px.box(
                compare, x="track_genre", y="popularity",
                color="track_genre", color_discrete_map=GENRE_COLORS,
                category_orders={"track_genre": ["hip-hop"] + compare_genres},
                labels={"track_genre": "", "popularity": "Popularity"},
            )
            fig.update_layout(showlegend=False)
            show(style(fig, "Popularity spread by genre", height=400))

# ---------- Tab: Hit DNA ----------
with tab_dna:
    st.subheader("🧬 Hit DNA: how does your track idea compare to the hits?")
    st.caption(
        f"Compares your settings with hip-hop tracks of popularity {hit_threshold}+ "
        "(the threshold from the 'What makes a hit' tab). Hits and other tracks sound "
        "similar, so this is a comparison tool, not a hit predictor."
    )

    DNA_FEATURES = ["danceability", "energy", "speechiness", "valence", "acousticness"]
    hits = hiphop_all[hiphop_all["popularity"] >= hit_threshold].dropna(subset=["tempo"])

    if len(hits) < 5:
        st.info("Not enough hits at this threshold. Lower it in the 'What makes a hit' tab.")
    else:
        col_in, col_out = st.columns([1, 2])

        # --- Your track (sliders start at the average hit) ---
        with col_in:
            with st.container(border=True):
                st.markdown("**Your track idea**")
                user = {
                    f: st.slider(f.capitalize(), 0.0, 1.0, float(round(hits[f].mean(), 2)), 0.01)
                    for f in DNA_FEATURES
                }
                user["tempo"] = st.slider("Tempo (BPM)", 60, 200, int(hits["tempo"].mean()))

        with col_out:
            # --- Radar chart: your track vs the average hit ---
            radar = pd.DataFrame({
                "feature": DNA_FEATURES * 2,
                "value": [user[f] for f in DNA_FEATURES] + [hits[f].mean() for f in DNA_FEATURES],
                "track": ["Your track"] * len(DNA_FEATURES) + ["Average hit"] * len(DNA_FEATURES),
            })
            fig = px.line_polar(
                radar, r="value", theta="feature", color="track", line_close=True,
                color_discrete_map={"Your track": ACCENT, "Average hit": FOCUS},
            )
            fig.update_traces(fill="toself", opacity=0.6)
            style(fig, "Your track vs the average hit", height=440)
            fig.update_layout(
                polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1])),
            )
            show(fig)

        # --- Percentiles: where your value sits among the hits ---
        st.markdown("**Where your track sits among the hits**")
        pct_cols = st.columns(len(DNA_FEATURES) + 1)
        for col, f in zip(pct_cols, DNA_FEATURES + ["tempo"]):
            pct = (hits[f] <= user[f]).mean() * 100
            col.metric(f.capitalize(), f"{pct:.0f}%", help=f"Higher than {pct:.0f}% of hits",
                       border=True)

        # --- Closest real hits ---
        st.markdown("**Your track sounds most like these hits**")
        cols = DNA_FEATURES + ["tempo"]
        mins, maxs = hits[cols].min(), hits[cols].max()
        spread = (maxs - mins).replace(0, 1)  # avoid dividing by zero
        hits_scaled = (hits[cols] - mins) / spread
        user_scaled = (pd.Series(user)[cols] - mins) / spread
        distance = ((hits_scaled - user_scaled) ** 2).sum(axis=1) ** 0.5

        closest = hits.assign(match=distance).nsmallest(5, "match")
        st.dataframe(
            closest[["main_artist", "track_name", "popularity", "tempo"]],
            width="stretch",
            hide_index=True,
        )

# ---------- Tab: AI insights ----------
with tab_ai:
    st.subheader("🤖 AI insights")
    st.caption(
        "Claude reads the summary numbers behind the current filters (not raw rows) "
        "and explains the patterns. It's told to use only these numbers."
    )

    if not os.getenv("ANTHROPIC_API_KEY"):
        st.info("Add ANTHROPIC_API_KEY to a .env file to turn on AI insights.")
    else:
        stats_text = build_stats_text(hiphop, grouped, compare)

        if st.button("✨ Generate insights", type="primary"):
            with st.spinner("Claude is reading the numbers..."):
                with st.container(border=True):
                    st.markdown(ai_insights(stats_text))

        with st.expander("See the numbers Claude receives"):
            st.text(stats_text)

    # ---------- Outliers (calculated with pandas, not guessed by AI) ----------
    st.divider()
    st.subheader("🔎 Outliers")
    st.caption(
        "Tracks far outside the normal range for a feature, using the 1.5 x IQR rule "
        "on the hip-hop tracks in view (up to 5 most extreme per feature)."
    )
    outliers = find_outliers(hiphop)
    if outliers.empty:
        st.info("No outliers in the current selection.")
    else:
        st.dataframe(outliers, width="stretch", hide_index=True)

    # ---------- Chat with the data ----------
    st.divider()
    st.subheader("💬 Ask your data")

    if not os.getenv("ANTHROPIC_API_KEY"):
        st.info("Add ANTHROPIC_API_KEY to a .env file to turn on the chat.")
    else:
        st.caption(
            "Ask anything the data can answer, e.g. 'Which Eminem track is the most energetic?', "
            "'Average tempo of explicit vs clean hip-hop?', 'Top 5 genres by speechiness'. "
            "Claude looks up exact numbers with a safe data tool before answering."
        )

        # st.session_state keeps the conversation between reruns
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("queries"):
                    with st.expander(f"🔧 {len(m['queries'])} data lookup(s)"):
                        st.json(m["queries"])

        if question := st.chat_input("Ask about the music data..."):
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Looking it up in the data..."):
                    history = [{"role": m["role"], "content": m["content"]}
                               for m in st.session_state.messages]
                    answer, queries = ask_data(df, history)
                st.markdown(answer)
                if queries:
                    with st.expander(f"🔧 {len(queries)} data lookup(s)"):
                        st.json(queries)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "queries": queries}
            )

        if st.session_state.messages and st.button("🗑️ Clear chat"):
            st.session_state.messages = []
            st.rerun()

# ---------- Tab: Data quality ----------
with tab_quality:
    st.subheader("How the data was cleaned")
    st.table(pd.DataFrame(report.items(), columns=["Step", "Rows"]))
    st.caption(
        "Songs tagged with more than one genre are kept once per genre, so genre "
        "comparisons stay fair. Popularity 0 means Spotify has no score for a track, so "
        "those tracks are removed; tempo and time signature of 0 are treated as missing."
    )