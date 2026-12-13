# 🎤 Hip-Hop Analytics

**What makes a hip-hop track a hit?** An interactive Streamlit dashboard that explores ~1,000 Spotify hip-hop tracks and compares them with other genres, with an AI analyst (Claude) that explains the patterns.

Built for Week 1 of The Gen Academy: *Data Analysis with Vibe Coding*.

## Features

- **KPI cards:** hip-hop tracks, artists, average popularity and tempo, all reacting to the filters
- **Sidebar filters:** popularity range, explicit/clean lyrics, artists, and up to 3 genres to compare
- **📊 Overview:** top artists, popularity spread, explicit vs clean, tempo spread, plus a browsable track table
- **🔥 What makes a hit:** adjustable "hit" threshold, hits vs other tracks audio profile, feature-vs-popularity scatter
- **🆚 Hip-hop vs genres:** audio profile and popularity spread side by side
- **🧬 Hit DNA:** describe a track idea with sliders, see it on a radar chart against the average hit, your percentile for each feature, and the 5 real hits it sounds most like
- **🤖 AI insights:** Claude reads the summary numbers behind the current filters and writes key findings (it's told to use only those numbers, and you can see exactly what it receives)
- **🧹 Data quality:** every cleaning step and how many rows it affected

## Key findings

- **Sound alone doesn't make a hip-hop hit.** Hits (popularity 70+) and other hip-hop tracks have almost the same audio profile: identical danceability (0.74) and speechiness (0.13), with only small gaps in energy (0.66 vs 0.69) and tempo (119 vs 116 BPM). Things outside the audio, like artist fame and features, likely matter more.
- **Hip-hop is the most danceable genre in the comparison:** 0.74, vs pop 0.63, R&B 0.61 and rock 0.54.
- **Hip-hop is the most speech-driven:** 0.13 speechiness vs pop 0.08, R&B 0.09 and rock 0.05. That's the rap itself showing up in the data.
- **Popularity:** hip-hop averages 38, behind pop (48) but well ahead of rock (19).
- **Global reach:** Punjabi artists Shubh, AP Dhillon and Imran Khan rank in the top 10 hip-hop artists by average popularity, next to Kendrick Lamar, Eminem and Drake.

## Data

[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (BSD license): 114,000 tracks across 125 genres, with audio features such as danceability, energy, speechiness and tempo.

**Cleaning steps**

| Step | Rows |
|---|---|
| Raw rows | 114,000 |
| Missing artist / track name (dropped) | 1 |
| Duplicate track within the same genre (dropped) | 450 |
| Tempo = 0 (set to missing, not dropped) | 157 |
| Clean rows | 113,549 |

Songs tagged with more than one genre are kept once per genre, so genre comparisons stay fair.

## Tech stack

- **Python 3.11**
- **pandas / numpy:** loading, cleaning, grouping, percentiles, similarity scoring
- **Plotly Express:** bar, histogram, scatter, box and radar charts
- **Streamlit:** dashboard UI, filters, tabs, theme
- **LangChain + Claude (`claude-haiku-5-5`):** AI insights

## Setup

1. **Clone the repo**

   ```bash
   git clone https://github.com/madhankk8/hiphop-analytics.git
   cd hiphop-analytics
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\Activate
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install the packages**

   ```bash
   pip install -r requirements.txt
   ```
   > AI insights use Claude, so they need an **Anthropic** API key (not OpenAI). Without a key, everything else in the dashboard still works.

5. **Run the app**

   ```bash
   streamlit run app.py
   ```

   It opens at `http://localhost:8501`.

## How I built this (vibe coding)

I built the app step by step with an AI coding assistant, testing and adjusting after each step:

1. **Checked the data first.** A quick script found 1 incomplete row, duplicate tracks (the same song listed under several genres) and tempo values of 0. That shaped the cleaning rules.
2. **Cleaning + KPIs.** Turned those findings into a `load_data()` function with a data quality report.
3. **Filters.** Added sidebar filters shared by all genres, so comparisons stay fair.
4. **Charts and tabs.** Moved the data quality section out of the main view and organized the page into tabs.
5. **Dashboard polish.** Reworked the layout into bordered cards in a grid, with one consistent colour meaning per series (hip-hop and hits blue, "other" grey, "your track" orange) and a matching theme.
6. **Hit DNA.** Added sliders, a radar chart, percentiles and nearest-hit matching (min-max scaling + distance).
7. **AI insights.** Claude receives only summary numbers calculated with pandas and is told not to invent figures. I spot-checked its numbers against the data.
8. **Fixes along the way.** A Streamlit deprecation (`use_container_width` → `width="stretch"`), a `NameError` from a missing tab variable, and a chart legend overlapping its title.

## What I learned

- pandas maps closely to SQL: `groupby` ≈ GROUP BY, `isin` ≈ IN, `between` ≈ BETWEEN, `np.where` ≈ CASE WHEN, `drop_duplicates(subset=...)` ≈ DISTINCT on chosen columns.
- Checking the data before charting it changes the analysis. The duplicates and zero tempos would have skewed averages.
- AI summaries are more trustworthy when the model only sees numbers you calculated, and you can show exactly what it saw.
