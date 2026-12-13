# 🎤 Hip-Hop Analytics

**What makes a hip-hop track a hit?** An interactive Streamlit dashboard that explores 708 scored Spotify hip-hop tracks and compares them with other genres, with an AI analyst (Claude) that explains the patterns.

Built for Week 1 of The Gen Academy: *Data Analysis with Vibe Coding*.

## Features

- **KPI cards:** hip-hop tracks, artists, average popularity and tempo, all reacting to the filters
- **Sidebar filters:** popularity range, explicit/clean lyrics, artists, and up to 3 genres to compare
- **📊 Overview:** top artists, popularity spread, explicit vs clean, tempo spread, plus a browsable track table
- **🔥 What makes a hit:** adjustable "hit" threshold, hits vs other tracks audio profile, feature-vs-popularity scatter
- **🆚 Hip-hop vs genres:** audio profile and popularity spread side by side
- **🧬 Hit DNA:** describe a track idea with sliders, see it on a radar chart against the average hit, your percentile for each feature, and the 5 real hits it sounds most like
- **🤖 AI insights:** Claude writes key findings from summary numbers only (you can see exactly what it receives), an outliers table using the 1.5 × IQR rule, and a chat that answers questions by looking up exact numbers in the data
- **🧹 Data quality:** every cleaning step and how many rows it affected

## Key findings

- **Sound alone doesn't make a hip-hop hit.** Hits (popularity 70+) and other hip-hop tracks sound very similar: danceability 0.73 vs 0.71 and speechiness about 0.13 for both. Hits are slightly less energetic (0.66 vs 0.71), a bit less upbeat (valence 0.50 vs 0.57) and shorter (3.38 vs 3.60 minutes). With gaps this small, factors outside the audio, like artist fame, likely matter more.
- **Star power shows up clearly:** the top artists with 3+ tracks average 82.5 to 84.0 popularity, and Eminem's 11 tracks average 82.7, far above the hip-hop average of 53.3.
- **Hip-hop is the most speech-driven genre in the comparison:** 0.13 speechiness vs pop 0.08 and rock 0.05. That's the rap itself showing up in the data. It's also more energetic than pop (0.70 vs 0.61) and less acoustic (0.22 vs 0.35).
- **Popularity:** pop leads at 58.4, then hip-hop at 53.3, ahead of R&B (45.4) and rock (40.0). Only 21% of the hip-hop tracks are explicit.
- **South Asian hip-hop stands out:** Shubh, AP Dhillon and Imran Khan rank in the top 10 artists by average popularity, and several outliers come from South Asian hip-hop (Hiphop Tamizha, Sidhu Moose Wala, DIVINE, Anirudh Ravichander): less danceable or more speech-heavy than the typical track.

## Data

[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (BSD license): 114,000 tracks across 114 genres, with audio features such as danceability, energy, speechiness and tempo.

**Cleaning steps**

| Step | Rows |
|---|---|
| Raw rows | 114,000 |
| Missing artist / track name (dropped) | 1 |
| Duplicate track within the same genre (dropped) | 450 |
| Popularity = 0, i.e. no Spotify score (dropped) | 15,843 |
| Tempo = 0 (set to missing, not dropped) | 153 |
| Clean rows | 97,706 |

Popularity 0 means Spotify has no score for a track, not that it's unpopular. These zeros made up about 30% of hip-hop rows and pulled the average down from 53 to 38, so they're removed. Songs tagged with more than one genre are kept once per genre, so genre comparisons stay fair.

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

4. **(Optional) Turn on AI insights.** Create a file named `.env` in the project folder with:

   ```
   ANTHROPIC_API_KEY=your-anthropic-api-key-here
   ```

   > AI insights use Claude, so they need an **Anthropic** API key (not OpenAI). Without a key, everything else in the dashboard still works.

5. **Run the app**

   ```bash
   streamlit run app.py
   ```

   It opens at `http://localhost:8501`.

## How I built this (vibe coding)

I built the app step by step with an AI coding assistant, testing and adjusting after each step:

1. **Checked the data first.** A quick script found 1 incomplete row, duplicate tracks (the same song listed under several genres) and tempo values of 0. That shaped the cleaning rules. Later, a spike at popularity 0 in a chart revealed thousands of tracks with no score, which I removed too.
2. **Cleaning + KPIs.** Turned those findings into a `load_data()` function with a data quality report.
3. **Filters.** Added sidebar filters shared by all genres, so comparisons stay fair.
4. **Charts and tabs.** Moved the data quality section out of the main view and organized the page into tabs.
5. **Dashboard polish.** Reworked the layout into bordered cards in a grid, with one consistent colour meaning per series (hip-hop and hits blue, "other" grey, "your track" orange) and a matching theme.
6. **Hit DNA.** Added sliders, a radar chart, percentiles and nearest-hit matching (min-max scaling + distance).
7. **AI insights.** Claude receives only summary numbers calculated with pandas and is told not to invent figures. I spot-checked its numbers against the data.
8. **Outliers and chat.** Added outlier detection (1.5 × IQR rule) and a chat where Claude answers questions by calling a safe data-lookup tool on the full dataset, showing every lookup it ran.
9. **Fixes along the way.** A Streamlit deprecation (`use_container_width` → `width="stretch"`), a `NameError` from a missing tab variable, chart legends overlapping titles, and titles cut off on narrow screens.

## What I learned

- pandas maps closely to SQL: `groupby` ≈ GROUP BY, `isin` ≈ IN, `between` ≈ BETWEEN, `np.where` ≈ CASE WHEN, `drop_duplicates(subset=...)` ≈ DISTINCT on chosen columns.
- Checking the data before trusting it changes the analysis. The popularity-0 tracks alone moved the hip-hop average from 38 to 53.
- AI summaries are more trustworthy when the model only sees numbers you calculated, and you can show exactly what it saw.