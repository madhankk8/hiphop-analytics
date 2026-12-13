import pandas as pd

df = pd.read_csv("data/dataset.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

print("Rows, columns:", df.shape)

print("\nMissing values per column:")
print(df.isna().sum()[df.isna().sum() > 0])

print("\nDuplicate track_ids (same song, extra rows):", df["track_id"].duplicated().sum())
print("Exact duplicate rows:", df.duplicated().sum())

hiphop = df[df["track_genre"] == "hip-hop"]
print("\nHip-hop rows:", len(hiphop))
print("Hip-hop duplicate track_ids:", hiphop["track_id"].duplicated().sum())

print("\nSuspicious zeros:")
print("  popularity = 0:", (df["popularity"] == 0).sum())
print("  tempo = 0:", (df["tempo"] == 0).sum())
print("  time_signature = 0:", (df["time_signature"] == 0).sum())

print("\nDuration (minutes) range:",
      round(df["duration_ms"].min() / 60000, 2), "to",
      round(df["duration_ms"].max() / 60000, 2))

print("\nTop 15 hip-hop tracks by popularity:")
print(hiphop[["artists", "track_name", "popularity"]]
      .sort_values("popularity", ascending=False)
      .head(15)
      .to_string(index=False))