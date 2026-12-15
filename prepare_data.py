"""Step 1: Merge training/validation/test CSV files into one file with readable labels."""
import pandas as pd

LABELS = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}

parts = []
for split in ["training", "validation", "test"]:
    d = pd.read_csv(f"{split}.csv")
    d["split"] = split
    parts.append(d)

df = pd.concat(parts, ignore_index=True)
df["emotion"] = df["label"].map(LABELS)
df = df[["text", "emotion", "split"]]
df.to_csv("emotion_data.csv", index=False)
print("Saved emotion_data.csv ->", df.shape)
print(df["emotion"].value_counts())
