import unicodedata
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "../data/raw/translation.csv"
OUTPUT_PATH = "../data/processed/translation_v1.csv"

MAX_WORDS = 128
RANDOM_STATE = 42

def normalize_text(text: str) -> str:
    text = text.strip()
    text = unicodedata.normalize("NFKC", text)
    return text

df = pd.read_csv(RAW_PATH)

df.columns = [c.lower().strip() for c in df.columns]

df = df.rename(
    columns={
        "english words/sentences": "en",
        "french words/sentences": "fr"
    }
)

df = df.dropna(subset=['en', 'fr'])

df["en"] = df["en"].apply(normalize_text)
df["fr"] = df["fr"].apply(normalize_text)

df = df[
    (df['en'] != "") &
    (df['fr'] != "")
]

df["en_len"] = df["en"].str.split().str.len()
df["fr_len"] = df["fr"].str.split().str.len()

df = df[
    (df['en_len'] <= MAX_WORDS) &
    (df['fr_len'] <= MAX_WORDS)
]

df = df.drop(columns=["en_len", "fr_len"])

train_df, temp_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE, shuffle=True)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=RANDOM_STATE, shuffle=True)

train_df["split"] = "train"
val_df["split"] = "val"
test_df["split"] = "test"

final_df = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
final_df.to_csv(OUTPUT_PATH, index=False)

print("Preprocessing complete.")
print(final_df["split"].value_counts())

