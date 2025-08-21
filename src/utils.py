import pandas as pd
from typing import List, Tuple

def load_data(csv_path: str) -> pd.DataFrame:
    """
    Load the dataset from a CSV file and normalize it to two columns:
    'label' (str: 'ham' or 'spam') and 'text' (str: the message body).
    """
    df = pd.read_csv(csv_path)

    # Drop empty columns
    to_drop = [c for c in df.columns if str(c).startswith("Unnamed")]
    if to_drop:
        df = df.drop(columns=to_drop, errors="ignore")

    # Normalize column names
    rename_map = {}
    if "v1" in df.columns:
        rename_map["v1"] = "label"
    if "v2" in df.columns:
        rename_map["v2"] = "text"
    if "Text" in df.columns:
        rename_map["Text"] = "text"
    if "Label" in df.columns:
        rename_map["Label"] = "label"

    if rename_map:
        df = df.rename(columns=rename_map)

    if not {"label", "text"}.issubset(df.columns):
        raise ValueError(
            f"Expected columns 'label' and 'text' after normalization, but got {list(df.columns)}"
        )

    # Dropping rows with missing values key columns
    df = df.dropna(subset=["label", "text"])

    # Normalizing types/whitespace; labels to lowercase for consistency
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"]  = df["text"].astype(str).str.strip()

    df = df[["label", "text"]].reset_index(drop=True)
    return df

