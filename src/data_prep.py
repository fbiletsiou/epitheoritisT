from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def prepare_data_from_df(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    label_enc_col: Optional[str] = "label_enc",
    num_words: int = 20000,
    max_len: int = 120,
    oov_token: str = "<OOV>",
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tokenizer,
    Optional[LabelEncoder],
]:
    """
    Prepare tokenized/padded train/val sets from a DataFrame.
    """

    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found in df columns {list(df.columns)}")

    texts = df[text_col].astype(str).tolist()

    # choosing labels: prefer numeric column if present, else encode strings
    label_encoder: Optional[LabelEncoder] = None
    if label_enc_col and label_enc_col in df.columns:
        y = df[label_enc_col].astype(int).to_numpy()
    else:
        if label_col not in df.columns:
            if label_col.lower() not in  df.columns:
                raise ValueError(
                    f"Label column '{label_col}' not found and '{label_enc_col}' missing."
                )
        labels = df[label_col].astype(str).str.strip().str.lower().tolist()
        le = LabelEncoder()
        y = le.fit_transform(labels)
        label_encoder = le

    # split to training and validating
    strat = y if len(np.unique(y)) > 1 else None
    x_train_txt, x_val_txt, y_train, y_val = train_test_split(
        texts, y, test_size=test_size, random_state=random_state, stratify=strat
    )

    # tokenizing the training text
    tokenizer = Tokenizer(num_words=num_words, oov_token=oov_token)
    tokenizer.fit_on_texts(x_train_txt)

    # turning text into sequences of numbers
    x_train_seq = tokenizer.texts_to_sequences(x_train_txt)
    x_val_seq   = tokenizer.texts_to_sequences(x_val_txt)

    x_train_pad = pad_sequences(x_train_seq, maxlen=max_len, padding="post", truncating="post")
    x_val_pad   = pad_sequences(x_val_seq,   maxlen=max_len, padding="post", truncating="post")

    return (x_train_pad, y_train), (x_val_pad, y_val), tokenizer, label_encoder