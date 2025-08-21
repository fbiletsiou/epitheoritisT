from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from src.data_prep import prepare_data_from_df


def make_balanced_df() -> pd.DataFrame:
    return pd.DataFrame({
        "Text": [
            "hey there",
            "WIN a FREE prize now",
            "lets meet for lunch",
            "click this link to claim",
        ],
        "label": ["ham", "spam", "ham", "spam"],
    })


def test_uses_label_enc_when_present():
    df = make_balanced_df()

    df["label_enc"] = [0, 1, 0, 1]

    (x_tr, y_tr), (x_val, y_val), tokenizer, le = prepare_data_from_df(
        df, text_col="Text", label_col="label", label_enc_col="label_enc",
        num_words=5000, max_len=10, test_size=0.5, random_state=42
    )

    assert le is None, "When label_enc exists, LabelEncoder should be None"
    assert set(y_tr).issubset({0, 1}) and set(y_val).issubset({0, 1})
    assert x_tr.shape[1] == 10 and x_val.shape[1] == 10
    assert isinstance(tokenizer.word_index, dict) and len(tokenizer.word_index) > 0


def test_encodes_string_labels_when_no_label_enc():
    df = make_balanced_df()

    (x_tr, y_tr), (x_val, y_val), tokenizer, le = prepare_data_from_df(
        df, text_col="Text", label_col="label", label_enc_col=None,
        num_words=5000, max_len=10, test_size=0.5, random_state=42
    )

    assert le is not None
    assert list(le.classes_) == ["ham", "spam"]
    assert set(y_tr).issubset({0, 1}) and set(y_val).issubset({0, 1})
    assert len(tokenizer.word_index) > 0


def test_missing_text_column_raises():
    df = pd.DataFrame({"label": ["ham", "spam"], "text": ["ok", "win now"]})

    with pytest.raises(ValueError):
        prepare_data_from_df(
            df, text_col="Text", label_col="label",
            label_enc_col=None, num_words=5000, max_len=10
        )


def test_stratify_keeps_class_balance_on_small_set():
    df = make_balanced_df()
    (x_tr, y_tr), (x_val, y_val), _, _ = prepare_data_from_df(
        df, text_col="Text", label_col="label", label_enc_col=None,
        num_words=5000, max_len=8, test_size=0.5, random_state=42
    )
    # Each split should contain both classes
    assert set(y_tr) == {0, 1}
    assert set(y_val) == {0, 1}

def test_padding_and_truncation_applied():
    df = pd.DataFrame({
        "Text": [
            "short msg",  # short
            "this is a much longer message with many tokens to ensure truncation happens",  # long
            "ok",  # short
            "click the link now to win unbelievable prizes beyond your imagination right away",  # long
        ],
        "label": ["ham", "spam", "ham", "spam"],
    })

    (x_tr, y_tr), (x_val, y_val), tokenizer, _ = prepare_data_from_df(
        df,
        text_col="Text",
        label_col="label",
        label_enc_col=None,
        num_words=5000,
        max_len=5,
        test_size=0.5,
        random_state=42
    )

    assert x_tr.shape[1] == 5 and x_val.shape[1] == 5

    combined = np.vstack([x_tr, x_val])
    has_padding = any(row[-1] == 0 or row[-2] == 0 for row in combined)
    assert has_padding, "Expected some sequences to be padded with zeros"

    has_truncation = any(row[-1] != 0 for row in combined)
    assert has_truncation, "Expected at least one sequence to be truncated (fully filled with non-zeros)"

def test_returns_numpy_arrays_and_types():
    df = make_balanced_df()
    (x_tr, y_tr), (x_val, y_val), tokenizer, le = prepare_data_from_df(
        df, text_col="Text", label_col="label", label_enc_col=None,
        num_words=5000, max_len=7, test_size=0.5, random_state=123
    )

    assert isinstance(x_tr, np.ndarray)
    assert isinstance(y_tr, np.ndarray)
    assert isinstance(x_val, np.ndarray)
    assert isinstance(y_val, np.ndarray)
    assert x_tr.shape[0] + x_val.shape[0] == len(df)
    assert y_tr.shape[0] + y_val.shape[0] == len(df)
