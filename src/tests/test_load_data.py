from __future__ import annotations
import pandas as pd
import pytest

from src.utils import load_data


@pytest.fixture
def mock_read_csv(monkeypatch):
    """
    Replace pandas.read_csv with a controllable mock that returns a copy
    of the provided DataFrame (so tests don't depend on the filesystem).
    """
    def _use(df: pd.DataFrame):
        def fake_read_csv(path, *args, **kwargs):
            return df.copy()
        monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    return _use


def test_load_data_kaggle_schema_and_drop_unnamed(mock_read_csv):
    # Kaggle-like columns 'v1'/'v2' with extra Unnamed columns
    raw = pd.DataFrame({
        "v1": ["ham", "spam"],
        "v2": ["Hello there", "WIN a prize now!!!"],
        "Unnamed: 2": ["", ""],
        "Unnamed: 3": ["", ""],
    })
    mock_read_csv(raw)

    df = load_data("dummy.csv")
    assert list(df.columns) == ["label", "text"]
    assert df["label"].tolist() == ["ham", "spam"]
    assert df["text"].tolist()  == ["Hello there", "WIN a prize now!!!"]


def test_load_data_capitalized_Text_and_Label(mock_read_csv):
    raw = pd.DataFrame({
        "Label": ["ham", "spam"],
        "Text":  ["Ok thanks", "FREE entry in 2 a wkly comp"],
    })
    mock_read_csv(raw)

    df = load_data("dummy.csv")
    assert df["label"].tolist() == ["ham", "spam"]
    assert df["text"].tolist()  == ["Ok thanks", "FREE entry in 2 a wkly comp"]


def test_load_data_ignores_label_enc_and_normalizes_case(mock_read_csv):
    raw = pd.DataFrame({
        "label": [" Ham ", " SPAM "],
        "text":  ["  hi there  ", "  CLICK NOW  "],
        "label_enc": [0, 1],  # should be ignored
    })
    mock_read_csv(raw)

    df = load_data("dummy.csv")
    # labels lowercased/stripped; text stripped (not lowercased)
    assert df["label"].tolist() == ["ham", "spam"]
    assert df["text"].tolist()  == ["hi there", "CLICK NOW"]


def test_load_data_drops_missing_rows(mock_read_csv):
    raw = pd.DataFrame({
        "label": ["ham", None, "spam"],
        "text":  ["ok", "missing text", None],
    })
    mock_read_csv(raw)

    df = load_data("dummy.csv")
    # Only the first row remains
    assert len(df) == 1
    assert df.iloc[0]["label"] == "ham"
    assert df.iloc[0]["text"]  == "ok"


def test_load_data_raises_when_required_columns_missing(mock_read_csv):
    raw = pd.DataFrame({"foo": ["a"], "bar": ["b"]})
    mock_read_csv(raw)

    with pytest.raises(ValueError):
        load_data("dummy.csv")
