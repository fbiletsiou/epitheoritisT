from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from src.baseline_model import train_baseline


def small_balanced_df() -> pd.DataFrame:
    return pd.DataFrame({
        "text": [
            "see you at lunch",            # ham
            "WIN a FREE prize now",        # spam
            "are we still meeting today",  # ham
            "click this link to claim",    # spam
            "ok cool thanks",              # ham
            "urgent!!! free entry now",    # spam
        ],
        "label": ["ham", "spam", "ham", "spam", "ham", "spam"],
    })


def test_happy_path_returns_metrics_and_pipeline(monkeypatch, tmp_path: Path):
    df = small_balanced_df()

    dump_calls = {}
    def fake_dump(obj: Any, path: Path, *args, **kwargs):
        dump_calls["obj"] = obj
        dump_calls["path"] = Path(path)
        return path

    import joblib
    monkeypatch.setattr(joblib, "dump", fake_dump)

    acc, report, pipe = train_baseline(
        df,
        text_col="text",
        label_col="label",
        test_size=0.33,
        random_state=123,
        models_dir=tmp_path,
    )

    assert isinstance(acc, float)
    assert isinstance(report, dict)
    assert isinstance(pipe, Pipeline)

    names = [name for name, _ in pipe.steps]
    assert names == ["tfidf", "nb"]
    assert isinstance(pipe.named_steps["tfidf"], TfidfVectorizer)
    assert isinstance(pipe.named_steps["nb"], MultinomialNB)

    assert dump_calls["path"].name == "baseline_nb_tfidf.joblib"

    preds = pipe.predict(["free prize now!!!", "see you soon"])
    assert set(preds).issubset({"ham", "spam"})


def test_raises_when_required_columns_missing(tmp_path: Path):
    df = pd.DataFrame({"foo": ["a"], "bar": ["b"]})
    with pytest.raises(ValueError):
        train_baseline(df, text_col="text", label_col="label", models_dir=tmp_path)


def test_train_test_split_called_with_stratify(monkeypatch, tmp_path: Path):
    """
    Spy on train_test_split inside src.baseline to ensure we pass stratify=y.
    """
    df = small_balanced_df()

    captured = {}

    import src.baseline_model as baseline_mod

    real_tts = baseline_mod.train_test_split

    def fake_tts(X, y, *args, **kwargs):
        captured["X"] = X
        captured["y"] = y
        captured["kwargs"] = kwargs
        return real_tts(X, y, *args, **kwargs)

    monkeypatch.setattr(baseline_mod, "train_test_split", fake_tts)

    import joblib
    monkeypatch.setattr(joblib, "dump", lambda obj, path: path)

    _acc, _report, _pipe = train_baseline(
        df,
        text_col="text",
        label_col="label",
        models_dir=tmp_path,
        random_state=7,
        test_size=0.25,
    )

    assert "kwargs" in captured
    assert "stratify" in captured["kwargs"]
    strat = captured["kwargs"]["stratify"]
    assert list(strat) == df["label"].astype(str).str.lower().tolist()


def test_classification_report_has_expected_keys(monkeypatch, tmp_path: Path):
    df = small_balanced_df()

    import joblib
    monkeypatch.setattr(joblib, "dump", lambda obj, path: path)

    acc, report, pipe = train_baseline(df, models_dir=tmp_path)

    for k in ["ham", "spam", "accuracy", "macro avg", "weighted avg"]:
        assert k in report
    for cls in ["ham", "spam"]:
        for metric in ["precision", "recall", "f1-score", "support"]:
            assert metric in report[cls]
