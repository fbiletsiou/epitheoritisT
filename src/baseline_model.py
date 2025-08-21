from __future__ import annotations
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def train_baseline(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
    models_dir: str | Path = "models",
) -> Tuple[float, dict, Pipeline]:
    """
    Train a baseline text classifier using TF-IDF features + Multinomial Naive Bayes.
    """
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Expected columns '{label_col}' and '{text_col}' in DataFrame")

    X = df[text_col].astype(str).tolist()
    y = df[label_col].astype(str).str.lower().tolist()

    # train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()), # turns each message into a vector of weights
        ("nb", MultinomialNB()),  # learns how those word weights map to ham vs spam
    ])

    # training the pipeline
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    report = classification_report(y_val, y_pred, output_dict=True)

    # Saving once: the vectorizer and the classifier live inside the pipeline
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, models_dir / "baseline_nb_tfidf.joblib")

    return acc, report, pipe
