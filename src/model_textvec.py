from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split


def choose_output_len_from_percentile(
    texts: List[str],
    percentile: float = 0.95,
) -> int:
    """
    Pick an output sequence length based on a percentile of tokenized message lengths.
    Uses a quick whitespace split as a proxy (good enough to size the layer).
    """
    lengths = [len(t.split()) for t in texts]
    return int(np.percentile(lengths, percentile * 100)) or 1


def build_text_vectorizer(
    max_tokens: int,
    output_len: int,
    standardize: str | None = "lower_and_strip_punctuation",
) -> tf.keras.layers.TextVectorization:
    """
    Create a TextVectorization layer with int output.
    """
    return tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        standardize=standardize,
        output_mode="int",
        output_sequence_length=output_len,
    )


def build_model_textvec_embedding(
    text_vectorizer: tf.keras.layers.TextVectorization,
    vocab_size: int,
    output_len: int,
    embed_dim: int = 128,
) -> tf.keras.Model:
    """
    Functional model:
      Input(str) -> TextVectorization -> Embedding -> GlobalAveragePooling1D
      -> Dense(32, relu) -> Dense(1, sigmoid)
    """
    inputs = tf.keras.layers.Input(shape=(1,), dtype=tf.string, name="text_input")
    x = text_vectorizer(inputs)                                    # [batch, output_len]
    x = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        input_length=output_len,
        embeddings_initializer="uniform",
        name="embedding",
    )(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name="gap")(x)
    x = tf.keras.layers.Dense(32, activation="relu", name="dense")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="out")(x)
    model = tf.keras.Model(inputs, outputs, name="sms_spam_textvec_emb")
    return model


def compile_model(model: tf.keras.Model) -> None:
    """
    Keep it simple and clear. (No label smoothing by default.)
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )


def evaluate_binary_clf(model: tf.keras.Model, X, y, threshold: float = 0.5):
    """
    Predict probabilities on raw text X and compute metrics.
    Ensures inputs are tf.string tensors to match the model's input.
    """
    # Accept list/Series/ndarray; convert to 1D list of str
    if isinstance(X, np.ndarray):
        X_list = X.tolist()
    else:
        X_list = list(X)

    # Use tf.string tensor to avoid NumPy unicode dtypes
    X_tensor = tf.constant([str(t) for t in X_list], dtype=tf.string)
    probs = model.predict(X_tensor, verbose=0).ravel()
    preds = (probs >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds)),
        "recall": float(recall_score(y, preds)),
        "f1-score": float(f1_score(y, preds)),
    }

def train_model_1_textvec(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    max_tokens: int = 5000,
    output_len: int | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    embed_dim: int = 128,
    models_dir: str | Path = "models",
) -> Tuple[tf.keras.Model, Dict[str, float]]:
    """
    Build TextVectorization+Embedding model that consumes raw strings:
      Input(str scalar) -> TextVectorization -> Embedding -> GAP -> Dense -> Sigmoid
    Trains, evaluates, and saves the model. Returns (model, metrics).
    """
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Expected '{text_col}' and '{label_col}' in df")

    # X: list of strings; y: 0/1 ints (accept 'ham'/'spam' or 0/1)
    X: List[str] = df[text_col].astype(str).tolist()

    labels_series = df[label_col]
    if pd.api.types.is_numeric_dtype(labels_series):
        y = labels_series.astype(int).to_numpy()
    else:
        labels_norm = labels_series.astype(str).str.strip().str.lower()
        mapdict = {"ham": 0, "spam": 1, "0": 0, "1": 1}
        mapped = labels_norm.map(mapdict)
        if mapped.isna().any():
            unknown = sorted(labels_norm[mapped.isna()].unique().tolist())
            raise ValueError(
                f"Unknown labels found: {unknown}. Expected 'ham'/'spam' (any case/whitespace) or 0/1."
            )
        y = mapped.astype(int).to_numpy()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Decide sequence length if not given
    if output_len is None:
        output_len = choose_output_len_from_percentile(X_train, 0.95)

    # TextVectorization (fit on TRAIN ONLY to avoid leakage)
    text_vec = build_text_vectorizer(max_tokens=max_tokens, output_len=output_len)
    text_vec.adapt(tf.constant(X_train, dtype=tf.string))

    # Build model: scalar string input (shape=()) avoids awkward 2D string tensors
    inputs = tf.keras.layers.Input(shape=(), dtype=tf.string, name="text_input")
    x = text_vec(inputs)  # -> int sequences [batch, output_len]
    x = tf.keras.layers.Embedding(
        input_dim=text_vec.vocabulary_size(),  # actual vocab size learned during adapt()
        output_dim=embed_dim,
        name="embedding",
    )(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name="gap")(x)
    x = tf.keras.layers.Dense(32, activation="relu", name="dense")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="out")(x)
    model = tf.keras.Model(inputs, outputs, name="sms_spam_textvec_emb")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )

    # Train — feed tf.string tensors (or just pass Python lists; Keras will convert)
    history = model.fit(
        tf.constant(X_train, dtype=tf.string),
        y_train,
        validation_data=(tf.constant(X_val, dtype=tf.string), y_val),
        epochs=5,
        batch_size=32,
        verbose=1,
    )

    # Evaluate
    metrics = evaluate_binary_clf(model, X_val, y_val, threshold=0.5)

    # Save (TextVectorization is inside the model graph)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    model.save(models_dir / "model1_textvec_emb.keras")

    return model, metrics
