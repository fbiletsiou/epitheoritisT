import os
import json
import argparse
import numpy as np
from pathlib import Path


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.baseline_model import train_baseline
from src.data_prep import prepare_data_from_df
from src.model_textvec import train_model_1_textvec
from src.utils import load_data

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sms_spam.csv"


"""

def build_model(num_words=20000, embed_dim=64, max_len=120, dropout=0.2):
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=num_words, output_dim=embed_dim, input_length=max_len),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def save_artifacts(model, tokenizer, label_encoder, out_dir="models"):
    os.makedirs(out_dir, exist_ok=True)
    # model
    model.save(os.path.join(out_dir, "spam_model.keras"))
    # tokenizer
    tok_json = tokenizer.to_json()
    with open(os.path.join(out_dir, "tokenizer.json"), "w") as f:
        f.write(tok_json)
    # label encoder classes
    with open(os.path.join(out_dir, "label_classes.json"), "w") as f:
        json.dump(label_encoder.classes_.tolist(), f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sms_spam.csv", help="Path to CSV with columns: label,text")
    parser.add_argument("--num_words", type=int, default=20000)
    parser.add_argument("--max_len", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--models_dir", default="models")
    args = parser.parse_args()

    texts, labels = load_data(args.data)
    (X_train, y_train), (X_val, y_val), tokenizer, le = prepare_data(
        texts, labels, num_words=args.num_words, max_len=args.max_len
    )

    model = build_model(num_words=args.num_words, max_len=args.max_len)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True, monitor="val_accuracy")
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation accuracy: {val_acc:.4f}")

    save_artifacts(model, tokenizer, le, out_dir=args.models_dir)

if __name__ == "__main__":
    main()
"""

if __name__ == "__main__":
    df = load_data(str(DATA_PATH))
    # ======================

    acc, report, pipe = train_baseline(
        df,
        text_col="text",
        label_col="label",
        test_size=0.2,
        random_state=42,
        models_dir=BASE_DIR / "models",
    )
    print(f"[Baseline] TF-IDF + Naive Bayes accuracy: {acc:.4f}")

    for cls in ("ham", "spam"):
        if cls in report:
            p = report[cls]["precision"]; r = report[cls]["recall"]; f1 = report[cls]["f1-score"]
            print(f"  {cls:>4}  precision={p:.3f} recall={r:.3f} f1={f1:.3f}")


    #  =====================

    (X_train, y_train), (X_val, y_val), tokenizer, le = prepare_data_from_df(
        df,
        text_col="text",
        label_col="label",
        label_enc_col="label_enc",
        num_words=20000,
        max_len=120,
    )

    print(X_train.shape, y_train.shape, X_val.shape, y_val.shape)


    # ---- Model 1: TextVectorization + Embedding ----
    model1, metrics1 = train_model_1_textvec(
        df,
        text_col="text",
        label_col="label",
        max_tokens=5000,
        output_len=120,
        models_dir=BASE_DIR / "models",
    )
    print("[Model 1] metrics:", metrics1)