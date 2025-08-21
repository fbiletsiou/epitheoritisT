"""

import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 120

def load_artifacts(model_path="models/spam_model.keras", tok_path="models/tokenizer.json", classes_path="models/label_classes.json"):
    model = tf.keras.models.load_model(model_path)
    with open(tok_path, "r") as f:
        tok_json = f.read()
    tokenizer = tokenizer_from_json(tok_json)
    with open(classes_path, "r") as f:
        classes = json.load(f)
    return model, tokenizer, classes

def predict_texts(texts):
    model, tokenizer, classes = load_artifacts()
    seqs = tokenizer.texts_to_sequences(texts)
    pads = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")
    probs = model.predict(pads)
    labels = (probs >= 0.5).astype(int).ravel()
    decoded = [classes[i] for i in labels]
    return list(zip(texts, decoded, probs.ravel().tolist()))

if __name__ == "__main__":
    examples = [
        "WIN a FREE holiday now!!! Call 09050000321",
        "Hey, are we still on for lunch at 12?"
    ]
    for text, label, prob in predict_texts(examples):
        print(f"{text!r} -> {label} (p={prob:.3f})")
"""
