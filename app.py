"""

import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 120

@st.cache_resource
def load_model_and_tokenizer():
    model = tf.keras.models.load_model("models/spam_model.keras")
    with open("models/tokenizer.json", "r") as f:
        tok = tokenizer_from_json(f.read())
    with open("models/label_classes.json", "r") as f:
        classes = json.load(f)
    return model, tok, classes

st.title("SMS Spam Detector (TensorFlow)")
user_text = st.text_area("Paste an SMS to classify:", value="You have WON a prize! Click to claim.")
if st.button("Predict"):
    model, tokenizer, classes = load_model_and_tokenizer()
    seq = tokenizer.texts_to_sequences([user_text])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    prob = float(model.predict(pad)[0][0])
    label_idx = int(prob >= 0.5)
    label = classes[label_idx]
    st.write(f"**Prediction:** {label}  \n**Spam probability:** {prob:.3f}")
"""
