"""Tag Indonesian sentences with the trained model.

Usage:
    python predict.py "Saya membeli tiga buku baru di toko dekat kampus kemarin."
    python predict.py            # runs a few built-in example sentences

Needs the files written by the notebook: models/best_pos_model.keras and models/vocab.json
"""
import json
import re
import sys

import numpy as np
from tensorflow import keras

UNK = 1


def shape(w):
    s = re.sub("[A-Z]", "X", w)
    s = re.sub("[a-z]", "x", s)
    s = re.sub("[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1", s)


def token_features(w):
    lw = w.lower()
    return dict(word=lw, p2=lw[:2], p3=lw[:3], s2=lw[-2:], s3=lw[-3:], shape=shape(w))


def load(model_path="models/best_pos_model.keras", vocab_path="models/vocab.json"):
    meta = json.load(open(vocab_path, encoding="utf-8"))
    return keras.models.load_model(model_path, compile=False), meta


def tag(text, model, meta):
    tokens = re.findall(r"\w+(?:[-']\w+)*|[^\w\s]", text)
    x = {k: np.array([[meta["vocabs"][k].get(token_features(w)[k], UNK) for w in tokens]], dtype="int32")
         for k in meta["features"]}
    probs = np.asarray(model.predict_on_batch(x))[0]
    return [(w, meta["tags"][i], float(p)) for w, i, p in zip(tokens, probs.argmax(-1), probs.max(-1))]


if __name__ == "__main__":
    model, meta = load()
    sentences = sys.argv[1:] or ["Anto bisa makan apa saja?",
                                 "Saya membeli tiga buku baru di toko dekat kampus kemarin."]
    for s in sentences:
        print(s)
        print("  " + "  ".join(f"{w}/{t}" for w, t, _ in tag(s, model, meta)))
