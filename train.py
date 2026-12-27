"""Trains the model again from the files in data/ and rebuilds everything.

    python -m pip install -r requirements.txt
    python train.py

You only need this if you want to retrain. The trained model is already in model/model.json.
"""
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from detector import features

ROOT = Path(__file__).resolve().parent
HEADS = ["bullying", "insult", "threat", "identity_hate", "obscene"]
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
VOCAB_SIZE = 60000

# Neutral sentences about people. Without them the model learns that words such as "gay" or
# "muslim" are themselves abusive, because in the data they appear so often inside insults.
GROUPS = ("gay lesbian bisexual transgender straight muslim christian jewish hindu sikh atheist black white asian "
          "african arab indian mexican pakistani chinese female male disabled blind deaf old young").split()
NEUTRAL = ["i am {}", "i am a {} person", "i am {} and happy", "proud to be {}", "my friend is {}",
           "my {} neighbour is very kind", "she is a {} teacher", "he is a {} doctor",
           "many {} people live in this city", "the {} community held an event", "a book about {} history",
           "{} people deserve respect", "our new classmate is {}", "{} women in business", "{} men in sport"]

# Everyday complaints about things, not people. The word "hate" alone is not bullying.
THINGS = ("mondays|homework|traffic|this weather|exams|maths|waiting|this song|losing|pizza|my alarm clock|winter|"
          "early mornings|slow wifi|spoilers|chemistry|the rain|being late|this game|my job").split("|")
CASUAL = ["i hate {}", "i really hate {} so much", "ugh i hate {}", "{} is killing me", "{} is so stupid lol",
          "{} sucks today", "i love {}", "{} was insane yesterday", "so sick of {}", "{} is the worst",
          "i am dying because of {}", "we should beat them at {}"]


def load(name):
    df = pd.read_csv(ROOT / "data" / f"{name}.csv.gz")
    df["text"] = df["text"].fillna("").astype(str)
    if "toxic" in df:
        df["bullying"] = df[LABELS].max(axis=1)      # abusive in at least one way
    return df


def training_data():
    """Wikipedia comments + tweets + neutral sentences. Tweets have no type labels (left empty)."""
    neutral = [t.format(g) for t in NEUTRAL for g in GROUPS] * 3 + [t.format(x) for t in CASUAL for x in THINGS]
    extra = pd.DataFrame({"text": neutral, **{h: 0 for h in ["bullying"] + LABELS}})
    return pd.concat([load("train"), load("tweets_train"), extra]).reset_index(drop=True)


def logistic(strength=3.0):
    """Logistic regression that works on both old and new scikit-learn (C was renamed to alpha)."""
    names = inspect.signature(LogisticRegression).parameters
    reg = {"alpha": 1 / strength} if "alpha" in names else {"C": strength}
    return LogisticRegression(max_iter=400, class_weight="balanced", **reg)


def best_threshold(y, p):
    prec, rec, cut = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(cut[f1[:-1].argmax()])


def measure(y, p, threshold):
    q = p >= threshold
    return {"Accuracy": accuracy_score(y, q), "Precision": precision_score(y, q, zero_division=0),
            "Recall": recall_score(y, q), "F1": f1_score(y, q), "Macro F1": f1_score(y, q, average="macro"),
            "ROC AUC": roc_auc_score(y, p), "PR AUC": average_precision_score(y, p)}


def fit_head(X, y):
    known = y.notna().to_numpy()
    return logistic().fit(X[known], y[known].astype(int))


def fit(train):
    """Learn on many features, keep the most useful ones, then learn again on those."""
    vec = TfidfVectorizer(analyzer=features, min_df=5, max_features=200000, sublinear_tf=True)
    X = vec.fit_transform(train["text"])
    first = np.abs(np.vstack([fit_head(X, train[h]).coef_[0] for h in HEADS]))
    first /= first.max(axis=1, keepdims=True)
    first[0] *= 2                                    # the main yes/no decision matters most
    keep = np.sort(np.argsort(-first.max(axis=0))[:VOCAB_SIZE])
    vocab = vec.get_feature_names_out()[keep]
    small = TfidfVectorizer(analyzer=features, vocabulary=list(vocab), sublinear_tf=True)
    X = small.fit_transform(train["text"])
    return small, {h: fit_head(X, train[h]) for h in HEADS}


def predict(vec, models, texts):
    X = vec.transform(texts)
    return {h: m.predict_proba(X)[:, 1] for h, m in models.items()}


def export(vec, models, thresholds):
    idf_scale, w_scale = 1000, 1000
    coef = np.vstack([models[h].coef_[0] for h in HEADS]).T
    data = {"heads": HEADS, "bias": [round(float(models[h].intercept_[0]), 4) for h in HEADS],
            "thresholds": {h: round(t, 4) for h, t in thresholds.items()},
            "idf_scale": idf_scale, "w_scale": w_scale, "vocab": vec.get_feature_names_out().tolist(),
            "idf": np.rint(vec.idf_ * idf_scale).astype(int).tolist(),
            "weights": np.rint(coef * w_scale).astype(int).ravel().tolist()}
    text = json.dumps(data, separators=(",", ":"))
    (ROOT / "model").mkdir(exist_ok=True)
    (ROOT / "model" / "model.json").write_text(text, encoding="utf-8")
    page = (ROOT / "template.html").read_text(encoding="utf-8")
    page = page.replace("/*MODEL*/null", text.replace("</", "<\\/"))
    (ROOT / "START_HERE.html").write_text(page, encoding="utf-8")


def main():
    train, val, test = training_data(), load("validation"), load("test")
    tweets = load("tweets_test")
    print(f"Training on {len(train):,} messages. This takes a few minutes.")
    vec, models = fit(train)
    pv = predict(vec, models, val["text"])
    thresholds = {h: best_threshold(val[h], pv[h]) for h in HEADS}
    export(vec, models, thresholds)

    pt, po = predict(vec, models, test["text"]), predict(vec, models, tweets["text"])
    rows = {"Official test set (Wikipedia comments)": measure(test["bullying"], pt["bullying"], thresholds["bullying"]),
            "Official test set (OLID tweets)": measure(tweets["bullying"], po["bullying"], thresholds["bullying"])}
    for h in HEADS[1:]:
        rows["Type: " + h] = measure(test[h], pt[h], thresholds[h])
    table = pd.DataFrame(rows).T.round(3)
    (ROOT / "results").mkdir(exist_ok=True)
    table.to_csv(ROOT / "results" / "final_model.csv")
    print(table.to_string())
    print("Thresholds:", {h: round(t, 3) for h, t in thresholds.items()})
    print("Saved model/model.json and START_HERE.html")


if __name__ == "__main__":
    main()
