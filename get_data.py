"""Gets the tweet data that is not stored in this repository.

    python get_data.py

Downloads the OLID tweets (TweetEval version). If you have put Kaggle's cyberbullying_tweets.csv
in data/, it is also prepared for the dataset comparison in the notebook.
"""
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SOURCE = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive/{}_{}.txt"


def lines(split, kind):
    with urlopen(SOURCE.format(split, kind), timeout=60) as r:
        return r.read().decode("utf-8").removesuffix("\n").split("\n")


def main():
    for split, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        text, labels = lines(split, "text"), [int(x) for x in lines(split, "labels")]
        if len(text) != len(labels):
            raise SystemExit(f"The {split} texts and labels do not line up: {len(text)} and {len(labels)}.")
        pd.DataFrame({"text": text, "bullying": labels}).to_csv(DATA / f"tweets_{name}.csv.gz", index=False)
        print(f"tweets_{name}.csv.gz: {len(text):,} tweets")

    kaggle = DATA / "cyberbullying_tweets.csv"
    if kaggle.exists():
        pd.read_csv(kaggle).to_csv(DATA / "original_kaggle_dataset.csv.gz", index=False)
        print("original_kaggle_dataset.csv.gz: ready")


if __name__ == "__main__":
    main()
