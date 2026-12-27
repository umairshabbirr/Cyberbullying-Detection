"""Cyberbullying detector: pure Python, no packages to install.

    python detector.py "you are so stupid"     check one message
    python detector.py                          type messages one by one
    python detector.py --csv in.csv out.csv     check every row of a CSV (first column = text)
"""
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

UNSURE_FROM = 0.5      # scores from here up to the threshold are "unsure": a person should look
MODEL_PATH = Path(__file__).resolve().parent / "model" / "model.json"


# ---- Text processing. The same steps are in the web page (template.html): change both together. ----
def normalize(text):
    t = str(text).lower().replace("\u2019", "'")
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)     # links
    t = re.sub(r"@[a-z0-9_]+", " ", t)               # @mentions
    t = re.sub(r"&[a-z0-9]+;", " ", t)               # html codes such as &amp;
    t = re.sub(r"[^a-z0-9' !?*$]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)             # sooooo -> soo
    return re.sub(r" +", " ", t).strip()


def features(text):
    """Words, word pairs, and 3-5 letter pieces (the pieces catch spellings like 'stuupid')."""
    words = re.findall(r"[a-z0-9'*$]+|[!?]+", normalize(text))
    out = ["w:" + w for w in words]
    out += ["w:" + a + " " + b for a, b in zip(words, words[1:])]
    for w in words:
        p = " " + w + " "
        for n in (3, 4, 5):
            out += ["c:" + p[i:i + n] for i in range(len(p) - n + 1)]
    return out


class Detector:
    def __init__(self, path=MODEL_PATH):
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        self.heads, self.bias, self.thresholds = m["heads"], m["bias"], m["thresholds"]
        k = len(self.heads)
        self.vocab = {}
        for i, name in enumerate(m["vocab"]):
            idf = m["idf"][i] / m["idf_scale"]
            self.vocab[name] = (idf, [w / m["w_scale"] for w in m["weights"][i * k:(i + 1) * k]])

    def scores(self, text):
        """Probability for each head, or None when the text has no word the model knows."""
        found = [(self.vocab[f], n) for f, n in Counter(features(text)).items() if f in self.vocab]
        if not found:
            return None
        values = [(1 + math.log(n)) * idf for (idf, _), n in found]
        norm = math.sqrt(sum(v * v for v in values))
        result = {}
        for h, name in enumerate(self.heads):
            z = self.bias[h] + sum(v * w[h] for v, ((_, w), _) in zip(values, found)) / norm
            result[name] = 1 / (1 + math.exp(-max(-500, min(500, z))))
        return result

    def predict(self, text):
        s = self.scores(text)
        if s is None:
            return {"verdict": "cannot tell", "score": 0.0, "types": []}
        flagged = s["bullying"] >= self.thresholds["bullying"]
        types = [h for h in self.heads[1:] if flagged and s[h] >= self.thresholds[h]]
        verdict = "bullying" if flagged else "unsure" if s["bullying"] >= UNSURE_FROM else "not bullying"
        return {"verdict": verdict, "score": round(s["bullying"], 4), "types": types}


def show(detector, text):
    r = detector.predict(text)
    if r["verdict"] == "cannot tell":
        return "CANNOT TELL (no English words the model knows)"
    kinds = " [" + ", ".join(r["types"]) + "]" if r["types"] else ""
    return f"{r['verdict'].upper()}  score {r['score']:.0%}{kinds}"


def check_csv(detector, source, target):
    with open(source, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.reader(f))
    if not rows:
        sys.exit("The CSV file is empty.")
    with open(target, "w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow((rows[0] or ["text"]) + ["verdict", "score", "types"])
        for row in rows[1:]:
            r = detector.predict(row[0] if row else "")
            # A leading ' stops spreadsheet programs from running a message as a formula.
            safe = ["'" + c if c[:1] in ("=", "+", "-", "@") else c for c in row or [""]]
            out.writerow(safe + [r["verdict"], r["score"], " ".join(r["types"])])
    print(f"Checked {len(rows) - 1} rows. Results are in {target}")


def main():
    for stream in (sys.stdout, sys.stdin):           # keeps emoji from crashing old Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args, detector = sys.argv[1:], Detector()
    if args and args[0] == "--csv":
        if len(args) != 3:
            sys.exit("Usage: python detector.py --csv input.csv output.csv")
        check_csv(detector, args[1], args[2])
    elif args:
        print(show(detector, " ".join(args)))
    else:
        print("Type a message and press Enter. Press Enter on an empty line to stop.")
        while True:
            try:
                text = input("> ")
            except EOFError:
                break
            if not text.strip():
                break
            print(show(detector, text))


if __name__ == "__main__":
    main()
