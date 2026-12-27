import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detector import Detector, check_csv, features, normalize


@pytest.fixture(scope="module")
def detector():
    return Detector()


def test_normalize_cleans_links_mentions_and_stretched_words():
    assert normalize("@Sam SOOOOO bad &amp; sad https://t.co/x") == "soo bad sad"


def test_features_contain_words_pairs_and_letter_pieces():
    found = features("you lose")
    assert {"w:you", "w:lose", "w:you lose", "c:los"} <= set(found)


@pytest.mark.parametrize("text, verdict", [
    ("You are so stupid, nobody likes you", "bullying"),
    ("You are a stuuupid moron", "bullying"),
    ("Great job on the presentation today!", "not bullying"),
    ("I hate homework so much", "not bullying"),
    ("Go back to your country, we don't want you here", "unsure"),
])
def test_verdicts(detector, text, verdict):
    assert detector.predict(text)["verdict"] == verdict


def test_threat_type(detector):
    assert "threat" in detector.predict("I'm going to kill you")["types"]


@pytest.mark.parametrize("text", ["", "\U0001F600", "https://example.com"])
def test_text_without_known_words(detector, text):
    assert detector.predict(text)["verdict"] == "cannot tell"


def test_csv_keeps_rows_and_blocks_formulas(detector, tmp_path):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text('text\n"=1+1 you idiot"\nhello there\n', encoding="utf-8")
    check_csv(detector, source, target)
    rows = list(csv.reader(target.open(encoding="utf-8-sig")))
    assert rows[0] == ["text", "verdict", "score", "types"]
    assert len(rows) == 3 and rows[1][0].startswith("'=")


def test_web_app_contains_the_same_model():
    model = (ROOT / "model" / "model.json").read_text(encoding="utf-8")
    json.loads(model)
    assert model.replace("</", "<\\/") in (ROOT / "START_HERE.html").read_text(encoding="utf-8")
