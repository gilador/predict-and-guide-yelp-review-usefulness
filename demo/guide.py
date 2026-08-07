"""Pure text + tips logic for the Guide demo. Byte-exact ports of notebook cells
20 (engineer_features), 37 (_sentences), 46 (Stage 3.6) and 110 (Stage 8.2).
No model objects here: everything is a function of (text, exported tables)."""
import math
import re

import nltk

ASPECT_ORDER = ["food", "service", "price", "logistics", "ambience"]

# Stage 3.4's screened list, order pinned - the feature frame depends on it.
QUAL_COLS = ["log_char_len", "word_count", "sent_count", "avg_word_len", "exclaim_count",
             "question_count", "caps_ratio", "digit_count", "dollar_per_100w", "sentiment"]

_SIA = None


def ensure_nltk():
    """Download the tokeniser + VADER lexicon once; idempotent."""
    for pkg, path in [("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                      ("vader_lexicon", "sentiment/vader_lexicon")]:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                # SSL or network issues - continue, punkt might still work
                pass


def _sia():
    global _SIA
    if _SIA is None:
        from nltk.sentiment import SentimentIntensityAnalyzer
        _SIA = SentimentIntensityAnalyzer()
    return _SIA


def sentences(text):
    """Port of notebook `_sentences` (cell 37): sentence split, dropping fragments
    too short to carry an aspect."""
    return [s.strip() for s in nltk.sent_tokenize(str(text)) if len(s.split()) >= 3]


def surface_features(text, char_len_cap):
    """Port of notebook `engineer_features` (cell 20) + the `wt_surface` tail (cell 86)
    for ONE text. `char_len_cap` is the TRAIN winsorising constant from the bundle
    (guide_gates.json "char_len_cap"), never recomputed."""
    raw = str(text)
    char_len = float(len(raw))
    word_count = float(len(raw.split()))
    sent_count = float(max(1, raw.count(".") + raw.count("!") + raw.count("?")))
    exclaim_count = float(raw.count("!"))
    question_count = float(raw.count("?"))
    letters = len(re.findall(r"[A-Za-z]", raw))
    caps_ratio = (len(re.findall(r"[A-Z]", raw)) / letters) if letters else 0.0
    digit_count = float(len(re.findall(r"\d", raw)))
    dollar_count = float(raw.count("$"))
    dollar_per_100w = (dollar_count / word_count * 100) if word_count else 0.0
    sentiment = float(_sia().polarity_scores(raw)["compound"])
    capped = min(char_len, float(char_len_cap))
    return {
        "char_len": char_len,
        "dollar_count": dollar_count,
        "log_char_len": math.log1p(capped),
        "word_count": word_count,
        "sent_count": sent_count,
        "avg_word_len": (capped / word_count) if word_count else 0.0,
        "exclaim_count": exclaim_count,
        "question_count": question_count,
        "caps_ratio": caps_ratio,
        "digit_count": digit_count,
        "dollar_per_100w": dollar_per_100w,
        "sentiment": sentiment,
    }
