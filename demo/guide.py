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


def cat_tokens(s):
    """Port of cell 46: Yelp's comma-separated multi-label string -> a de-duplicated,
    whitespace-stripped, sorted tuple. Case-SENSITIVE on purpose. `None` is treated as missing
    (like the empty string) so a demo caller without a categories field still gets "Unknown" -
    the notebook itself never passes None here, since clean_numeric fills the column upstream."""
    ts = tuple(sorted({t.strip() for t in str(s or "").split(",") if t.strip()}))
    return ts or ("Unknown",)


def applicable_aspects(categories, bundle):
    """Port of cell 46: the aspects the Guide may suggest for this categories string.
    ANY rated token at/above the applicable rate qualifies the aspect."""
    app = bundle["applicability"]
    rates, rmin = app["rates"], app["applicable_rate"]
    ts = [t for t in cat_tokens(categories) if t in rates]
    return [a for a in ASPECT_ORDER if any(rates[t][f"asp_{a}"] >= rmin for t in ts)]


def category_rate(categories, aspect, bundle):
    """Port of cell 46: the best coverage rate any RATED token shows for `aspect`;
    NaN when no token was rated."""
    rates = bundle["applicability"]["rates"]
    ts = [t for t in cat_tokens(categories) if t in rates]
    return max(rates[t][f"asp_{aspect}"] for t in ts) if ts else float("nan")


def guide_tips(row, lift, bundle, max_tips=4):
    """Port of cell 110's guide_tips. `row` is a mapping exposing text, categories, stars,
    word_count, dollar_count, digit_count, sentiment and asp_<a> for the five aspects.
    `lift` maps aspect -> measured lift (quotable rows of the exported lift table).
    Returns 1..max_tips strings, byte-identical to the notebook's."""
    g = bundle["gates"]
    if not sentences(row["text"]):
        return [g["GUIDE_UNREADABLE_TIP"]]

    tips = []
    cats = row.get("categories", "Unknown")
    ok = set(applicable_aspects(cats, bundle))
    gains = [(a, float(lift.get(a, float("nan")))) for a in ASPECT_ORDER
             if a in ok and int(row[f"asp_{a}"]) == 0]
    gains = [(a, v) for a, v in gains if math.isfinite(v) and v > 0]
    for a, v in sorted(gains, key=lambda t: -t[1]):
        rate = category_rate(cats, a, bundle)
        ctx = (f" {rate:.0%} of training reviews of this business's categories mention {a}."
               if math.isfinite(rate) else "")
        tips.append(
            f"Cover {a}: your draft says nothing about {a}.{ctx} When we spliced one real "
            f"sentence about {a} into drafts like yours, our P(useful) rose by {v:+.4f} on "
            f"average over a same-length sentence about something the draft already covered "
            f"(Stage 8.1). That is our model's response to the edit - measured, but not a "
            f"promise of votes.")

    if g["TIP_LENGTH_OK"] and float(row["word_count"]) < g["SHORT_WORDS"]:
        tips.append(
            f"Add detail: this draft is ~{int(row['word_count'])} words, below the "
            f"{g['SHORT_WORDS']}-word lower quartile of our training reviews, where the "
            f"useful-rate is {g['WC_LO_RATE']:.2f} against {g['WC_HI_RATE']:.2f} in the "
            f"longest quartile. Correlational - we did not test lengthening a review.")
    unspecific = (float(row["dollar_count"]) == 0
                  and float(row["digit_count"]) < g["LOW_DIGITS"])
    if g["TIP_SPEC_OK"] and unspecific:
        tips.append(
            f"Be concrete: no prices or numbers here. Training reviews without them are voted "
            f"useful {g['SPEC_C']['rate_a']:.2f} of the time against "
            f"{g['SPEC_C']['rate_b']:.2f} for those that name specifics - $ amounts, wait "
            f"times, quantities, dish or product names. Correlational.")
    if (g["TIP_GENERIC_OK"] and float(row["sentiment"]) >= g["HIGH_SENTIMENT"]
            and unspecific):
        tips.append(
            f"Go beyond generic praise: warmly positive drafts with no specifics are voted "
            f"useful {g['GENERIC_C']['rate_a']:.2f} of the time in training, against "
            f"{g['GENERIC_C']['rate_b']:.2f} for the rest - say what specifically stood out. "
            f"Correlational; Stage 7 (1) prints this run's own strongest words each way.")
    if (g["TIP_GLOW_OK"] and float(row["stars"]) >= g["GLOWING_STARS"]
            and float(row["sentiment"]) >= g["HIGH_SENTIMENT"]):
        tips.append(
            f"Note a specific downside: among {g['GLOWING_STARS']}-star training reviews, the "
            f"uniformly positive ones are voted useful {g['GLOW_C']['rate_a']:.2f} of the "
            f"time against {g['GLOW_C']['rate_b']:.2f} for the rest - one concrete caveat is "
            f"what separates them. Correlational.")

    if not tips:
        return [g["GUIDE_CLEAN_TIP"]]
    return tips[:max_tips]


def tip_kind(tip, bundle):
    """UI badge for a tip string: aspect | correlational | clean | unreadable."""
    g = bundle["gates"]
    if tip == g["GUIDE_UNREADABLE_TIP"]:
        return "unreadable"
    if tip == g["GUIDE_CLEAN_TIP"]:
        return "clean"
    if tip.startswith("Cover "):
        return "aspect"
    return "correlational"
