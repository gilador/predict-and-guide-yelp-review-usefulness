import math

from guide import ASPECT_ORDER, QUAL_COLS, sentences, surface_features


def test_aspect_order_is_pinned():
    assert ASPECT_ORDER == ["food", "service", "price", "logistics", "ambience"]


def test_qual_cols_are_pinned():
    assert QUAL_COLS == ["log_char_len", "word_count", "sent_count", "avg_word_len",
                         "exclaim_count", "question_count", "caps_ratio", "digit_count",
                         "dollar_per_100w", "sentiment"]


def test_sentences_drops_short_fragments():
    # "Great food!" has 2 words -> dropped; the notebook's UNREADABLE case
    assert sentences("Great food!") == []
    out = sentences("Great food! The service was slow and rude.")
    assert out == ["The service was slow and rude."]


def test_sentences_handles_non_string():
    # port keeps the notebook's str() coercion: str(None) -> "None", 1 word -> dropped
    assert sentences(None) == []


def test_surface_features_counts():
    text = "I paid $15 for 2 tacos! Was it worth it? NOT really."
    f = surface_features(text, char_len_cap=10_000.0)
    assert f["char_len"] == len(text)
    assert f["word_count"] == 12
    assert f["sent_count"] == 3            # one '.', one '!', one '?'
    assert f["exclaim_count"] == 1
    assert f["question_count"] == 1
    assert f["digit_count"] == 3           # '1', '5', '2'
    assert f["dollar_count"] == 1
    assert math.isclose(f["dollar_per_100w"], 1 / 12 * 100)
    assert math.isclose(f["log_char_len"], math.log1p(len(text)))
    assert math.isclose(f["avg_word_len"], len(text) / 12)
    assert -1.0 <= f["sentiment"] <= 1.0


def test_surface_features_caps_ratio():
    f = surface_features("ABC def", char_len_cap=10_000.0)
    assert math.isclose(f["caps_ratio"], 3 / 6)     # 3 caps of 6 letters
    g = surface_features("123 !!!", char_len_cap=10_000.0)
    assert g["caps_ratio"] == 0.0                   # no letters -> fillna(0)


def test_surface_features_cap_applies():
    text = "x" * 100 + " word here now"
    f = surface_features(text, char_len_cap=50.0)
    assert math.isclose(f["log_char_len"], math.log1p(50.0))
    assert math.isclose(f["avg_word_len"], 50.0 / 4)


def test_surface_features_empty_text():
    f = surface_features("", char_len_cap=100.0)
    assert f["word_count"] == 0
    assert f["avg_word_len"] == 0.0
    assert f["dollar_per_100w"] == 0.0
    assert f["sent_count"] == 1            # max(1, ...) floor from the notebook


def test_surface_features_sentiment_direction():
    pos = surface_features("Absolutely wonderful, amazing, delicious!", 10_000.0)
    neg = surface_features("Horrible, disgusting, terrible experience.", 10_000.0)
    assert pos["sentiment"] > neg["sentiment"]
