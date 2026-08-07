import pytest

from guide import applicable_aspects, cat_tokens, category_rate, guide_tips, tip_kind

GATES = {
    "SHORT_WORDS": 42, "WC_LO_RATE": 0.280, "WC_HI_RATE": 0.663,
    "LOW_DIGITS": 2, "HIGH_SENTIMENT": 0.90, "GLOWING_STARS": 5,
    "TIP_LENGTH_OK": True, "TIP_SPEC_OK": True, "TIP_GENERIC_OK": True,
    "TIP_GLOW_OK": False,   # dropped this run - must NEVER fire
    "SPEC_C": {"rate_a": 0.410, "rate_b": 0.561},
    "GENERIC_C": {"rate_a": 0.416, "rate_b": 0.525},
    "GLOW_C": {"rate_a": 0.435, "rate_b": 0.353},
    "GUIDE_UNREADABLE_TIP": "UNREADABLE-SENTINEL",
    "GUIDE_CLEAN_TIP": "CLEAN-SENTINEL",
    "char_len_cap": 5000.0,
}
BUNDLE = {
    "gates": GATES,
    "applicability": {
        "applicable_rate": 0.20,
        "rates": {
            "Restaurants": {"reviews": 20000, "asp_food": 0.80, "asp_service": 0.75,
                            "asp_price": 0.30, "asp_logistics": 0.25, "asp_ambience": 0.35},
            "Plumbing":    {"reviews": 300, "asp_food": 0.01, "asp_service": 0.85,
                            "asp_price": 0.45, "asp_logistics": 0.30, "asp_ambience": 0.02},
        },
    },
}
LIFT = {"price": 0.0169, "logistics": 0.0016, "ambience": 0.0012,
        "service": -0.0084, "food": -0.0127}

LONG_TEXT = ("The tacos were fantastic and the salsa was fresh. "
             "We waited a while but the seats were comfortable. " * 5)


def _row(**over):
    row = {"text": LONG_TEXT, "categories": "Restaurants", "stars": 4.0,
           "word_count": 100.0, "dollar_count": 1.0, "digit_count": 3.0,
           "sentiment": 0.5, "asp_food": 1, "asp_service": 1, "asp_price": 0,
           "asp_logistics": 0, "asp_ambience": 0}
    row.update(over)
    return row


def test_cat_tokens_splits_sorts_dedups():
    assert cat_tokens("Restaurants, Bars,Restaurants") == ("Bars", "Restaurants")
    assert cat_tokens("") == ("Unknown",)
    assert cat_tokens(None) == ("Unknown",)


def test_applicable_aspects_gate():
    assert applicable_aspects("Restaurants", BUNDLE) == \
        ["food", "service", "price", "logistics", "ambience"]
    # Plumbing: food 0.01 and ambience 0.02 are below 0.20 -> not advice
    assert applicable_aspects("Plumbing", BUNDLE) == ["service", "price", "logistics"]
    # unknown token: nothing is applicable
    assert applicable_aspects("Basket Weaving", BUNDLE) == []


def test_category_rate_takes_max_over_tokens():
    assert category_rate("Restaurants, Plumbing", "price", BUNDLE) == pytest.approx(0.45)
    assert category_rate("Basket Weaving", "price", BUNDLE) != category_rate(
        "Restaurants", "price", BUNDLE)


def test_unreadable_returns_only_the_unreadable_tip():
    tips = guide_tips(_row(text="Great food!"), LIFT, BUNDLE)
    assert tips == ["UNREADABLE-SENTINEL"]


def test_aspect_tips_fire_only_positive_lift_applicable_missing():
    tips = guide_tips(_row(), LIFT, BUNDLE)
    aspect_tips = [t for t in tips if t.startswith("Cover ")]
    # price, logistics, ambience missing with positive lift, sorted by lift desc
    assert [t.split(":")[0] for t in aspect_tips] == \
        ["Cover price", "Cover logistics", "Cover ambience"]


def test_negative_lift_aspect_never_tips():
    tips = guide_tips(_row(asp_food=0, asp_service=0), LIFT, BUNDLE)
    assert not any(t.startswith("Cover food") or t.startswith("Cover service") for t in tips)


def test_not_applicable_aspect_never_tips():
    # Plumbing: ambience is missing AND has positive lift, but is not applicable
    tips = guide_tips(_row(categories="Plumbing", asp_ambience=0), LIFT, BUNDLE)
    assert not any(t.startswith("Cover ambience") for t in tips)


def test_dropped_gate_never_fires():
    # TIP_GLOW_OK is False: 5 stars + gushing must not produce the downside tip
    tips = guide_tips(_row(stars=5.0, sentiment=0.95, dollar_count=1.0, digit_count=5.0,
                           asp_price=1, asp_logistics=1, asp_ambience=1), LIFT, BUNDLE)
    assert not any("downside" in t for t in tips)


def test_clean_draft_gets_clean_tip():
    tips = guide_tips(_row(asp_price=1, asp_logistics=1, asp_ambience=1), LIFT, BUNDLE)
    assert tips == ["CLEAN-SENTINEL"]


def test_max_tips_truncates_and_keeps_aspect_tips_first():
    # 3 aspect tips + short + unspecific + generic -> 6 candidates, capped at 4
    tips = guide_tips(_row(word_count=10.0, dollar_count=0.0, digit_count=0.0,
                           sentiment=0.95), LIFT, BUNDLE)
    assert len(tips) == 4
    assert [t.split(":")[0] for t in tips[:3]] == \
        ["Cover price", "Cover logistics", "Cover ambience"]


def test_aspect_tip_quotes_lift_and_rate():
    tips = guide_tips(_row(), LIFT, BUNDLE)
    price_tip = next(t for t in tips if t.startswith("Cover price"))
    assert "+0.0169" in price_tip
    assert "30%" in price_tip   # Restaurants asp_price rate 0.30 -> {rate:.0%}


def test_tip_kind_classification():
    tips = guide_tips(_row(word_count=10.0), LIFT, BUNDLE)
    assert tip_kind(tips[0], BUNDLE) == "aspect"
    assert tip_kind(next(t for t in tips if t.startswith("Add detail")), BUNDLE) \
        == "correlational"
    assert tip_kind("UNREADABLE-SENTINEL", BUNDLE) == "unreadable"
    assert tip_kind("CLEAN-SENTINEL", BUNDLE) == "clean"
