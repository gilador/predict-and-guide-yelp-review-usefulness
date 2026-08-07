import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import create_app
from test_tips import BUNDLE   # the fixture bundle from Task 3's tests


class FakeScorer:
    bundle = {**BUNDLE, "lift": {"price": 0.0169, "logistics": 0.0016, "ambience": 0.0012},
              "gates": {**BUNDLE["gates"]}, "applicability": BUNDLE["applicability"]}
    char_len_cap = 5000.0

    def coverage(self, text):
        if len(text.split()) < 3:
            return {a: 0 for a in ["food", "service", "price", "logistics", "ambience"]}, False
        return {"food": 1, "service": 1, "price": 0, "logistics": 0, "ambience": 0}, True

    def score(self, text, stars):
        return 0.42


client = TestClient(create_app(FakeScorer()))


def test_categories_sorted_by_reviews():
    r = client.get("/categories")
    assert r.status_code == 200
    body = r.json()
    assert body["categories"][0] == "Restaurants"      # 20000 reviews > 300
    assert body["default"] == "Restaurants"


def test_score_shape_and_statuses():
    r = client.post("/score", json={
        "text": "The tacos were amazing and the staff was lovely to us all night.",
        "stars": 4, "category": "Restaurants"})
    assert r.status_code == 200
    body = r.json()
    assert body["score"] == 0.42
    assert body["readable"] is True
    assert body["aspects"]["food"] == "covered"
    assert body["aspects"]["price"] == "missing"
    kinds = [t["kind"] for t in body["tips"]]
    assert "aspect" in kinds
    price_tip = next(t for t in body["tips"] if t["aspect"] == "price")
    assert price_tip["text"].startswith("Cover price:")


def test_not_applicable_status():
    r = client.post("/score", json={
        "text": "The plumber arrived on time and fixed the leak within the hour.",
        "stars": 5, "category": "Plumbing"})
    body = r.json()
    assert body["aspects"]["food"] == "not_applicable"
    assert body["aspects"]["ambience"] == "not_applicable"


def test_unreadable_draft():
    r = client.post("/score", json={"text": "Great food!", "stars": 5,
                                    "category": "Restaurants"})
    body = r.json()
    assert body["readable"] is False
    assert [t["kind"] for t in body["tips"]] == ["unreadable"]
    assert all(v == "not_applicable" for v in body["aspects"].values())
    assert body["tips"][0]["title"] == "Write a sentence or two"


def test_tips_carry_friendly_fields():
    r = client.post("/score", json={
        "text": "The tacos were amazing and the staff was lovely to us all night.",
        "stars": 4, "category": "Restaurants"})
    tips = r.json()["tips"]
    price = next(t for t in tips if t["aspect"] == "price")
    assert price["title"] == "Say what it cost"
    assert price["example"].startswith("We paid")
    assert "+0.0169" in price["evidence"]          # robust aspect quotes its number
    assert "not a promise of votes" in price["evidence"]
    soft = next(t for t in tips if t["aspect"] in ("logistics", "ambience"))
    assert "no number is quoted" in soft["evidence"]
    assert not any(ch.isdigit() for ch in soft["evidence"].split("score")[0])
    for t in tips:
        assert t["title"] and t["message"]


def test_unknown_category_is_400_with_valid_list():
    r = client.post("/score", json={"text": "Fine.", "stars": 3,
                                    "category": "Basket Weaving"})
    assert r.status_code == 400
    assert "Restaurants" in r.json()["detail"]


def test_validation_bad_stars():
    r = client.post("/score", json={"text": "ok", "stars": 9, "category": "Restaurants"})
    assert r.status_code == 422


def test_score_returns_signals():
    r = client.post("/score", json={
        "text": "We paid $15 for 2 fresh salads! Honestly great value.",
        "stars": 5, "category": "Restaurants"})
    s = r.json()["signals"]
    assert s["words"] == 10 and s["prices"] == 1 and s["numbers"] == 3
    assert s["stars"] == 5 and s["rating_extreme"] == 2
    assert -1.0 <= s["tone"] <= 1.0
    assert s["readable_sentences"] == 2
    assert "sentences" not in s


def test_signals_readable_sentences_zero_for_fragment():
    r = client.post("/score", json={"text": "high prices", "stars": 3,
                                    "category": "Restaurants"})
    s = r.json()["signals"]
    assert s["readable_sentences"] == 0
    assert r.json()["readable"] is False


def test_suggestable_lists_only_positive_lift():
    r = client.post("/score", json={
        "text": "The tacos were amazing and the staff was lovely to us all night.",
        "stars": 4, "category": "Restaurants"})
    assert r.json()["suggestable"] == ["price", "logistics", "ambience"]


def test_score_accepts_full_categories_string():
    r = client.post("/score", json={
        "text": "The pipes were fixed fast and the plumber explained everything clearly.",
        "stars": 5, "categories": "Local Services, Plumbing"})
    assert r.status_code == 200
    body = r.json()
    assert body["aspects"]["food"] == "not_applicable"      # Plumbing: food not advice
    assert body["aspects"]["service"] in ("covered", "missing")


def test_score_unrated_categories_string_all_not_applicable():
    r = client.post("/score", json={
        "text": "A perfectly normal sentence about something with enough words.",
        "stars": 3, "categories": "Basket Weaving, Underwater"})
    assert r.status_code == 200
    assert all(v == "not_applicable" for v in r.json()["aspects"].values())


def test_score_requires_category_or_categories():
    r = client.post("/score", json={"text": "hello there my friend", "stars": 3})
    assert r.status_code == 422


def test_businesses_endpoint():
    if not app_module.BUSINESSES_PATH.exists():
        pytest.skip("businesses.json not generated - run demo/make_businesses.py")
    r = client.get("/businesses")
    bs = r.json()["businesses"]
    assert 3 <= len(bs) <= 10
    assert all(b["name"] and "," in b["categories"] for b in bs)


def test_examples_endpoint():
    if not app_module.EXAMPLES_PATH.exists():
        pytest.skip("examples.json not generated on this machine - run demo/make_examples.py")
    r = client.get("/examples")
    assert r.status_code == 200
    ex = r.json()["examples"]
    assert len(ex) >= 3
    for e in ex:
        assert e["text"] and 1 <= e["stars"] <= 5 and e["category"] and e["label"]


def test_signals_dropped_sentences():
    r = client.post("/score", json={"text": "Great food here! Yum.", "stars": 4,
                                    "category": "Restaurants"})
    s = r.json()["signals"]
    assert s["dropped_sentences"] == 1          # "Yum." is under 3 words
    r2 = client.post("/score", json={"text": "The staff were very friendly to us.",
                                     "stars": 4, "category": "Restaurants"})
    assert r2.json()["signals"]["dropped_sentences"] == 0


def test_page_shows_only_actionable_aspects():
    html = client.get("/").text
    assert "SHOWN_ASPECTS" in html
    assert '"price", "logistics", "ambience"' in html
