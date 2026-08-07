"""FastAPI wiring for the Guide demo. All logic lives in guide.py / scoring.py;
this file only shapes requests and responses."""
import json
from pathlib import Path

import nltk
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from guide import (ASPECT_ORDER, applicable_aspects, guide_tips, sentences,
                    surface_features, tip_kind)

STATIC_DIR = Path(__file__).resolve().parent / "static"
EXAMPLES_PATH = Path(__file__).resolve().parent / "examples.json"
BUSINESSES_PATH = Path(__file__).resolve().parent / "businesses.json"

# Presentation layer: the science stays byte-exact in guide.py (parity-locked);
# these map each raw tip to what the demo panel says. Only price quotes a number -
# it is the one aspect whose lift survived the engine-swap robustness check
# (deck slide 18: "price is the one robust tip").
ROBUST_ASPECTS = {"price"}

FRIENDLY_ASPECT = {
    "price": {
        "title": "Say what it cost",
        "message": "Readers want the damage: what you paid, the bill, or a range.",
        "example": "We paid about $12 each with drinks.",
    },
    "logistics": {
        "title": "Mention parking, waits, or booking",
        "message": "How you got in: parking, the line, reservations, opening hours.",
        "example": "Parking was easy and we waited about ten minutes for a table.",
    },
    "ambience": {
        "title": "Describe the vibe",
        "message": "Noise, seating, lighting - one sentence puts the reader in the room.",
        "example": "Quiet inside, with comfortable booths and warm lighting.",
    },
    "food": {
        "title": "Say what you ordered",
        "message": "Name the dish and how it tasted.",
        "example": "The carnitas tacos were fresh and generous.",
    },
    "service": {
        "title": "Describe the service",
        "message": "Attentive, slow, friendly - say what the staff actually did.",
        "example": "Our server checked on us twice and split the bill without fuss.",
    },
}

FRIENDLY_CORRELATIONAL = [
    ("Add detail:", {
        "title": "Add a little more detail",
        "message": "Short reviews rarely get marked helpful - two or three concrete "
                   "sentences go a long way.",
        "example": None,
    }),
    ("Be concrete:", {
        "title": "Use real numbers",
        "message": "Prices, wait times, quantities - concrete numbers are what "
                   "readers vote for.",
        "example": "We paid $14 total and waited about ten minutes.",
    }),
    ("Go beyond generic praise:", {
        "title": "Say what stood out",
        "message": "\"Amazing!\" tells readers nothing - name the one thing you would "
                   "order again.",
        "example": None,
    }),
    ("Note a specific downside:", {
        "title": "Note one downside",
        "message": "One honest caveat makes the praise believable.",
        "example": None,
    }),
]

FRIENDLY_FIXED = {
    "unreadable": {
        "title": "Write a sentence or two",
        "message": "Give me at least one full sentence and I can tell you what is missing.",
        "example": None,
    },
    "clean": {
        "title": "Nothing to add",
        "message": "This draft already covers everything that applies to this kind of "
                   "business.",
        "example": None,
    },
}


class ScoreRequest(BaseModel):
    text: str = Field(max_length=20_000)
    stars: int = Field(ge=1, le=5)
    category: str | None = None
    categories: str | None = None

    @model_validator(mode="after")
    def _require_category_or_categories(self):
        if not (self.category or self.categories):
            raise ValueError("either 'category' or 'categories' is required")
        return self


def create_app(scorer) -> FastAPI:
    api = FastAPI(title="Guide demo")
    api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    bundle = scorer.bundle
    rates = bundle["applicability"]["rates"]
    gates = bundle["gates"]
    lift = bundle["lift"]
    examples = json.loads(EXAMPLES_PATH.read_text()) if EXAMPLES_PATH.exists() else []
    businesses = json.loads(BUSINESSES_PATH.read_text()) if BUSINESSES_PATH.exists() else []

    def _friendly(kind, aspect, text):
        if kind == "aspect":
            f = dict(FRIENDLY_ASPECT[aspect])
            if aspect in ROBUST_ASPECTS:
                f["evidence"] = (f"Measured: adding one {aspect} sentence raised our "
                                 f"helpfulness score by {lift[aspect]:+.4f} on average - "
                                 f"our one robust tip, but not a promise of votes.")
            else:
                f["evidence"] = ("Readers of similar places often mention this. Our test "
                                 "could not prove it moves the score, so no number is "
                                 "quoted.")
            return f
        if kind in FRIENDLY_FIXED:
            return {**FRIENDLY_FIXED[kind], "evidence": None}
        for prefix, f in FRIENDLY_CORRELATIONAL:
            if text.startswith(prefix):
                f = dict(f)
                if prefix == "Add detail:":
                    f["evidence"] = (f"In our data, the shortest quarter of reviews is "
                                     f"voted helpful {gates['WC_LO_RATE']:.0%} of the "
                                     f"time; the longest, {gates['WC_HI_RATE']:.0%}.")
                elif prefix == "Be concrete:":
                    f["evidence"] = (f"Reviews with no numbers: {gates['SPEC_C']['rate_a']:.0%} "
                                     f"helpful vs {gates['SPEC_C']['rate_b']:.0%} with "
                                     f"specifics.")
                elif prefix == "Go beyond generic praise:":
                    f["evidence"] = (f"Glowing-but-vague reviews: "
                                     f"{gates['GENERIC_C']['rate_a']:.0%} helpful vs "
                                     f"{gates['GENERIC_C']['rate_b']:.0%} for the rest.")
                else:
                    f["evidence"] = (f"Among {gates['GLOWING_STARS']}-star reviews, the "
                                     f"uniformly positive ones do worse in our data "
                                     f"({gates['GLOW_C']['rate_a']:.0%} vs "
                                     f"{gates['GLOW_C']['rate_b']:.0%}).")
                return f
        return {"title": "Tip", "message": text, "example": None, "evidence": None}

    @api.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @api.get("/examples")
    def get_examples():
        return {"examples": examples}

    @api.get("/categories")
    def categories():
        toks = sorted(rates, key=lambda t: -rates[t]["reviews"])
        return {"categories": toks,
                "default": "Restaurants" if "Restaurants" in rates else toks[0]}

    @api.get("/businesses")
    def get_businesses():
        return {"businesses": businesses}

    @api.post("/score")
    def score(req: ScoreRequest):
        full_categories = req.categories if req.categories else None
        if full_categories is None:
            if req.category not in rates:
                raise HTTPException(status_code=400, detail=(
                    f"unknown category {req.category!r}; valid: {sorted(rates)}"))
        cats = full_categories if full_categories is not None else req.category
        cov, readable = scorer.coverage(req.text)
        prob = scorer.score(req.text, req.stars)

        applicable = set(applicable_aspects(cats, bundle))
        if readable:
            aspects = {a: ("not_applicable" if a not in applicable
                           else ("covered" if cov[a] else "missing"))
                       for a in ASPECT_ORDER}
        else:
            aspects = {a: "not_applicable" for a in ASPECT_ORDER}

        surf = surface_features(req.text, scorer.char_len_cap)
        row = {"text": req.text, "categories": cats, "stars": float(req.stars),
               **{f"asp_{a}": cov[a] for a in ASPECT_ORDER},
               **{k: surf[k] for k in
                  ["word_count", "dollar_count", "digit_count", "sentiment"]}}
        tips = guide_tips(row, bundle["lift"], bundle)
        tip_objs = []
        for t in tips:
            kind = tip_kind(t, bundle)
            aspect = (t.split(":")[0].removeprefix("Cover ").strip()
                      if t.startswith("Cover ") else None)
            tip_objs.append({"kind": kind, "aspect": aspect, "text": t,
                              **_friendly(kind, aspect, t)})
        signals = {
            "words": int(surf["word_count"]),
            "readable_sentences": len(sentences(req.text)),
            "prices": int(surf["dollar_count"]),
            "numbers": int(surf["digit_count"]),
            "tone": round(float(surf["sentiment"]), 2),
            "stars": req.stars,
            "rating_extreme": abs(req.stars - 3),
            "dropped_sentences": max(0, len(nltk.sent_tokenize(str(req.text))) - len(sentences(req.text))),
        }
        suggestable = [a for a in ASPECT_ORDER if bundle["lift"].get(a, 0) > 0]
        return {"score": prob, "readable": readable, "aspects": aspects, "tips": tip_objs,
                "signals": signals, "suggestable": suggestable}

    return api


def app() -> FastAPI:
    """uvicorn factory: uvicorn --factory app:app --port 8100 (run from demo/)."""
    from scoring import Scorer
    return create_app(Scorer())
