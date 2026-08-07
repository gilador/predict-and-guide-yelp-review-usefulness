"""FastAPI wiring for the Guide demo. All logic lives in guide.py / scoring.py;
this file only shapes requests and responses."""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from guide import ASPECT_ORDER, applicable_aspects, guide_tips, surface_features, tip_kind

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ScoreRequest(BaseModel):
    text: str = Field(max_length=20_000)
    stars: int = Field(ge=1, le=5)
    category: str


def create_app(scorer) -> FastAPI:
    api = FastAPI(title="Guide demo")
    bundle = scorer.bundle
    rates = bundle["applicability"]["rates"]

    @api.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @api.get("/categories")
    def categories():
        toks = sorted(rates, key=lambda t: -rates[t]["reviews"])
        return {"categories": toks,
                "default": "Restaurants" if "Restaurants" in rates else toks[0]}

    @api.post("/score")
    def score(req: ScoreRequest):
        if req.category not in rates:
            raise HTTPException(status_code=400, detail=(
                f"unknown category {req.category!r}; valid: {sorted(rates)}"))
        cov, readable = scorer.coverage(req.text)
        prob = scorer.score(req.text, req.stars)

        applicable = set(applicable_aspects(req.category, bundle))
        if readable:
            aspects = {a: ("not_applicable" if a not in applicable
                           else ("covered" if cov[a] else "missing"))
                       for a in ASPECT_ORDER}
        else:
            aspects = {a: "not_applicable" for a in ASPECT_ORDER}

        surf = surface_features(req.text, scorer.char_len_cap)
        row = {"text": req.text, "categories": req.category, "stars": float(req.stars),
               **{f"asp_{a}": cov[a] for a in ASPECT_ORDER},
               **{k: surf[k] for k in
                  ["word_count", "dollar_count", "digit_count", "sentiment"]}}
        tips = guide_tips(row, bundle["lift"], bundle)
        tip_objs = [{"kind": tip_kind(t, bundle),
                     "aspect": (t.split(":")[0].removeprefix("Cover ").strip()
                                if t.startswith("Cover ") else None),
                     "text": t} for t in tips]
        return {"score": prob, "readable": readable, "aspects": aspects, "tips": tip_objs}

    return api


def app() -> FastAPI:
    """uvicorn factory: uvicorn --factory app:app --port 8100 (run from demo/)."""
    from scoring import Scorer
    return create_app(Scorer())
