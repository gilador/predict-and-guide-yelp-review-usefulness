"""Regenerates demo/examples.json from the local Yelp Open Dataset. The output file is
gitignored on purpose - verbatim review text must not be committed (dataset license);
run this once per machine.

Usage:
    ~/.venvs/guide-demo-yelp/bin/python demo/make_examples.py [--out PATH]

Requires the raw dataset files at <repo root>/yelp/:
    yelp_academic_dataset_business.json
    yelp_academic_dataset_review.json
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUSINESS_PATH = ROOT / "yelp" / "yelp_academic_dataset_business.json"
REVIEW_PATH = ROOT / "yelp" / "yelp_academic_dataset_review.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "examples.json"

CATEGORY = "Restaurants"

PRICE_WORDS = ("$", "cost", "price", "paid")
FOOD_WORDS = ("food", "dish", "meal", "menu")
STAFF_WORDS = ("staff", "server", "waiter", "waitress", "service")
ATMOSPHERE_WORDS = ("atmosphere", "ambience", "ambiance", "vibe")

SLOTS = [
    {
        "label": "Short & glowing (5★)",
        "stars": 5, "lo": 8, "hi": 20,
        "match": lambda text, lower: not _has_any(text, lower, PRICE_WORDS),
    },
    {
        "label": "Warm story, no price (5★)",
        "stars": 5, "lo": 35, "hi": 70,
        "match": lambda text, lower: (_has_any(text, lower, FOOD_WORDS)
                                       and _has_any(text, lower, STAFF_WORDS)
                                       and not _has_any(text, lower, PRICE_WORDS)),
    },
    {
        "label": "Angry 1★",
        "stars": 1, "lo": 35, "hi": 70,
        "match": lambda text, lower: _has_any(text, lower, ("server", "service")),
    },
    {
        "label": "Balanced & complete (3★)",
        "stars": 3, "lo": 45, "hi": 90,
        "match": lambda text, lower: (_has_any(text, lower, ATMOSPHERE_WORDS)
                                       and _has_any(text, lower, STAFF_WORDS)
                                       and _has_any(text, lower, PRICE_WORDS)),
    },
]


def _has_any(text, lower, words):
    return any((w in lower) if w != "$" else (w in text) for w in words)


def _word_count(text):
    return len(text.split())


def load_restaurant_business_ids(path=BUSINESS_PATH):
    ids = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if CATEGORY in (row.get("categories") or ""):
                ids.add(row["business_id"])
    return ids


def find_examples(business_ids, path=REVIEW_PATH, slots=SLOTS):
    found = [None] * len(slots)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if all(found):
                break
            row = json.loads(line)
            if row.get("business_id") not in business_ids:
                continue
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            stars = row.get("stars")
            wc = _word_count(text)
            lower = text.lower()
            for i, slot in enumerate(slots):
                if found[i] is not None:
                    continue
                if stars != slot["stars"]:
                    continue
                if not (slot["lo"] <= wc <= slot["hi"]):
                    continue
                if not slot["match"](text, lower):
                    continue
                found[i] = text
                break
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                         help=f"output path (default: {DEFAULT_OUT})")
    args = parser.parse_args()

    print(f"Loading {CATEGORY} business ids from {BUSINESS_PATH} ...", flush=True)
    business_ids = load_restaurant_business_ids()
    print(f"  {len(business_ids):,} {CATEGORY.lower()} business ids", flush=True)

    print(f"Scanning {REVIEW_PATH} for matching reviews ...", flush=True)
    found = find_examples(business_ids)

    missing = [SLOTS[i]["label"] for i, text in enumerate(found) if text is None]
    if missing:
        raise SystemExit(f"could not fill slots: {missing}")

    examples = [
        {"label": slot["label"], "stars": slot["stars"], "category": CATEGORY, "text": text}
        for slot, text in zip(SLOTS, found)
    ]
    args.out.write_text(json.dumps(examples, indent=2) + "\n")
    print(f"Wrote {len(examples)} examples to {args.out}")


if __name__ == "__main__":
    main()
