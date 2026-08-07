"""Regenerates demo/businesses.json from the local Yelp Open Dataset. The output file is
gitignored on purpose - dataset content must not be committed; run once per machine.

Curated to one venue per distinct applicability signature (which of price/logistics/ambience
count as advice), so the demo's business switch always changes the Guide.

Usage:
    ~/.venvs/guide-demo-yelp/bin/python demo/make_businesses.py [--out PATH]

Requires the raw dataset file at <repo root>/yelp/:
    yelp_academic_dataset_business.json
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUSINESS_PATH = ROOT / "yelp" / "yelp_academic_dataset_business.json"
APPLICABILITY_PATH = (Path(__file__).resolve().parent
                       / "artifacts" / "demo_bundle" / "applicability.json")
DEFAULT_OUT = Path(__file__).resolve().parent / "businesses.json"

MIN_REVIEW_COUNT = 80
MAX_NAME_LEN = 28

WANTED_SLOTS = [
    "Restaurants", "Hair Salons", "Auto Repair", "Plumbing",
]


def load_rated_tokens(path=APPLICABILITY_PATH):
    app = json.loads(path.read_text())
    return set(app["rates"])


def cat_tokens(categories):
    return [t.strip() for t in str(categories or "").split(",") if t.strip()]


def find_businesses(rated_tokens, slots=WANTED_SLOTS, path=BUSINESS_PATH):
    found = [None] * len(slots)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if all(found):
                break
            row = json.loads(line)
            name = str(row.get("name") or "").strip()
            if not name or len(name) > MAX_NAME_LEN:
                continue
            if (row.get("review_count") or 0) < MIN_REVIEW_COUNT:
                continue
            categories = row.get("categories")
            toks = cat_tokens(categories)
            if not any(t in rated_tokens for t in toks):
                continue
            for i, slot in enumerate(slots):
                if found[i] is not None:
                    continue
                if slot in toks:
                    found[i] = {"name": name, "categories": categories}
                    break
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                         help=f"output path (default: {DEFAULT_OUT})")
    args = parser.parse_args()

    print(f"Loading rated category tokens from {APPLICABILITY_PATH} ...", flush=True)
    rated_tokens = load_rated_tokens()

    print(f"Scanning {BUSINESS_PATH} for matching businesses ...", flush=True)
    found = find_businesses(rated_tokens)

    filled = [b for b in found if b is not None]
    missing = [WANTED_SLOTS[i] for i, b in enumerate(found) if b is None]
    if missing:
        print(f"warning: could not fill slots: {missing}")

    args.out.write_text(json.dumps(filled, indent=2) + "\n")
    print(f"Wrote {len(filled)} businesses to {args.out}")


if __name__ == "__main__":
    main()
