# Guide Demo Web App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local FastAPI + static-HTML web app that scores a review draft live as the user types, shows missing aspects, and emits the notebook's Guide tips — the in-class demo of the Guide loop.

**Architecture:** One new notebook export cell writes a `demo_bundle/` of artifacts (joblib model, centroids, thresholds, lift table, applicability rates, gate constants, reference drafts). The app is three Python modules — `guide.py` (pure text + tips logic, no models), `scoring.py` (bundle loading + MiniLM coverage + YelpBERT encoding + predict), `app.py` (FastAPI wiring) — plus one static HTML page. Tips and features are byte-exact ports of notebook cells 20/37/46/86/110, verified by a parity test against 3 reference drafts exported with notebook scores.

**Tech Stack:** Python 3.11+, FastAPI, uvicorn, sentence-transformers (`all-MiniLM-L6-v2`), transformers (fine-tuned ModernBERT checkpoint), scikit-learn (joblib-loaded `CalibratedClassifierCV`), nltk (punkt + VADER), vanilla JS frontend.

**Spec:** `docs/superpowers/specs/2026-08-07-guide-demo-app-design.md`

## Global Constraints

- Engine is the Stage 6.5c write-time scorer: `final` = YelpBERT[text+surface+rating] + HGB [tuned+isotonic]. Never load or port the SBERT `sb_final` chain.
- Aspect order is fixed: `["food", "service", "price", "logistics", "ambience"]`.
- `QUAL_COLS` order is fixed: `['log_char_len', 'word_count', 'sent_count', 'avg_word_len', 'exclaim_count', 'question_count', 'caps_ratio', 'digit_count', 'dollar_per_100w', 'sentiment']`.
- Feature frame column names: `yelpbert_0` … `yelpbert_767`, then `stars`, `rating_extreme`, then the 10 QUAL_COLS — but ALWAYS reorder through the exported `feature_columns.json`, never assume.
- YelpBERT encoding: masked MEAN pooling over `last_hidden_state`, `max_length=256`, truncation+padding on. No CLS, no pooler.
- Tip strings must be byte-identical to notebook cell 110 (the parity test compares them with `==`).
- `rating_extreme = abs(stars - 3)`.
- Sentence rule: NLTK `sent_tokenize`, drop fragments with fewer than 3 words. Zero sentences = UNREADABLE, never "covers nothing".
- `demo/artifacts/` is gitignored; the app must fail at startup with the exact missing path if artifacts are absent.
- All demo code lives under `demo/`; tests under `demo/tests/`; run tests as `python -m pytest demo/tests -v` from the repo root.
- Commit after every task with a conventional-commit message.

---

### Task 1: Notebook export cell (Stage 8.4-demo)

Do this task FIRST: the user must run it on Colab (slow, human-in-the-loop) while the rest of the plan proceeds. Nothing else in this plan edits the notebook.

**Files:**
- Modify: `yelp_usefulness_project.ipynb` (append one code cell at the very end)

**Interfaces:**
- Produces (on Colab, after the user runs it): `CACHE_DIR/demo_bundle/` containing `final.joblib`, `feature_columns.json`, `aspect_centroids.npz`, `aspects.json`, `lift_table.json`, `applicability.json`, `guide_gates.json`, `reference_drafts.json`, `manifest.json`. The user copies `demo_bundle/` AND the `ftd_modernbert_200k_seed42/` checkpoint dir into `demo/artifacts/`.

- [ ] **Step 1: Append the export cell to the notebook**

Use the NotebookEdit tool (mode `insert`, `cell_type: "code"`, after the last cell) on `yelp_usefulness_project.ipynb` with exactly this source:

```python
# === Stage 8.4-demo - EXPORT the demo bundle for the live web app ==========================
# Everything the demo app needs that is not pip-installable, written to ONE folder on Drive.
# Run AFTER a full Run All (needs: final/full_sb from 6.5c, ASPECT_THRESHOLDS from 3.5,
# CAT_RATES from 3.6, GUIDE_* from 8.2, _loop_score from 8.3). Copy demo_bundle/ plus the
# ftd_modernbert_200k_seed42/ checkpoint dir into the repo's demo/artifacts/ on the laptop.
import json, joblib
import sklearn, transformers as _tr, sentence_transformers as _st

_need = ["final", "full_sb", "ASPECT_THRESHOLDS", "CAT_RATES", "GUIDE_LIFT_TABLE",
         "GUIDE_LIFT", "guide_tips", "_loop_score", "_CAP", "SHORT_WORDS", "ASPECT_UNREADABLE"]
_miss = [n for n in _need if n not in globals()]
assert not _miss, f"missing {_miss} - run the whole notebook first, then this cell"
assert "yelpbert_0" in full_sb.columns, (
    "full_sb is not the 6.5c write-time frame - run cell 6.5c ADOPT before exporting")

DEMO_DIR = CACHE_DIR / "demo_bundle"
DEMO_DIR.mkdir(parents=True, exist_ok=True)

# 1. the fitted calibrated model + the exact column order its ColumnTransformer selects from
joblib.dump(final, DEMO_DIR / "final.joblib")
(DEMO_DIR / "feature_columns.json").write_text(json.dumps(list(full_sb.columns)))

# 2. aspect detector: centroids (unit-norm 384-d) + seeds + fitted thresholds
_cent_out = aspect_centroids(_enc)
np.savez(DEMO_DIR / "aspect_centroids.npz", **_cent_out)
(DEMO_DIR / "aspects.json").write_text(json.dumps({
    "order": ASPECT_ORDER,
    "seeds": ASPECTS,
    "thresholds": {a: float(t) for a, t in ASPECT_THRESHOLDS.items()},
    "min_sentence_words": 3}))

# 3. the Guide's measured lift table (Stage 8.2)
(DEMO_DIR / "lift_table.json").write_text(
    GUIDE_LIFT_TABLE.reset_index()
    .rename(columns={GUIDE_LIFT_TABLE.index.name or "index": "aspect"})
    .to_json(orient="records"))

# 4. applicability: per category token, readable-TRAIN review count + per-aspect rates
(DEMO_DIR / "applicability.json").write_text(json.dumps({
    "applicable_rate": APPLICABLE_RATE,
    "min_cat_reviews": MIN_CAT_REVIEWS,
    "rates": {tok: {c: (int(row[c]) if c == "reviews" else float(row[c]))
                    for c in CAT_RATES.columns}
              for tok, row in CAT_RATES.iterrows()}}))

# 5. correlational-tip gates, fixed strings, and the surface-feature cap
(DEMO_DIR / "guide_gates.json").write_text(json.dumps({
    "SHORT_WORDS": int(SHORT_WORDS), "WC_LO_RATE": WC_LO_RATE, "WC_HI_RATE": WC_HI_RATE,
    "LOW_DIGITS": LOW_DIGITS, "HIGH_SENTIMENT": HIGH_SENTIMENT,
    "GLOWING_STARS": GLOWING_STARS,
    "TIP_LENGTH_OK": bool(TIP_LENGTH_OK), "TIP_SPEC_OK": bool(TIP_SPEC_OK),
    "TIP_GENERIC_OK": bool(TIP_GENERIC_OK), "TIP_GLOW_OK": bool(TIP_GLOW_OK),
    "SPEC_C": SPEC_C, "GENERIC_C": GENERIC_C, "GLOW_C": GLOW_C,
    "GUIDE_UNREADABLE_TIP": GUIDE_UNREADABLE_TIP, "GUIDE_CLEAN_TIP": GUIDE_CLEAN_TIP,
    "char_len_cap": float(_CAP)}))

# 6. three reference drafts scored end-to-end through the ADOPTED engine, for the parity test
_val_ok = df[(df["split"] == "val")
             & ~ASPECT_UNREADABLE.reindex(df.index).fillna(False).astype(bool)]
_refs = _val_ok.sample(3, random_state=SEED)
_ref_scores = _loop_score(list(_refs.index), list(_refs["text"]))
_ref_out = []
for (_i, _r), _s in zip(_refs.iterrows(), _ref_scores):
    _ref_out.append({
        "text": _r["text"], "stars": float(_r["stars"]),
        "rating_extreme": float(_r["rating_extreme"]), "categories": _r["categories"],
        "coverage": {a: int(_r[f"asp_{a}"]) for a in ASPECT_ORDER},
        "tips": guide_tips(_r, GUIDE_LIFT),
        "score": float(_s)})
(DEMO_DIR / "reference_drafts.json").write_text(json.dumps(_ref_out, indent=1))

# 7. manifest: library versions (joblib pickles are sklearn-version-sensitive) + engine id
(DEMO_DIR / "manifest.json").write_text(json.dumps({
    "sklearn": sklearn.__version__, "transformers": _tr.__version__,
    "sentence_transformers": _st.__version__, "numpy": np.__version__,
    "pandas": pd.__version__, "torch": torch.__version__,
    "checkpoint_dir": FTD_MODEL_DIR.name, "max_len": int(MAX_LEN), "seed": int(SEED),
    "engine": "write-time YelpBERT[text+surface+rating]+HGB [tuned+isotonic] (6.5c)"}))

print("demo bundle written to", DEMO_DIR)
for p in sorted(DEMO_DIR.iterdir()):
    print(f"  {p.name:26s} {p.stat().st_size / 1024:,.0f} KB")
```

- [ ] **Step 2: Verify the notebook is still valid JSON with one more cell**

Run: `python3 -c "import json; nb = json.load(open('yelp_usefulness_project.ipynb')); print(len(nb['cells']), 'cells; last cell starts:', ''.join(nb['cells'][-1]['source'])[:60])"`
Expected: cell count is one higher than before the edit, and the last cell starts with `# === Stage 8.4-demo`.

- [ ] **Step 3: Commit**

```bash
git add yelp_usefulness_project.ipynb
git commit -m "feat: Stage 8.4-demo export cell - demo bundle for the live guide app"
```

- [ ] **Step 4: Tell the user to run it (human-in-the-loop, do not wait)**

Report to the user: "The export cell is in the notebook. On Colab: Run All, then run the last cell (Stage 8.4-demo), then copy `text_mining_final/demo_bundle/` and `text_mining_final/ftd_modernbert_200k_seed42/` from Drive into `demo/artifacts/` on this laptop." Continue with Task 2 immediately — Tasks 2, 3, 5 and 6 need no artifacts.

---

### Task 2: Scaffold + pure text functions (`sentences`, `surface_features`)

**Files:**
- Create: `demo/guide.py`
- Create: `demo/requirements.txt`
- Create: `demo/tests/conftest.py`
- Create: `demo/tests/test_guide.py`
- Modify: `.gitignore` (add `demo/artifacts/`)

**Interfaces:**
- Produces: `ASPECT_ORDER: list[str]`, `QUAL_COLS: list[str]`, `ensure_nltk() -> None`, `sentences(text: str) -> list[str]`, `surface_features(text: str, char_len_cap: float) -> dict[str, float]` (keys: the 10 QUAL_COLS plus `char_len` and `dollar_count`). Tasks 3–7 import these.

- [ ] **Step 1: Write `demo/requirements.txt`**

```
fastapi
uvicorn
pydantic>=2
sentence-transformers
transformers>=4.48
torch
scikit-learn
pandas
numpy
nltk
joblib
pytest
httpx
```

Note for the engineer: `scikit-learn` is deliberately unpinned here; Task 4 enforces the version against the bundle's `manifest.json` at load time, and `demo/README.md` (Task 7) tells the user to install the matching version.

- [ ] **Step 2: Add the artifacts dir to `.gitignore`**

Append to the repo-root `.gitignore`:

```
demo/artifacts/
```

- [ ] **Step 3: Write `demo/tests/conftest.py`**

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `import guide` work

from guide import ensure_nltk  # noqa: E402

ensure_nltk()
```

- [ ] **Step 4: Write the failing tests**

`demo/tests/test_guide.py`:

```python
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
```

- [ ] **Step 5: Run tests to verify they fail**

Run: `python -m pytest demo/tests/test_guide.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'guide'` (or ImportError on the names).

- [ ] **Step 6: Write `demo/guide.py` (part 1 — constants + text functions)**

```python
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
            nltk.download(pkg, quiet=True)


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
```

Port notes the engineer must respect (from the notebook source, do not "improve"):
- `sent_count` counts `.` `!` `?` characters with a floor of 1 — it is NOT the punkt count.
- `caps_ratio` divides by letters only and is 0 when there are no letters.
- `avg_word_len` and `log_char_len` use the CAPPED char_len; `avg_word_len` is 0 when `word_count` is 0.
- pandas `.str.count("!")` counts characters, so `raw.count("!")` is the correct port; `.str.count(r"\d")` counts regex matches, so `re.findall` is the correct port.

- [ ] **Step 7: Run tests to verify they pass**

Run: `python -m pytest demo/tests/test_guide.py -v`
Expected: ALL PASS.

- [ ] **Step 8: Commit**

```bash
git add demo/guide.py demo/requirements.txt demo/tests/ .gitignore
git commit -m "feat: demo scaffold + exact ports of the surface features and sentence rule"
```

---

### Task 3: Tips logic port (`cat_tokens`, `applicable_aspects`, `category_rate`, `guide_tips`)

**Files:**
- Modify: `demo/guide.py` (append)
- Create: `demo/tests/test_tips.py`

**Interfaces:**
- Consumes: `sentences`, `ASPECT_ORDER` from Task 2.
- Produces: `cat_tokens(s: str) -> tuple[str, ...]`, `applicable_aspects(categories: str, bundle: dict) -> list[str]`, `category_rate(categories: str, aspect: str, bundle: dict) -> float`, `guide_tips(row: dict, lift: dict[str, float], bundle: dict, max_tips: int = 4) -> list[str]`, `tip_kind(tip: str, bundle: dict) -> str`.
- The `bundle` dict shape (built by Task 4's loader, faked in tests here):
  `{"applicability": {"applicable_rate": float, "rates": {token: {"reviews": int, "asp_food": float, ...}}}, "gates": {<guide_gates.json contents>}}`.
- The `row` dict must expose: `text`, `categories`, `stars`, `word_count`, `dollar_count`, `digit_count`, `sentiment`, and `asp_<aspect>` (0/1) for the five aspects.

- [ ] **Step 1: Write the failing tests**

`demo/tests/test_tips.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest demo/tests/test_tips.py -v`
Expected: FAIL — ImportError on `cat_tokens` etc.

- [ ] **Step 3: Append the tips port to `demo/guide.py`**

The tip strings below are copied character-for-character from notebook cell 110 (only the constants become lookups into `gates`). Do not rewrap, rephrase, or "fix" punctuation — the parity test compares with `==`.

```python
def cat_tokens(s):
    """Port of cell 46: Yelp's comma-separated multi-label string -> a de-duplicated,
    whitespace-stripped, sorted tuple. Case-SENSITIVE on purpose."""
    ts = tuple(sorted({t.strip() for t in str(s).split(",") if t.strip()}))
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
```

Line-join check the engineer MUST do: the notebook builds each tip from adjacent f-string literals, so the runtime string has exactly the spaces the literals carry at their joins. After writing the port, print the notebook's `guide_tips` source and compare it fragment by fragment with the port:

```bash
python3 -c "
import json
nb = json.load(open('yelp_usefulness_project.ipynb'))
cell = next(c for c in nb['cells'] if 'def guide_tips' in ''.join(c['source']))
print(''.join(cell['source']))" | less
```

One wrong space fails the Task 7 parity test, which is the backstop.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest demo/tests/test_tips.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Run the whole demo suite**

Run: `python -m pytest demo/tests -v`
Expected: ALL PASS.

- [ ] **Step 6: Commit**

```bash
git add demo/guide.py demo/tests/test_tips.py
git commit -m "feat: byte-exact port of guide_tips and the Stage 3.6 applicability rule"
```

---

### Task 4: Scoring engine (`demo/scoring.py`)

**Files:**
- Create: `demo/scoring.py`
- Create: `demo/tests/test_scoring.py`

**Interfaces:**
- Consumes: `ASPECT_ORDER`, `QUAL_COLS`, `sentences`, `surface_features`, `ensure_nltk` from `guide.py`.
- Produces:
  - `ARTIFACTS_DIR: Path` (= `demo/artifacts`), `BUNDLE_DIR: Path` (= `demo/artifacts/demo_bundle`)
  - `load_bundle(artifacts_dir: Path) -> dict` — the dict Task 3's functions consume, with keys `gates`, `applicability`, plus `lift: dict[str, float]` (quotable rows only), `aspects` (order/thresholds/min words), `feature_columns: list[str]`, `manifest: dict`, `reference_drafts: list[dict]`.
  - `class Scorer` with `Scorer(artifacts_dir: Path)`, `.coverage(text: str) -> tuple[dict[str, int], bool]` (per-aspect 0/1, readable flag), `.score(text: str, stars: float) -> float`, `.char_len_cap: float`, `.bundle: dict`.
- Tests requiring artifacts are marked `@needs_artifacts` and SKIP when `demo/artifacts/demo_bundle` is absent.

- [ ] **Step 1: Write the failing tests**

`demo/tests/test_scoring.py`:

```python
import json
from pathlib import Path

import pytest

from scoring import BUNDLE_DIR, Scorer, load_bundle

needs_artifacts = pytest.mark.skipif(
    not BUNDLE_DIR.exists(),
    reason="demo bundle not present - run the Stage 8.4-demo notebook cell and copy "
           "demo_bundle/ + the checkpoint into demo/artifacts/")


def test_load_bundle_missing_dir_names_the_path(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        load_bundle(tmp_path / "nowhere")
    assert "demo_bundle" in str(e.value)


def test_load_bundle_rejects_sklearn_minor_mismatch(tmp_path):
    import sklearn
    bdir = tmp_path / "demo_bundle"
    bdir.mkdir(parents=True)
    parts = sklearn.__version__.split(".")
    wrong = f"{parts[0]}.{int(parts[1]) + 1}.0"
    (bdir / "manifest.json").write_text(json.dumps({"sklearn": wrong}))
    with pytest.raises(RuntimeError) as e:
        load_bundle(tmp_path)
    assert wrong in str(e.value) and sklearn.__version__ in str(e.value)


@needs_artifacts
def test_bundle_shape():
    b = load_bundle(BUNDLE_DIR.parent)
    assert b["aspects"]["order"] == ["food", "service", "price", "logistics", "ambience"]
    assert len(b["feature_columns"]) == 780
    assert b["feature_columns"][0] == "yelpbert_0"
    assert set(b["lift"]) <= set(b["aspects"]["order"])
    assert all(k in b["gates"] for k in
               ["SHORT_WORDS", "GUIDE_UNREADABLE_TIP", "GUIDE_CLEAN_TIP", "char_len_cap"])
    assert len(b["reference_drafts"]) == 3


@pytest.fixture(scope="module")
def scorer():
    if not BUNDLE_DIR.exists():
        pytest.skip("demo bundle not present")
    return Scorer(BUNDLE_DIR.parent)


@needs_artifacts
def test_coverage_unreadable(scorer):
    cov, readable = scorer.coverage("Great food!")
    assert readable is False
    assert cov == {a: 0 for a in ["food", "service", "price", "logistics", "ambience"]}


@needs_artifacts
def test_coverage_detects_an_obvious_aspect(scorer):
    cov, readable = scorer.coverage(
        "The staff were attentive and our server was very friendly to us.")
    assert readable is True
    assert cov["service"] == 1


@needs_artifacts
def test_score_is_probability_and_deterministic(scorer):
    text = ("The tacos were fantastic and the salsa was fresh. "
            "We paid $12 each and waited about ten minutes for a table.")
    s1 = scorer.score(text, stars=4)
    s2 = scorer.score(text, stars=4)
    assert 0.0 < s1 < 1.0
    assert s1 == pytest.approx(s2, abs=1e-9)


@needs_artifacts
def test_score_moves_with_the_text(scorer):
    short = scorer.score("It was fine I guess overall.", stars=4)
    rich = scorer.score(
        "The carnitas tacos were outstanding and the homemade salsa was fresh. "
        "Dinner for two came to $34 with drinks. We waited fifteen minutes for a table "
        "on a Friday night, and the staff checked on us twice. The patio is quiet "
        "and well lit.", stars=4)
    assert rich != short
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest demo/tests/test_scoring.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'scoring'`.

- [ ] **Step 3: Write `demo/scoring.py`**

```python
"""Model-side of the Guide demo: bundle loading, MiniLM aspect coverage, YelpBERT draft
encoding, and the calibrated write-time score. Ports of notebook cells 37 (detect_aspects,
one draft at a time), 70 (encode_meanpool) and 86 (SCORE_ARMS/ENCODE_DRAFTS)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from guide import ASPECT_ORDER, QUAL_COLS, ensure_nltk, sentences, surface_features

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BUNDLE_DIR = ARTIFACTS_DIR / "demo_bundle"


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run the Stage 8.4-demo cell on Colab, then copy "
            f"Drive:text_mining_final/demo_bundle/ and the ftd_modernbert_* checkpoint "
            f"dir into {ARTIFACTS_DIR}/")
    return path


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    bdir = _require(Path(artifacts_dir) / "demo_bundle")
    manifest = json.loads(_require(bdir / "manifest.json").read_text())

    import sklearn
    want, have = manifest.get("sklearn", ""), sklearn.__version__
    if want.split(".")[:2] != have.split(".")[:2]:
        raise RuntimeError(
            f"scikit-learn {have} installed but the bundle was written with {want}. "
            f"joblib pickles are version-sensitive: pip install scikit-learn=={want}")

    lift_rows = json.loads(_require(bdir / "lift_table.json").read_text())
    return {
        "manifest": manifest,
        "feature_columns": json.loads(_require(bdir / "feature_columns.json").read_text()),
        "aspects": json.loads(_require(bdir / "aspects.json").read_text()),
        "applicability": json.loads(_require(bdir / "applicability.json").read_text()),
        "gates": json.loads(_require(bdir / "guide_gates.json").read_text()),
        "lift": {r["aspect"]: float(r["lift"]) for r in lift_rows if r["quotable"]},
        "reference_drafts": json.loads(_require(bdir / "reference_drafts.json").read_text()),
    }


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Scorer:
    """Loads every model once; scores one draft per call."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        ensure_nltk()
        artifacts_dir = Path(artifacts_dir)
        self.bundle = load_bundle(artifacts_dir)
        bdir = artifacts_dir / "demo_bundle"

        # joblib pickle: TRUSTED source - written by the user's own notebook export
        # cell (Stage 8.4-demo) into their own Drive; never load a bundle from elsewhere.
        self.final = joblib.load(_require(bdir / "final.joblib"))
        self.columns = self.bundle["feature_columns"]
        self.char_len_cap = float(self.bundle["gates"]["char_len_cap"])
        self.max_len = int(self.bundle["manifest"]["max_len"])

        cents = np.load(_require(bdir / "aspect_centroids.npz"))
        self.centroids = {a: cents[a] for a in ASPECT_ORDER}
        self.thresholds = {a: float(t)
                           for a, t in self.bundle["aspects"]["thresholds"].items()}

        from sentence_transformers import SentenceTransformer
        self.minilm = SentenceTransformer("all-MiniLM-L6-v2")

        ckpt = _require(artifacts_dir / self.bundle["manifest"]["checkpoint_dir"])
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        self.device = _device()
        # cell 86 encodes through .base_model of the sequence-classification head
        self.encoder = (AutoModelForSequenceClassification.from_pretrained(str(ckpt))
                        .eval().base_model.to(self.device))

    def coverage(self, text: str) -> tuple[dict, bool]:
        """Port of detect_aspects (cell 37) for ONE draft. All-zero + readable=False
        means UNREAD, not 'covers nothing'."""
        sents = sentences(text)
        if not sents:
            return {a: 0 for a in ASPECT_ORDER}, False
        E = self.minilm.encode(sents, convert_to_numpy=True, normalize_embeddings=True)
        cov = {a: int(bool((E @ self.centroids[a] >= self.thresholds[a]).any()))
               for a in ASPECT_ORDER}
        return cov, True

    @torch.no_grad()
    def _encode_draft(self, text: str) -> np.ndarray:
        """Port of encode_meanpool (cell 70) / ENCODE_DRAFTS (cell 86): masked mean pool
        over last_hidden_state, max_length from the manifest (256)."""
        t = self.tokenizer([str(text)], truncation=True, max_length=self.max_len,
                           padding=True, return_tensors="pt").to(self.device)
        h = self.encoder(**t).last_hidden_state
        m = t["attention_mask"].unsqueeze(-1)
        return ((h * m).sum(1) / m.sum(1)).float().cpu().numpy()   # (1, 768)

    def score(self, text: str, stars: float) -> float:
        """Port of SCORE_ARMS (cell 86) for one NEW draft: text embedding + recomputed
        surface + write-time rating block, reordered to the training frame's columns."""
        emb = self._encode_draft(text)
        surf = surface_features(text, self.char_len_cap)
        row = {f"yelpbert_{i}": float(emb[0, i]) for i in range(emb.shape[1])}
        row["stars"] = float(stars)
        row["rating_extreme"] = abs(float(stars) - 3.0)
        for c in QUAL_COLS:
            row[c] = float(surf[c])
        X = pd.DataFrame([row])[self.columns]
        return float(self.final.predict_proba(X)[:, 1][0])
```

- [ ] **Step 4: Run tests to verify they pass (or skip cleanly without artifacts)**

Run: `python -m pytest demo/tests/test_scoring.py -v`
Expected: the two `load_bundle` error tests PASS everywhere; the rest PASS if `demo/artifacts/demo_bundle` exists, otherwise SKIP with the "demo bundle not present" reason. Both outcomes are green.

- [ ] **Step 5: Commit**

```bash
git add demo/scoring.py demo/tests/test_scoring.py
git commit -m "feat: demo scoring engine - bundle loader, MiniLM coverage, YelpBERT scorer"
```

---

### Task 5: FastAPI app (`demo/app.py`)

**Files:**
- Create: `demo/app.py`
- Create: `demo/tests/test_app.py`

**Interfaces:**
- Consumes: `Scorer`, `load_bundle`, `ARTIFACTS_DIR` from `scoring.py`; `guide_tips`, `tip_kind`, `applicable_aspects`, `surface_features`, `ASPECT_ORDER` from `guide.py`.
- Produces: `create_app(scorer) -> FastAPI` (dependency-injected for tests) and `app() -> FastAPI` (uvicorn factory: `uvicorn --factory app:app`). Endpoints per the spec:
  - `GET /` → `static/index.html`
  - `GET /categories` → `{"categories": [str, ...], "default": "Restaurants"}` sorted by review count desc
  - `POST /score` `{text, stars, category}` → `{score, readable, aspects: {a: "covered"|"missing"|"not_applicable"}, tips: [{kind, aspect, text}]}`

- [ ] **Step 1: Write the failing tests**

`demo/tests/test_app.py` (a fake scorer — no artifacts needed):

```python
from fastapi.testclient import TestClient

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


def test_unknown_category_is_400_with_valid_list():
    r = client.post("/score", json={"text": "Fine.", "stars": 3,
                                    "category": "Basket Weaving"})
    assert r.status_code == 400
    assert "Restaurants" in r.json()["detail"]


def test_validation_bad_stars():
    r = client.post("/score", json={"text": "ok", "stars": 9, "category": "Restaurants"})
    assert r.status_code == 422
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest demo/tests/test_app.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app'`.

- [ ] **Step 3: Write `demo/app.py`**

```python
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
        aspects = {a: ("not_applicable" if a not in applicable
                       else ("covered" if cov[a] else "missing"))
                   for a in ASPECT_ORDER}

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest demo/tests/test_app.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Run the whole demo suite**

Run: `python -m pytest demo/tests -v`
Expected: ALL PASS (artifact-gated tests skip if the bundle is absent).

- [ ] **Step 6: Commit**

```bash
git add demo/app.py demo/tests/test_app.py
git commit -m "feat: demo API - /score, /categories, static index"
```

---

### Task 6: The stage page (`demo/static/index.html`)

**Files:**
- Create: `demo/static/index.html`

**Interfaces:**
- Consumes: `GET /categories`, `POST /score` exactly as produced by Task 5.

- [ ] **Step 1: Write `demo/static/index.html`**

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Guide — live demo</title>
<style>
  :root { --bg:#101418; --card:#1a2027; --text:#e8edf2; --dim:#8a97a5;
          --green:#3fb96f; --amber:#e0a83c; --gray:#4a5561; --accent:#5aa2e8; }
  * { box-sizing: border-box; margin: 0; }
  body { background: var(--bg); color: var(--text);
         font: 16px/1.5 -apple-system, "Segoe UI", sans-serif; padding: 24px; }
  h1 { font-size: 22px; margin-bottom: 16px; }
  .wrap { display: grid; grid-template-columns: 1fr 380px; gap: 20px;
          max-width: 1100px; margin: 0 auto; }
  .card { background: var(--card); border-radius: 12px; padding: 18px; }
  textarea { width: 100%; height: 320px; background: #0c1013; color: var(--text);
             border: 1px solid #2a333d; border-radius: 8px; padding: 12px;
             font: inherit; resize: vertical; }
  .controls { display: flex; gap: 16px; margin-top: 12px; align-items: center; }
  select { background: #0c1013; color: var(--text); border: 1px solid #2a333d;
           border-radius: 6px; padding: 6px 10px; font: inherit; }
  .stars button { background: none; border: none; font-size: 26px; cursor: pointer;
                  color: var(--gray); padding: 0 2px; }
  .stars button.on { color: var(--amber); }
  .dial { text-align: center; padding: 8px 0 4px; transition: opacity .2s; }
  .dial.dim { opacity: .35; }
  .dial .num { font-size: 44px; font-weight: 700; }
  .dial .lbl { color: var(--dim); font-size: 13px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0; }
  .chip { padding: 4px 12px; border-radius: 999px; font-size: 13px;
          border: 1px solid var(--gray); color: var(--dim); }
  .chip.covered { border-color: var(--green); color: var(--green); }
  .chip.missing { border-color: var(--amber); color: var(--amber); }
  .tip { border-left: 3px solid var(--accent); background: #141a21;
         padding: 10px 12px; border-radius: 6px; margin-top: 10px; font-size: 14px; }
  .tip .kind { font-size: 11px; text-transform: uppercase; letter-spacing: .06em;
               color: var(--dim); display: block; margin-bottom: 4px; }
  .tip.aspect { border-left-color: var(--amber); }
  .spin { visibility: hidden; color: var(--dim); font-size: 12px; }
  .spin.on { visibility: visible; }
</style>
</head>
<body>
<h1>Review Guide — write a review, watch it get more useful</h1>
<div class="wrap">
  <div class="card">
    <textarea id="draft" placeholder="Start your review here…"></textarea>
    <div class="controls">
      <span class="stars" id="stars"></span>
      <select id="category"></select>
      <span class="spin" id="spin">scoring…</span>
    </div>
  </div>
  <div class="card">
    <div class="dial dim" id="dial">
      <div class="num" id="scoreNum">—</div>
      <div class="lbl">P(useful) — our calibrated write-time scorer</div>
    </div>
    <div class="chips" id="chips"></div>
    <div id="tips"></div>
  </div>
</div>
<script>
const ASPECTS = ["food", "service", "price", "logistics", "ambience"];
let stars = 4, controller = null, timer = null;

const $ = id => document.getElementById(id);

function renderStars() {
  $("stars").innerHTML = "";
  for (let i = 1; i <= 5; i++) {
    const b = document.createElement("button");
    b.textContent = "★"; b.className = i <= stars ? "on" : "";
    b.onclick = () => { stars = i; renderStars(); schedule(0); };
    $("stars").appendChild(b);
  }
}

function renderChips(aspects) {
  $("chips").innerHTML = "";
  for (const a of ASPECTS) {
    const c = document.createElement("span");
    const st = aspects ? aspects[a] : "neutral";
    c.className = "chip " + (st === "covered" ? "covered"
                           : st === "missing" ? "missing" : "");
    c.textContent = a + (st === "covered" ? " ✓" : st === "missing" ? " ?" : "");
    $("chips").appendChild(c);
  }
}

function renderTips(tips) {
  $("tips").innerHTML = "";
  for (const t of tips || []) {
    const d = document.createElement("div");
    d.className = "tip " + t.kind;
    d.innerHTML = `<span class="kind">${t.kind}</span>` + t.text;
    $("tips").appendChild(d);
  }
}

async function refresh() {
  if (controller) controller.abort();
  controller = null;
  const text = $("draft").value;
  if (!text.trim()) {
    $("dial").classList.add("dim"); $("scoreNum").textContent = "—";
    renderChips(null); renderTips([]); return;
  }
  controller = new AbortController();
  $("spin").classList.add("on");
  try {
    const r = await fetch("/score", {
      method: "POST", headers: {"Content-Type": "application/json"},
      signal: controller.signal,
      body: JSON.stringify({text, stars, category: $("category").value})});
    if (!r.ok) throw new Error(await r.text());
    const b = await r.json();
    $("scoreNum").textContent = (100 * b.score).toFixed(1) + "%";
    $("dial").classList.toggle("dim", !b.readable);
    renderChips(b.readable ? b.aspects : null);
    renderTips(b.tips);
  } catch (e) {
    if (e.name !== "AbortError") console.error(e);
  } finally {
    $("spin").classList.remove("on");
  }
}

function schedule(ms = 500) { clearTimeout(timer); timer = setTimeout(refresh, ms); }

$("draft").addEventListener("input", () => schedule());
$("category").addEventListener("change", () => schedule(0));

(async () => {
  renderStars(); renderChips(null);
  const r = await fetch("/categories"); const b = await r.json();
  for (const t of b.categories) {
    const o = document.createElement("option");
    o.value = o.textContent = t; $("category").appendChild(o);
  }
  $("category").value = b.default;
})();
</script>
</body>
</html>
```

- [ ] **Step 2: Verify the page is served (works without model artifacts)**

Run: `cd demo && python -c "
from fastapi.testclient import TestClient
import sys; sys.path.insert(0, 'tests')
from test_app import FakeScorer
from app import create_app
c = TestClient(create_app(FakeScorer()))
r = c.get('/')
assert r.status_code == 200 and 'Review Guide' in r.text, r.status_code
print('index.html served OK')"`
Expected: `index.html served OK`.

- [ ] **Step 3: Manual smoke check (only if artifacts are already in place)**

If `demo/artifacts/demo_bundle` exists: run `cd demo && python -m uvicorn --factory app:app --port 8100`, open `http://127.0.0.1:8100`, type a short draft, confirm the score appears ~0.5 s after typing stops, chips and tips update, star clicks rescore. Stop the server. If artifacts are not yet copied, note it and move on — Task 7's parity test is the real gate.

- [ ] **Step 4: Commit**

```bash
git add demo/static/index.html
git commit -m "feat: demo stage page - live score dial, aspect chips, tip cards"
```

---

### Task 7: Parity test + README

**Files:**
- Create: `demo/tests/test_parity.py`
- Create: `demo/README.md`

**Interfaces:**
- Consumes: everything above; `reference_drafts.json` from the bundle.

- [ ] **Step 1: Write the parity test**

`demo/tests/test_parity.py`:

```python
"""The backstop: the app must reproduce the notebook's own numbers on 3 exported
val drafts. Coverage and tip STRINGS match exactly; the score matches to 1e-3
(GPU-on-Colab vs MPS/CPU-on-laptop encoder nondeterminism)."""
import pytest

from guide import ASPECT_ORDER, guide_tips, surface_features
from scoring import BUNDLE_DIR, Scorer

pytestmark = pytest.mark.skipif(
    not BUNDLE_DIR.exists(),
    reason="demo bundle not present - run the Stage 8.4-demo notebook cell and copy "
           "demo_bundle/ + the checkpoint into demo/artifacts/")

SCORE_TOL = 1e-3


@pytest.fixture(scope="module")
def scorer():
    return Scorer(BUNDLE_DIR.parent)


def _refs(scorer):
    return scorer.bundle["reference_drafts"]


def test_reference_coverage_matches(scorer):
    for i, ref in enumerate(_refs(scorer)):
        cov, readable = scorer.coverage(ref["text"])
        assert readable, f"ref {i} became unreadable in the app"
        assert cov == ref["coverage"], f"ref {i} coverage drifted: {cov} != {ref['coverage']}"


def test_reference_tips_match_exactly(scorer):
    b = scorer.bundle
    for i, ref in enumerate(_refs(scorer)):
        cov, _ = scorer.coverage(ref["text"])
        surf = surface_features(ref["text"], scorer.char_len_cap)
        row = {"text": ref["text"], "categories": ref["categories"],
               "stars": ref["stars"],
               **{f"asp_{a}": cov[a] for a in ASPECT_ORDER},
               **{k: surf[k] for k in
                  ["word_count", "dollar_count", "digit_count", "sentiment"]}}
        assert guide_tips(row, b["lift"], b) == ref["tips"], f"ref {i} tips drifted"


def test_reference_scores_match(scorer):
    for i, ref in enumerate(_refs(scorer)):
        got = scorer.score(ref["text"], ref["stars"])
        assert got == pytest.approx(ref["score"], abs=SCORE_TOL), (
            f"ref {i}: app {got:.6f} vs notebook {ref['score']:.6f} "
            f"(|diff| {abs(got - ref['score']):.6f})")
```

Note for the engineer: if `test_reference_scores_match` is the ONLY failure and every |diff| is under 5e-3, that is encoder hardware nondeterminism (Colab GPU float paths vs local MPS/CPU) — report the exact diffs to the user and ask before touching `SCORE_TOL`. Any coverage or tip mismatch is a port bug: fix the port, never the test.

- [ ] **Step 2: Run it**

Run: `python -m pytest demo/tests/test_parity.py -v`
Expected: PASS if artifacts are present; SKIP (with the copy instructions in the reason) if not. If it fails, debug the port — the extraction notes in this plan's tasks say exactly which notebook cell each function mirrors.

- [ ] **Step 3: Write `demo/README.md`**

```markdown
# Guide demo — live review scoring

The in-class demo of the Guide loop: type a review, watch the calibrated
write-time scorer (Stage 6.5c) rescore it live, see which aspects are
missing and what the Guide suggests.

## One-time setup

1. On Colab: Run All on `yelp_usefulness_project.ipynb`, then run the last
   cell (Stage 8.4-demo). It writes `demo_bundle/` to
   `Drive:text_mining_final/`.
2. Copy into this repo on the laptop:
   - `Drive:text_mining_final/demo_bundle/`            -> `demo/artifacts/demo_bundle/`
   - `Drive:text_mining_final/ftd_modernbert_200k_seed42/` -> `demo/artifacts/ftd_modernbert_200k_seed42/`
3. `python3 -m venv ~/.venvs/guide-demo-yelp && source ~/.venvs/guide-demo-yelp/bin/activate`
   (outside the repo on purpose: nltk >= 3.10.1 ships a CWD-import guard that
   blocks its own dependency imports when the venv sits inside the working
   directory)
4. `pip install -r demo/requirements.txt`
5. Match scikit-learn to the bundle (joblib pickles are version-sensitive):
   `pip install scikit-learn==$(python -c "import json; print(json.load(open('demo/artifacts/demo_bundle/manifest.json'))['sklearn'])")`
6. Verify: `python -m pytest demo/tests -v` — the parity tests must PASS,
   not skip.

## Run

    cd demo && python -m uvicorn --factory app:app --port 8100

Open http://127.0.0.1:8100 — type, pause half a second, watch the dial.

## What is what

- `guide.py`   — exact ports of the notebook's text features + Guide tips
                 (cells 20, 37, 46, 110)
- `scoring.py` — bundle loader + MiniLM aspect coverage + YelpBERT scorer
                 (cells 37, 70, 86)
- `app.py`     — FastAPI: `GET /categories`, `POST /score`, static page
- `tests/test_parity.py` — the app must reproduce the notebook's scores,
  coverage and tip strings on 3 exported reference drafts
```

- [ ] **Step 4: Run the full suite one last time**

Run: `python -m pytest demo/tests -v`
Expected: everything PASSES (or artifact-gated tests SKIP if the bundle has not been copied yet — in that case tell the user the app is ready and waiting on the Colab export).

- [ ] **Step 5: Commit**

```bash
git add demo/tests/test_parity.py demo/README.md
git commit -m "feat: parity backstop against notebook reference drafts + demo README"
```

---

## Post-plan checks (executor)

- If the parity tests were SKIPPED because the user has not yet copied artifacts, say so explicitly in the final report: the demo is code-complete but UNVERIFIED against the notebook until the bundle lands and `python -m pytest demo/tests -v` shows the parity tests PASS.
- Do not tune, refit, or re-derive any constant locally. Every number the app shows must come from the bundle.
