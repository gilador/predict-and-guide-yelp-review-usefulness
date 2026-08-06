# Guide Demo Web App — Design

**Date:** 2026-08-07
**Status:** Approved (brainstorm 2026-08-07)

## Goal

A local web app for the in-class demo of the Guide loop: the user types a
review draft, the app detects which aspects are missing, shows the Guide's
tips, and rescores the draft live as the user edits. The audience sees the
score move when the draft follows a tip.

## Decisions (from brainstorm)

| Decision | Choice |
|---|---|
| Deployment | Local only, runs on the presenter's laptop |
| Interaction | Live as-you-type (debounced), no "Analyze" button |
| Scoring engine | Write-time YelpBERT `final` (Stage 6.5c, test AUC 0.7171, ECE 0.0106) |
| Extra features | Business-type picker only (shows the applicability gate) |
| Stack | FastAPI backend + one static HTML/JS page |

Rejected: SBERT `sb_final` (AUC 0.7385 but needs 2022-snapshot hindsight
features — wrong for a write-time demo); Gradio/Streamlit (jittery or
awkward for live typing); donor-splice button, sparkline, word-driver card
(cut for scope).

## Architecture

```
demo/
  app.py              FastAPI app; loads artifacts once at startup
  guide.py            ports of detect_aspects / applicable_aspects / guide_tips / wt_surface
  static/index.html   stage page (vanilla JS, no build step)
  artifacts/          copied by hand from Drive (gitignored)
    demo_bundle/      written by the new notebook export cell
    ftd_modernbert_200k_seed42/   existing fine-tuned checkpoint dir
  tests/test_parity.py
```

One new notebook cell (Stage 8.4 "EXPORT demo bundle", run once on Colab)
writes `CACHE_DIR/demo_bundle/`:

- `final.joblib` — the fitted write-time head (HistGradientBoosting, tuned +
  isotonic calibration). Persist with joblib per the serving note; never refit.
- `feature_columns.json` — the exact 780-column order of the training frame
  (768 YelpBERT text + 10 `QUAL_COLS` surface + `stars`, `rating_extreme`).
- `aspects.npz` — the 5 unit-norm 384-d centroids (order: food, service,
  price, logistics, ambience) + `aspects.json` with seed phrases and the
  fitted per-aspect thresholds from the last run.
- `lift_table.json` — Stage 8.2 lift table (aspect, units, lift, quotable).
- `applicability.json` — per category token: readable-train review count and
  per-aspect coverage rate (only tokens with >= 200 readable train reviews).
- `guide_gates.json` — correlational tip constants and their TRAIN gate
  results (length `SHORT_WORDS=42`, specificity, generic praise; each tip
  marked keep/drop as fitted — "5-star and glowing" was dropped last run).
- `reference_drafts.json` — 3 val drafts with their notebook score, aspect
  coverage vector, and emitted tips, for the parity test.

## API

`POST /score` — request `{ "text": str, "stars": int 1..5, "category": str }`
Response:

```json
{
  "score": 0.42,
  "readable": true,
  "aspects": {
    "food":      "covered | missing | not_applicable",
    "service":   "...", "price": "...", "logistics": "...", "ambience": "..."
  },
  "tips": [ { "kind": "aspect | correlational | clean | unreadable",
              "aspect": "price",
              "text": "..." } ]
}
```

`GET /categories` — the category tokens available in `applicability.json`,
for the dropdown (default selection: Restaurants).

`GET /` serves `static/index.html`.

## Scoring flow (per request)

1. Sentence-split with NLTK punkt; drop fragments < 3 words. Zero sentences
   → `readable: false`, score still computed, tips = [unreadable tip only].
2. Aspect coverage: encode sentences with `sentence-transformers/all-MiniLM-L6-v2`
   (normalized), dot against each centroid, aspect covered if any sentence
   clears its threshold (OR-fold).
3. Score: encode full text with the `ftd_modernbert_200k_seed42` checkpoint
   (same pooling as notebook `ENCODE_DRAFTS`), compute the 10 `QUAL_COLS`
   surface features with the `wt_surface` port, add `stars` and
   `rating_extreme` (stars in {1,5}), assemble the 780-column frame in
   `feature_columns.json` order, `final.predict_proba(X)[:, 1]`.
4. Tips (port of `guide_tips`, `max_tips=4`): aspect tips fire only when the
   aspect is applicable for the chosen category (rate >= 0.20), missing, and
   has positive measured lift; sorted by lift descending, emitted first,
   quoting the lift and the category mention-rate. Then the correlational
   tips that passed their TRAIN gates. If nothing fires: the "clean" tip.

Model objects load once at startup (MiniLM, YelpBERT checkpoint, joblib
head, JSON tables). Device: MPS if available, else CPU.

## UI (single page)

- Left: draft textarea, 1–5 star picker, business-type dropdown.
- Right: score dial (probability the review is voted useful), 5 aspect chips
  (green covered / amber missing / gray not-applicable), tip cards below.
- JS debounce ~500 ms after the last keystroke; in-flight requests aborted
  via AbortController so a stale response never overwrites a newer one.
- While waiting: subtle spinner on the dial; last score stays visible.
- Empty or unreadable draft: dial dimmed, chips neutral, the unreadable tip
  shown — never "missing" accusations (mirrors `GUIDE_UNREADABLE_TIP`).

## Error handling

- Startup: if an artifact is missing, exit with a message naming the exact
  file and the Drive path to copy from. No lazy loading, no silent fallback.
- Request: malformed input → 422 (FastAPI validation). Unknown category →
  400 with the valid list.
- Latency: YelpBERT encode of one draft on M-series CPU/MPS is well under
  the 500 ms debounce; no extra queueing logic.

## Testing

- `tests/test_parity.py`: for the 3 exported reference drafts, the app's
  score matches the notebook score within 1e-3 (encoder nondeterminism
  guard), and coverage vector + emitted tips match exactly.
- Unit tests for the `guide_tips` port gates: not-applicable aspect never
  tips; negative-lift aspect (food, service) never tips; unreadable path.
- Smoke test: `POST /score` on a normal draft returns 200 and a full shape.

## Out of scope

- Hosting / shareable link, LLM rewriting, donor-splice button, score
  sparkline, word-driver explain card, any model retraining.
