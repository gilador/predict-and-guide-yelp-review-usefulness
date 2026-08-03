# What Changed vs the Original Notebook (`yelp_usefulness_project-URIAsCOPY`)

**Original:** 67 cells (34 code), one research question, 10k development slice, results read descriptively.
**Final:** 108 cells (63 code), two co-equal research questions, 40k reporting run, four pre-declared hypotheses.

## 1. RQ2 became a real, measured question — the biggest change

The original ended with Stage 8 "tips" derived from model drivers: correlational claims, asserted rather than tested. The final notebook makes *Guide* a co-equal RQ with its own machinery:

- **Stage 3.5 (new) — anchored aspect detector.** Five reviewable aspects (food / service / price / logistics / ambience) detected per sentence with MiniLM embeddings vs seed-phrase centroids; one threshold per aspect **fitted against 100 double-annotated reviews** (two independent LLM annotators, κ 0.69–0.97, disagreements adjudicated under a written protocol). F1 gate passed: food 0.94 … logistics 0.62. Labels pinned to the sample by a fingerprint so a re-draw can't silently mis-apply them.
- **Stage 3.6 (new) — aspect applicability.** Not every business is a restaurant: aspects are advice only where that venue type's reviewers actually discuss them (category × aspect coverage rates, with printed sensitivity for both hand-set constants).
- **Stage 8.1 (new) — three-arm counterfactual.** Splice a real sentence covering a *missing* aspect (treatment) vs an *already-covered* aspect (redundant) vs a length-matched neutral pad; re-score all 16,682 units; cluster-bootstrap the contrasts. This separates "aspect content" from "any new topic" from "just more words" — a two-arm design would have conflated all three.
- **Stage 8 (rebuilt) — evidence-gated tips.** A tip ships only if its direction reproduces on this run's TRAIN; one dev-slice claim ("note a downside") failed reproduction and was auto-dropped, with the printed line as the record. Aspect tips carry the measured 8.1 lift, gated by 3.6 applicability.

## 2. Confirmatory statistics replaced descriptive reading

- **Pre-declared hypotheses.** H1–H3 (text vs write-time null / length ruler / metadata) as a Holm-corrected family; H4 (counterfactual headline) its own pre-declared family of one. The original read its bootstrap CIs ad hoc.
- **The ladder grew from a handful of nulls to eight matched floors × two classifiers**, with every row tagged `[WT]` (computable at write time) or `[HS]` (carries 2022 snapshot hindsight) and asserts that verify each `[WT]` label against the row's resolved columns. Deltas are only ever read at a matched classifier and search budget; the tuned product row is reported, never differenced.
- **A readability rule** derived from the run itself (2× median bootstrap SD ≈ 0.012) decides what counts as a difference; three headline "wins" are reported as ties because of it.
- **`TEST_TOUCHES` counter** — every scoring of the test split is counted and printed.

## 3. Features are screened, not assumed

- **Stage 3.4 (new).** All 20 candidates screened by chi-square across bands + Benjamini–Hochberg, against **scheme-calibrated noise floors** (multivariate hypergeometric — what spread the banding itself produces under a permuted label). Redundancy rules with stated tie-breakers dropped 3 features (`char_len`, `excl_per_100w`, `dollar_count`) — each with a printed reason, including the sign-flip diagnostic that caught a denominator-driven signal. `BAND_MIN_ROWS` sensitivity: 0 verdicts move at 30 vs 200.

## 4. Topic models were added — as evidence, not decoration

- **Stage 6.6 (new).** LDA vs NMF over K ∈ {5,10,15,20,30}, coherence-selected. Purpose: test whether unsupervised topics recover reviewable aspects. They organise the corpus by business type instead — the empirical justification for the anchored detector in 3.5.

## 5. Scale and reporting honesty

- **10k dev slice → 40k reporting run.** The original's readings quoted 10k numbers inline; the final version blanked every figure, re-ran at 40k, and filled them from the run's own printed output — changing conclusions where the data disagreed (the "critical reviews get voted useful" claim did not reproduce and was removed; the exposure ceiling is now a quantified +0.132 [+0.117, +0.146]).
- **Every stage header carries Why / Decides / Feeds** — motivation, the decision the stage makes, and what consumes its output.
- **Ops hardening:** idempotent installs (the pyarrow live-kernel ABI trap), fingerprinted caches, a keyed persistent results store, split-dependent cache names carrying the seed, a build stamp against stale Colab copies.

## 6. Fine-tuning: from anecdote to measured comparison

The original's conclusion 4 was "fine-tuning did not help at 10k". The final run fine-tunes ModernBERT at 40k under a fixed pre-declared rule (tie if ΔAUC < 2×SD or CI contains 0): **it ties frozen SBERT once metadata is fused** (+0.0066, CI [−0.0012, +0.0141]) but clearly wins text-only (+0.026, ~4 SD); the `MAX_LEN=256` truncation cost is measured with the exact tokenizer (12.4% of reviews truncated), and DeBERTa-v3's instability is documented as a negative result rather than dropped silently.

## Unchanged from the original

The data pipeline backbone (maturity filter, group-aware stratified split by reviewer, write-time metadata join), the evaluation suite (threshold-free metrics, isotonic calibration, paired cluster bootstrap), the TF-IDF baseline, the frozen SBERT / word2vec representations, and Stage 7's interpretability toolkit (coefficients, length-bucketed calibration, high-confidence errors, nearest neighbours, explain card) all carry over — re-verified at 40k.
