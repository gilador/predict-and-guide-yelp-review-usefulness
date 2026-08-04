# Predict & Guide: Yelp Review Usefulness — One-Pager

**Course:** Text Mining for Business Uses (1242.3277), TAU · **Data:** Yelp Open Dataset, 40,000 reviews, group-aware stratified split by reviewer (train 23,938 / val 8,019 / test 8,043), base rate 46%.

## The two questions

- **RQ1 — Predict.** Can we estimate a calibrated probability that a review will be voted "useful", *for a reviewer we have never seen*?
- **RQ2 — Guide.** Can we tell a writer, before posting, which concrete change would raise that probability — and measure the lift instead of asserting it?

## Motivation — why one AUC answers nothing

Usefulness prediction looks easy: report one ROC-AUC and stop. But a single score mixes four things that must not be mixed: the **text**, the **exposure confound** (votes accrue to older, more-visible reviews — and the dataset's metadata is a 2022 snapshot that leaks post-review popularity into "features"), the **classifier** (switching LR→HGB alone moves AUC by up to +0.022), and plain **length** (long reviews get votes). A "0.73" headline could be almost entirely non-text. The question is never *how high is the score* — it's *which ingredient earned which part of it*.

## The design — a matrix that attributes the score

We built an **ablation matrix**: rows are cumulative feature sets, columns are two classifiers (LogisticRegression, HistGradientBoostingClassifier). Every row is tagged `[WT]` (computable the moment the review is submitted) or `[HS]` (carries 2022-snapshot hindsight). Every cell is a fully trained model; selection on validation, test scored once.

| feature set (row) | what its uplift isolates | LR | HGB |
| :--- | :--- | ---: | ---: |
| length only (1 col) | the length effect | 0.677 | 0.669 |
| surface: length + 9 more engineered stats | our hand-made write-time features | 0.680 | 0.679 |
| **write-time null** = surface + rating | everything honest at submit time | 0.681 | 0.681 |
| ↳ null **+ 5 aspect flags** | what *coverage* adds over the null | 0.687 | 0.686 |
| ↳ null **+ learned text (SBERT)** | **the text's meaning (H1)** | **0.693** | 0.685 |
| `[HS]` snapshot metadata alone | the exposure/hindsight ceiling | 0.679 | 0.701 |
| `[HS]` snapshot + surface ("cheap null") | hindsight + our features, still no learned text | 0.715 | 0.731 |
| shipped: SBERT[text+meta]+HGB, tuned+isotonic | the product row (reported, never differenced) | — | **0.7385** |
| **YelpBERT-200k** — ModernBERT fine-tuned on a 200k *user-disjoint* pool, then frozen | a task-tuned encoder with no access to our sample's votes | 0.7196 (+wt null) | **0.7483** (tuned+isotonic) |

The two ↳ rows are **siblings** — each adds one block to the same write-time null, so each is read against 0.681, never against the other. Both are positive in both columns; H1 was declared as the validation-selected variant, and validation picked LR (embeddings are dense linear-friendly features; HGB's splits favour the tabular columns — the same reason HGB gains +0.02 on metadata rows and ~0 on text rows).

**Reading rule:** an uplift is only ever read *within a column* (same classifier) and at matched search budget — each row minus the row without its new block. Confirmatory claims are **four pre-declared hypotheses** (H1–H3 Holm-corrected; H4 separate), each with a paired cluster-bootstrap CI at the reviewer level; everything else is descriptive. Gaps under 2× the bootstrap SD (~0.012) are ties by rule.

Feeding the matrix: 13 engineered candidates screened by chi-square + BH against scheme-calibrated noise floors (3 dropped as redundant, with printed reasons); an anchored aspect detector (MiniLM vs seed-phrase centroids, thresholds fitted on 100 double-annotated reviews, κ 0.69–0.97) — topic models (LDA/NMF) justify anchoring: they organise the corpus by business type, not by reviewable aspect.

## Findings — what each block turned out to be worth

- **Length:** one column already scores 0.669. The strongest single signal in the problem.
- **Our 10 surface stats:** +0.010 over length — real, modest; but they make the *cheap null* reach 0.731 with zero learned text, nearly matching the shipped model.
- **Aspect coverage:** +0.0055 [+0.0016, +0.0091] — real, tiny. Alone it's near-useless (0.571).
- **Learned text (H1 ✓):** +0.0112 [+0.0047, +0.0178], p=0.001 over the write-time null. Real — but text *alone* is not separable from counting characters (H2 ✗) or from metadata (H3 ✗), and over snapshot+surface it adds +0.0003: nothing.
- **Exposure (the confound, quantified):** snapshot metadata − rating floor = **+0.132** [+0.117, +0.146]. The biggest block by far, and none of it exists at write time.
- **Classifier:** LR→HGB is worth up to +0.022 on metadata rows and ~0 on text rows — which is exactly why deltas never cross columns.
- **Representation choice among frozen/classic reps:** TF-IDF ≈ word2vec ≈ SBERT (span 0.0096, a tie); ModernBERT fine-tuned *on our own sample* ties frozen SBERT once metadata is fused.
- **But a *disjoint* fine-tune breaks the tie (descriptive - H1-H4 were closed before this run).** ModernBERT fine-tuned on 200k reviews from users outside our sample, then frozen like SBERT, lifts the write-time row 0.6927 → **0.7196** [0.7078, 0.7312] (+0.0269, 2.2× the noise band) and, finished with the exact shipped-model recipe (same search, same calibration), reaches **0.7483** [0.7367, 0.7594] — beating the shipped product by a **paired +0.0099 [+0.0050, +0.0146]**, an interval that excludes zero. The deployable write-time ceiling is ~0.72, not ~0.69; the encoder mattered once its training data was legal. SBERT stays shipped (every Guide lift was measured through it, and it keeps the calibration edge, ECE 0.0130 vs 0.0177); YelpBERT is the proven v2 engine.
- **RQ2's counterfactual (H4 ✓, small):** splicing a *missing* applicable aspect beats splicing an already-covered one, +0.0012 [+0.0007, +0.0017] — carried by service and price. Honest caveat: a content-free pad of equal length outscored both content arms, so the scorer rewards length more than content.
- **What earns votes:** long, specific, first-person narrative (useful-rate 28%→66% across length quartiles; "names specifics" 56% vs 41%). Generic praise pushes away. *Critical* language didn't reproduce and was dropped — by the code's own gate, not by judgment.

**Bottom line:** the matrix attributes the score like this — mostly exposure and length, a solid slice of engineered surface features, a real text increment that a disjoint-pool fine-tune widens to ~+0.027 at write time, and a measurable (if small) lift from covering a missing aspect. That attribution, not the headline number, is the finding — and it's what makes the Guide's advice ("write more, be specific, cover a missing applicable aspect") evidence instead of intuition.
