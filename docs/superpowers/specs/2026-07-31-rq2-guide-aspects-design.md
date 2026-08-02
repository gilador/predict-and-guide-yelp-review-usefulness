# Design: Two co-equal research questions — Predict + Guide

**Date:** 2026-07-31
**Notebook:** `yelp_usefulness_project.ipynb`
**Deadline:** submission 9 Aug 2026
**Course:** Text Mining for Business Uses (1242.3277), Tel Aviv University

---

## 1. Context

`HEx2_ Exploration, Visualization & Feature Engineering-filled.docx` is the confirmed
spec. It declares **two co-equal goals**:

- **(a) Predict** — the probability a review will be voted useful, surfaced as a
  real-time score.
- **(b) Explain / guide** — tell the writer what to improve to raise that probability.

It also declares, verbatim, how each is evaluated:

> Score - threshold-free AUC, log-loss and calibration […]
> Guidance - **counterfactual lift: does acting on a suggested change actually raise
> the predicted P(useful)?**

### The gap

Goal (a) is a real pipeline. Goal (b) is a UI mock:

| Committed in HEx2 | Present in the notebook |
| :--- | :--- |
| Evaluation = counterfactual lift | Nothing. No number answers "does the guidance work?" |
| Guide features = length, specificity, **aspect coverage** | Length ✓, specificity ✓, aspect coverage **absent** |
| A guidance product | Four hardcoded `if` statements (`SHORT_WORDS=60`, `LOW_DIGITS=2`, `HIGH_SENTIMENT=0.90`, `GLOWING_STARS=5`) — thresholds never learned or validated |

Two further defects inside the mock:

- Cell 58 **redefines** Guide as "descriptive, evidence-based tips … correlational,
  not causal". Honest about what was built, but that is a narrowing of the committed
  scope, not delivery of it.
- Cell 59 tip strings hardcode `0.28 → 0.66` (dev-slice `char_len` quartiles) against
  HEx2's own submitted `25% → 82%` on 40k. Wrong magnitudes shown to the user.

### Instructor feedback on HEx2 (must be answered)

> המשתנים שלכם חכמים, אבל אתם מניחים הנחות שאפשר לבדוק מאד בקלות ולהחליט אם המשתנה
> שייך או לא. […] בדיקת התפלגות פשוטה מפוצלת לפי `useful_binary`. תבדקו את זה לפני
> שאתם מחליטים אילו משתנים מקבלים מקום במסד. אל תכניסו משתנים לא-נבדקים רק כי ההשערה
> נשמעת סבירה.

Translation of the ask: for every derived feature, run a **distribution check split by
`useful_binary`**, then **decide** whether the variable earns a place. Do not include
unchecked variables because the hypothesis sounds reasonable.

The notebook currently validates no individual feature. `QUAL_COLS` is 13 columns
dumped into one block; nothing is ever dropped. The only per-feature evidence anywhere
is the `log_char_len` length-ruler rung.

---

## 2. The two research questions

Both are declared at the **top of the notebook** (cell 0), each with its own evaluation
metric and a roadmap naming the stages that answer it.

Cell 0 today does mention guidance, but only as the third bullet in a list of "what
earns marks" — *"(3) the explain/guide product angle"*. The **Research question**
paragraph itself declares prediction alone, and no evaluation metric is ever attached to
guidance. The change is to promote guidance from a product aside to a co-equal research
question with its own stated metric.

| | Question | Evaluation |
| :--- | :--- | :--- |
| **RQ1 Predict** | P(useful) from text + write-time signals | ROC-AUC, PR-AUC, LogLoss, Brier, ECE, reliability curve, paired cluster bootstrap |
| **RQ2 Guide** | Does acting on a suggested change actually raise P(useful)? | Aspect effect = ΔP(aspect) − ΔP(placebo), 95% paired cluster bootstrap CI |

RQ2 is not a classification task in itself. "Make this review more useful" has no
ground-truth label. It decomposes into a classification component (aspect coverage) and
an intervention component (counterfactual lift), specified below.

---

## 3. RQ1 — repairs to the existing pipeline

### R1. Feature screening with an explicit keep/drop decision

Answers the instructor directly. New cell after Stage 3 (cell 25).

For every derived feature in `TAB_COLS + QUAL_COLS`:

- Class-conditional distribution split by `useful_binary` (boxplot or KDE + per-class
  summary statistics). This is the method the instructor named.
- Univariate ROC-AUC as the one-number overlap summary.
- Pairwise correlation **within** the length family
  (`char_len`, `word_count`, `sent_count`, `avg_word_len`) and within the
  count/normalised twins (`exclaim_count`/`excl_per_100w`,
  `dollar_count`/`dollar_per_100w`).
- Permutation importance from an HGB fit on the block.

Output: a table with one row per feature and an explicit **KEEP / DROP** verdict plus a
one-line justification. Dropped features are removed from `QUAL_COLS` / `TAB_COLS`.

**Trap to avoid, and to state in the writeup.** HEx2 Graph 2 found the
sentiment→usefulness relationship is **U-shaped** (very negative 55%, very positive 40%,
extreme positive 47%). A class-conditional *mean* comparison will look flat and would
wrongly condemn `sentiment`. For non-monotonic features the check must be the **binned
useful-rate curve**, not a mean difference. Saying so demonstrates understanding of the
method rather than mechanical application of it.

**Known inconsistency to resolve here:** `avg_word_len` is computed in
`engineer_features` (cell 20) from the *pre*-winsorised `char_len`, while the `char_len`
column itself is clipped in `clean_numeric` (cell 22). The two disagree by construction.
Either recompute after the clip or drop the feature — decide from the screening result.

### R2. Fix the explain card's attribution (finding F1)

Cell 33 `make_calibrated` does not pass `ensemble=`, so sklearn defaults to
`ensemble='auto'` → `True`: `predict_proba` averages **five separately-refit
(LogReg, isotonic) pairs**. Cell 57 claims the displayed `base_prob_cal` is "a MONOTONE
map of this same LR score" from `baseline_pipe`. That is false — the token drivers do
not attribute the probability shown on the card. Confirmed independently by peer review.

Fix: build the card's probability with `ensemble=False` after the group CV, so a single
isotonic map sits on a single LR and the drivers genuinely explain it. Alternative if
that degrades calibration: display the uncalibrated `baseline_pipe` probability on the
card and label it as a ranking score.

This is an RQ2 defect as much as an RQ1 one — "explain" is half of goal (b).

### R3. Downgrade conclusion 4

`evaluate()` for both ModernBERT rows (cell 45) is called without
`store=test_probs`, so neither enters `ci_probs` in cell 49 and neither has a bootstrap
CI. The claimed gap (ModernBERT 0.710 vs frozen SBERT 0.721 ≈ 0.011) is smaller than
2×SE ≈ 0.024 under the notebook's own hygiene rule, i.e. a tie.

Minimum fix: pass `store=test_probs` in cell 45, add the pair to `DESCRIPTIVE_PAIRS`,
and reword conclusion 4 to "point estimate only; statistical tie under our own SE rule;
the fusion row may additionally be biased."

Also disclose, in the same paragraph, that `encode_meanpool` (cell 44) embeds **all**
rows with an encoder fine-tuned on the train labels, so the downstream HGB fits
encoder-memorised train vectors and predicts genuinely out-of-sample test vectors
(finding F3), and that `MAX_LEN=256` (cell 44) truncates the dominant length signal
(finding F4). Neither is currently mentioned.

Re-fine-tuning to fix F3/F4 is **out of scope** — see §8.

### R4. Recompute the tip numbers

Replace the hardcoded `0.28 → 0.66` in cell 59's tip strings with figures recomputed
from the reporting run's `word_count` bins, matching HEx2's `25% → 82%` framing.
Never quote dev-slice quartiles in user-facing strings.

---

## 4. RQ2 — new work

### A. Topic discovery (rubric deliverable)

Unsupervised topic modelling over `text_clean_bow`:

- **LDA** and **NMF**, K ∈ {5, 10, 15, 20, 30}.
- `c_v` coherence per K per method; select K by coherence, plot the curve.
- Name the resulting topics; compare what LDA finds vs what NMF finds.

This satisfies the course's Topic Models technique and the 80–89 band's named
"experiment with several variants (e.g. different K in LDA) and explain each".

**Expected outcome to report honestly:** Yelp topics typically split by
cuisine/business type (mexican, nails, hotel) rather than by aspect. If that happens,
report it as a finding — it is the empirical justification for layer B, not a failure.

### B. Anchored aspect coverage (product layer)

Five aspects: **food, service, price, logistics, ambience**.

Detection, per review:

1. Split the raw review into sentences.
2. Embed each sentence with the existing MiniLM encoder.
3. Build an aspect centroid from curated seed phrases per aspect.
4. Cosine similarity sentence↔centroid; a review **covers** aspect *a* if any sentence
   exceeds the threshold for *a*.

Output: `ASPECT_COLS` = five binary columns + `aspect_count`.

**The detector must itself be validated** — otherwise it is another unchecked heuristic,
exactly the instructor's criticism. Hand-label ~100 train reviews for aspect presence,
tune the thresholds on that set, and report per-aspect precision/recall. Thresholds are
fitted on train only.

Aspects are a deterministic function of the review's own text, so they are
**write-time** and `[WT]`-eligible. `_WT_ALLOWED` in cell 40 must be extended.

### C. Aspect coverage as a ladder rung (ties RQ2 back into RQ1)

Add `ASPECT_COLS` as a new rung in the cell-40 ladder and ask: does aspect coverage add
predictive value **over the write-time null**? Same matched-classifier rule as every
other rung.

This makes the two questions share machinery rather than sit side by side, and it
subjects RQ2's own feature to the same keep/drop discipline R1 applies to everything
else.

### D. Counterfactual lift with a length-matched placebo arm

The committed evaluation for goal (b).

**Eligibility — both conditions, on the same rows.** A review enters only if it covers at
least one aspect **and** is missing at least one. Both tests are applied together, so every
unit is a `(review, missing aspect)` pair scored in all arms on the *same* review — the
difference-in-differences is paired by construction. (External peer review read an earlier
wording of this paragraph as defining two separate populations, which would have made the
DiD a difference of unpaired means. It does not; the wording was at fault.) Report
`N_eligible`, `N_paired` and `N_dropped`, and state that reviews covering zero aspects, or
flagged unreadable, are excluded entirely — so the Guide's hardest cases sit outside the
measured effect.

Superseded wording: Only reviews missing at least one aspect enter the treatment arm; a
review already covering all five has no intervention to test and is excluded. Only
reviews covering at least one aspect can supply a placebo donor target. Report how many
test reviews were eligible, so the ΔP is read against a stated denominator rather than
an implied "all reviews".

**Treatment arm.** For a test review missing aspect *a*: retrieve a real sentence
covering *a* from a **TRAIN** review (donor pool is train-only — never val or test),
chosen by SBERT similarity to the target review so the splice is topically plausible.
Append it, re-embed the edited text, re-score.

**Placebo arm.** Identical procedure, but the donor sentence covers an aspect the review
**already has** — it adds words and adds no new aspect. The donor is chosen so its word
count is closest to the treatment donor's, holding length fixed **by design**.

**Statistic.** Difference-in-differences:

```
aspect effect = mean(Δp_treatment) − mean(Δp_placebo)
```

with the length effect `mean(Δp_placebo)` reported separately, never buried.

Without the placebo arm this measurement is worthless: splicing adds words, and length
alone scores ≈0.67 ROC-AUC, so Δp>0 is guaranteed and uninformative. The placebo is the
same intellectual move as the existing `[WT]`/`[HS]` null ladder.

**Scored model.** The shipped `SBERT[text+meta]+HGB [tuned+isotonic]` — the probability
actually displayed. Re-embedding the spliced text with MiniLM is cheap.

**Intervals.** Cluster bootstrap on `_user_id`, reusing `cluster_boot_idx` from cell 31.
Note this is a **mean-difference** bootstrap, not an AUC bootstrap, so `paired_boot`
cannot be used unchanged — add a small `boot_mean_diff` helper alongside it.

**Multiple-comparison hygiene.** Cell 49 fixes a pre-declared family at m=3 and warns
that adding a hypothesis after the data exist is itself a data-dependent choice. RQ2's
test therefore forms its **own independent, pre-declared family of one** (`aspect effect
> 0`), declared in this spec before any test-split counterfactual is run, and scored on
test exactly once. Development iterations run on **val**.

**Reported outputs:** mean Δp treatment, mean Δp placebo, the DiD with 95% CI, share of
interventions with Δp>0, and a per-aspect breakdown.

### E. Guide product rewrite

`guide_tips` (cell 59) is rebuilt so that:

- Tips are driven by **missing aspects** (from B) plus features that **survived
  screening** (from R1) — no hand-picked thresholds for features that failed.
- Each tip type carries its **measured ΔP** from D instead of a hardcoded rate.
- Wording stays correlational where the evidence is correlational, and becomes
  interventional only where D actually measured an intervention.

---

## 5. Evaluation summary

| Question | Metric | Where |
| :--- | :--- | :--- |
| RQ1 | ROC-AUC, PR-AUC, LogLoss, Brier, ECE, reliability | cells 31, 40, 49 (exists) |
| RQ1 | Pre-declared H1–H3, Holm, m=3 | cell 49 (exists, unchanged) |
| RQ1 | Per-feature keep/drop | R1 (new) |
| RQ2 | Aspect detector precision/recall vs hand labels | B (new) |
| RQ2 | Aspect rung vs write-time null | C (new) |
| RQ2 | Aspect effect = ΔP(aspect) − ΔP(placebo), 95% CI | D (new) |

---

## 6. Order and dependencies

1. **Pin `SAMPLE_SIZE = 10_000`** for development (see §7).
2. **R1 feature screening** — first, because it can drop features every later stage uses.
3. **Cell 0 reframe** — both questions declared at the top, with the roadmap table.
4. **A** topic discovery → **B** anchored aspects → **C** ladder rung.
5. **D** counterfactual + placebo (develop on val).
6. **E** Guide rewrite with measured numbers.
7. **R2** F1 fix, **R3** conclusion-4 downgrade, **R4** tip numbers.
8. **Reporting run** — see §7. Score D on test exactly once.

---

## 7. Sample-size policy

**Verify before relying on this section:** list `CACHE_DIR` on Drive and read the
`yelp_sample_*.parquet` / `sbert_*.npy` filenames. They carry `SAMPLE_SIZE` and settle
the question directly. The prose does not agree with itself and cannot be trusted here.

Best evidence says the cached artifacts are at `SAMPLE_SIZE = 10_000`: cell 48 reports
"n=2011" test rows, which is 20% of 10k. That is a *computed output*, so it outranks the
prose — but note cell 0 states "budget roughly 20-40 minutes for that second pass at
`SAMPLE_SIZE=20_000`", and the cell-5 comment says `# True -> fast 10k dev slice` while
the code reads `SAMPLE_SIZE = 20_000 if DEV else 40_000`. Three sources, three numbers;
the filenames are the tiebreaker.

If the caches are at 10k, then `DEV=True` today produces a cold 20k run reusing nothing —
which is the trap this section exists to flag.

- **Development:** pin `SAMPLE_SIZE = 10_000`. All caches hit; ~15–25 min per iteration.
- **Labelling:** label once on the development sample, validate the detector against a
  held-out split of those labels, then **lock `ASPECT_THRESHOLDS`** and apply the locked
  cut-offs at 40k. A threshold is a global cosine cut-off, not a sample-specific quantity,
  so carrying it across draws is legitimate — and it avoids re-labelling 100 reviews, which
  `LAB_FP` would otherwise demand. Disclose the protocol explicitly.
- **Reporting:** one `DEV=False` (40k) run **without** the fine-tune (~1.5h; the code
  already handles an excluded encoder — `p_test is None` → `continue`). HEx2 commits to
  N=40,000 in a submitted document, so 10k figures cannot be the reported ones.

Note that tie/no-tie language is N-dependent: SE(AUC) ≈ 0.012 at n=2011 but ≈ 0.006 at
40k. Do not finalise conclusion 4's wording on dev numbers.

Also fix the stale config comment and the prose that says "ideally DEV=False / 20k" in
one place and "/ 40k" in another.

---

## 8. Out of scope

- **Re-fine-tuning ModernBERT** to fix F3 (in-sample mean-pooled embeddings) or F4
  (`MAX_LEN=256`). Hours of GPU for a row that is not a committed deliverable. Both are
  **disclosed** in R3 instead.
- **LLM rewriting** of reviews. Considered and rejected: it would add the Generative LMs
  technique but contradicts cell 58's stated scope, needs API access, and the rewrite
  inflates length — the dominant signal — so the lift becomes trivially positive unless
  length is controlled.
- **Monroe et al. (2008) weighted log-odds** (HEx2 Graph 3's method, absent from the
  notebook, which uses raw LogReg coefficients instead). Nice-to-have; revisit only if
  time remains after §6.
- **Using `categories`** as a model feature. Declared as one of six write-time inputs in
  HEx2, filled to `"Unknown"` in cell 22, never used. Document the omission rather than
  building a high-cardinality encoder late.

---

## 9. Risks

| Risk | Mitigation |
| :--- | :--- |
| LDA topics come out as cuisines, not aspects | Expected; report as a finding. Layer B does not depend on LDA output. |
| Aspect detector is just another unvalidated heuristic | Hand-label ~100 reviews; report precision/recall; tune thresholds on train only. |
| Spliced sentence is topically absurd for the venue | Donor chosen by SBERT similarity to the target review; show qualitative examples, good and bad. |
| Counterfactual measures length, not aspects | The placebo arm exists precisely for this; report the length effect separately. |
| Adding test scorings inflates multiple comparisons | RQ2 is its own pre-declared family of one, declared here, scored on test once; develop on val. |
| 40k reporting run does not finish before 9 Aug | Run it without the fine-tune; the notebook already degrades gracefully. Fall back to 10k with an explicit justification. |

---

## 10. Deliverable-to-rubric map

| Rubric band | Covered by |
| :--- | :--- |
| Problem definition & approach (20%) | Cell 0 two-question reframe; explicit RQ1/RQ2 split |
| Text-mining design & implementation (40%) | Existing TF-IDF / word2vec / SBERT / ModernBERT ladder **+ Topic Models (A)** + aspect detector (B) |
| Results analysis & evaluation (25%) | Existing bootstrap + Holm family; **+ R1 keep/drop screening**; **+ D counterfactual lift** |
| Presentation & summary (15%) | Not covered by this spec — separate deck, due 9 Aug |
