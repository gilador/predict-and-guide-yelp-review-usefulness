# Predicting — and improving — Yelp review usefulness

Final project for **Text Mining for Business Uses (1242.3277)**, Tel Aviv University.

Two co-equal research questions, using only information available the moment a review is
written:

**RQ1 — Predict.** What is the calibrated probability a review will be voted *useful*?
Evaluated threshold-free: ROC-AUC, PR-AUC, LogLoss, Brier, ECE and a reliability curve,
with paired cluster-bootstrap intervals on every reported gap.

**RQ2 — Guide.** Does acting on a suggested change actually raise that probability?
Evaluated by counterfactual lift: splice a missing aspect into a review, re-score it, and
measure the gain **against two controls** — a redundant-aspect splice and a neutral pad —
so the effect cannot be explained by "you added words".

## What is here

| Path | |
| :--- | :--- |
| `yelp_usefulness_project.ipynb` | the whole pipeline, Stages 0–8 |
| `demo/` | the live web app — RQ2's product loop, running (see below) |
| `docs/superpowers/specs/` | the design: gaps identified, decisions taken, what is out of scope |
| `docs/superpowers/plans/` | the implementation plan the notebook was built from |
| `docs/labelling/` | the aspect-annotation protocol and its artifacts |

The Yelp dataset is **not** redistributed here. The notebook downloads it via `kagglehub`.

## Live demo — the Guide loop, running

`demo/` is a local FastAPI + single-page app: type a review, and the calibrated
write-time scorer (Stage 6.5c) rescores it live while the Guide flags which applicable
aspects are missing and suggests concrete edits. It serves the **write-time** chain
(AUC 0.7171), not the higher-scoring snapshot model — the honest scorer for a claim about
submit-time advice.

Two rules from the research are enforced in the product, not just described:

- **Suggestions fire only where the measured lift is positive.** Food and service
  measured negative lift, so the app never recommends them — price is the one robustly
  positive tip, and it is the only one that quotes a number.
- **The venue gates the advice.** A business's Yelp categories decide which aspects count
  (Stage 3.6), so the plumber is never told to describe the food.

Model artifacts and verbatim review text are **not** committed (dataset license); the
notebook's Stage 8.4-demo cell exports the bundle, and `demo/make_*.py` regenerate the
sample data per machine. Setup and run instructions are in [`demo/README.md`](demo/README.md).

## Approach

Text representations are compared against deliberately-built floors rather than each
other: a length-only ruler, a surface-statistics null, and a write-time rating floor. The
gap between a text model and the right floor is the finding — not the headline AUC.

Two design choices carry most of the weight:

- **Snapshot metadata is quarantined.** Reviewer popularity and business averages are
  2022 dump-time values containing post-review activity. Rows using them are labelled
  `[HS]` (hindsight) and never mixed with the `[WT]` (write-time) claims.
- **Every reported gap gets an interval.** Three hypotheses were pre-declared before the
  test split was read and carry a Holm correction; everything else is reported
  descriptively, with an interval and no p-value.

## Feature screening

Each engineered feature is tested individually — chi-square across bands with
Benjamini–Hochberg, an effect size, and a monotonicity check — then kept or dropped with
a stated reason. Noise floors are calibrated per banding scheme rather than set by hand,
because the same threshold means different things for a decile split and a
mostly-zero count.

At n≈24k the screen tests whether a relationship is **real and separable from noise**, not
whether it is large enough to matter; there is no non-arbitrary size to require at that
sample size, so none is imposed and effect sizes are reported per feature instead.

## Honest limitations

- The counterfactual measures **the scorer's response to an edit**, not real voter
  behaviour. It is evidence about the model and the product loop, not a field experiment.
- The aspect detector and the scorer share an encoder, so splicing near an aspect centroid
  adds a direction the embedding already represents.
- Aspect labels were produced by two language models with human adjudication of
  disagreements — disclosed, with the agreement statistic, in `docs/labelling/`.
- The five aspects were chosen a priori. A topic-model probe found the corpus organises by
  business type and sentiment rather than aspect, which justifies an anchored layer but
  does not validate this particular taxonomy.
