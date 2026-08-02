# RQ2 Guide + Aspects Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn goal (b) "guide the writer toward a more useful review" from a rules-based UI mock into a measured research question, and repair four correctness defects in goal (a).

**Architecture:** Two co-equal research questions declared at the top of the notebook. RQ1 (Predict) already exists and receives four repairs. RQ2 (Guide) is new: an unsupervised topic-discovery layer for the rubric, an anchored aspect-coverage classifier for the product, that classifier's output tested as a rung in the existing ladder, and a counterfactual-lift evaluation with a length-matched placebo arm whose difference-in-differences is the committed metric.

**Tech Stack:** Python 3 / Google Colab Pro (T4 or L4), pandas, scikit-learn, gensim (LDA + `c_v` coherence), sentence-transformers (`all-MiniLM-L6-v2`), NLTK, matplotlib.

## Global Constraints

- **Spec:** `docs/superpowers/specs/2026-07-31-rq2-guide-aspects-design.md`. Read it before Task 1.
- **This is a Jupyter notebook, not a package.** There is no pytest suite and no test directory. The notebook's existing test idiom is the inline `assert` with a diagnostic message (cells 12, 25, 40, 49). Follow it: write the assert first, run the cell, watch it fail, then implement. Every task below uses that cycle in place of pytest.
- **This directory is not a git repository.** No commits are possible. Every "Checkpoint" step means: `File > Save a copy` in Colab with the task number in the filename, and confirm any new cache artifact is on Drive.
- **Everything is fit on TRAIN only.** Thresholds, centroids, donor pools, scalers. Never val, never test.
- **Never widen the pre-declared H1–H3 family** (cell 49, m=3). RQ2's test is a separate pre-declared family of one.
- **Development sample:** `SAMPLE_SIZE` pinned per Task 0. **Reporting sample:** 40,000 per Task 9.
- **The test split is scored once** for RQ2, in Task 9. All RQ2 development runs on val.
- **Aspects are write-time** — a deterministic function of the review's own text — so they are `[WT]`-eligible.
- **Aspect applicability — decided 2026-08-02, binds Tasks 6 and 7. Supersedes the
  universal-three rule.**

  All five aspects are **features**. Which ones become **advice** is decided per business
  **category**, from the data, at notebook runtime.

  *Why not a fixed list.* `food = 0` on a moving company is irrelevance, not a gap, and a
  coverage vector cannot tell those apart — so a blanket rule would tell a plumber's
  reviewer to describe the food. But narrowing globally to the three universal aspects
  (`service`, `price`, `logistics`) throws away the strongest signal we have: `food` is the
  highest-coverage aspect in the labelled sample at **77/100**, and it is exactly the
  aspect a restaurant reviewer most plausibly omits. Conditioning recovers it where it
  applies and suppresses it where it does not.

  *The rule.* After the detector has scored all 40,000 reviews:

  1. Explode `categories` (a comma-separated multi-label string) into individual category
     tokens. Keep tokens with at least `MIN_CAT_REVIEWS` reviews so a rate is stable.
  2. For each (category token, aspect), compute the share of that category's reviews whose
     coverage vector marks the aspect present.
  3. An aspect is **applicable** to a business if **any** of its category tokens shows a
     coverage rate at or above `APPLICABLE_RATE`.
  4. The Guide suggests, and the counterfactual intervenes on, only applicable aspects.
     Everything else is features-only.

  *On the two constants.* Both are cutoffs, and every hand-picked cutoff in this project has
  so far been wrong. Do not defend them — **measure them**, exactly as `BAND_MIN_ROWS` is
  measured: print the applicable-set at two settings and report whether any business's set
  changes. If nothing moves, say so and the constants stop mattering. If something moves,
  name the affected categories and treat them as undecided rather than picking a winner.

  *What this buys beyond correct advice.* `categories` is one of the six write-time inputs
  HEx2 declares, and the notebook has never used it — it is filled to `"Unknown"` in
  `clean_numeric` and dropped. This makes it earn its place.

  *Report, do not assume.* Print the category × aspect coverage table for the largest
  categories so a reader can see the rule's effect rather than trust it, and state the
  count of businesses for which each aspect is applicable.

- **Task 6 as-built interface (authoritative).**

  Task 6 shipped at commit `81bedc9`. Later tasks must target these names, not the
  two-arm names in Task 6's own code blocks:
  
  | Name | What it is |
  | :--- | :--- |
  | `CF_ARMS` | `("treat", "redundant", "neutral")` — arm 0 is the untouched original |
  | `cf_val` / `cf_test` columns | `dp_treat`, `dp_redundant`, `dp_neutral`, `p0`, `user_id`, `aspect`, `idx` |
  | `splice_fits` | **boolean, arm-symmetric.** False where any arm's spliced text exceeds the encoder window. Truncated units are mechanically ≈0 in all three arms, so every reported statistic must filter on this. Pre-declared in the hypothesis cell, so it is not a post-hoc rescue. |
  | `orig_tokens`, `tok_treat/redundant/neutral` | exact token counts |
  | `BANK_COLS` | `["sent", "aspect", "n_words", "n_chars", "src_useful", "src_n"]`; `aspect` includes `"_neutral"` |
  | headline contrast | `dp_treat - dp_redundant` (new aspect vs one already covered) |
  | supporting contrasts | `dp_treat - dp_neutral`, `dp_redundant - dp_neutral` |

- **NEVER locate a cell by its index. Use the anchor table below.** Inline cell numbers
  throughout this plan were correct when it was authored and drift every time a task
  inserts cells — Task 1 alone shifted everything after Stage 3 by **+7**. Treat inline
  numbers as historical labels and resolve the real target by searching for the anchor
  string, which is unique across the notebook. Re-derive the index yourself before
  editing, and state in your report which index you resolved each anchor to.

  | Plan calls it | Anchor string (unique) | Index as of 2026-07-31 after Task 4 |
  | :--- | :--- | :--- |
  | cell 5 | `SAMPLE_SIZE   = 20_000 if DEV` | 5 |
  | cell 12 | `TEXT_BOW, TEXT_W2V = "text_clean_bow"` | 12 |
  | cell 22 | `def clean_numeric(df):` | 22 |
  | cell 25 | `FEAT_PARQUET = CACHE_DIR` | 25 |
  | cell 25 | `def row_fingerprint` | 25 |
  | cell 25 | `def check_emb_cache` | 25 |
  | Stage 3.4 | `### 3.4 · Feature screening` | 26 |
  | Stage 3.4 | `def spread_pvalue` | 30 |
  | Stage 3.5 | `### 3.5 · Anchored aspect coverage` | 33 |
  | Stage 3.5 | `ASP_PARQUET = CACHE_DIR` | 39 |
  | Stage 3.5 | `def _cover_from_sim` | 35 |
  | Stage 3.5 (label print) | `LAB_FP = hashlib` | 36 |
  | Stage 3.5 (human labels) | `HAND_LABELS_FP == LAB_FP` | 37 |
  | cell 33 | `def make_calibrated(estimator` | 50 |
  | cell 35 | `def make_pipe(emb_prefix, n_dim, mode, clf` | 52 |
  | cell 35 | `def resolve_cols(mode, tab_cols=None` | 52 |
  | cell 36 | `cal_base = make_calibrated(tfidf_pipe(best_min_df)` | 53 |
  | cell 38 | `SBERT_NPY = CACHE_DIR` | 55 |
  | cell 40 | `def frames(emb, prefix):` | 57 |
  | cell 40 | `LADDER_NULLS = [` | 57 |
  | cell 40 | `_WT_ALLOWED = set(WT_TAB_COLS)` | 57 |
  | cell 40 | `run_pass(results, yte,` | 57 |
  | cell 44 | `MAX_LEN = 256` | 61 |
  | cell 45 | `row_ft = evaluate(yte, p_test` | 62 |
  | cell 49 | `ci_probs = dict(test_probs)` | 66 |
  | cell 49 | `DESCRIPTIVE_PAIRS = [` | 66 |
  | cell 50 | `Reading the CIs` | 67 |
  | Stage 6.6 | `### 6.6 · Topic modelling` | 68 |
  | cell 57 | `PER-REVIEW EXPLAIN CARD` | 80 |
  | cell 58 | `## Stage 8 - Guide` | 81 |
  | cell 59 | `def guide_tips(row):` | 82 |
  | cell 60 | `Stage 8 DEMO` | 83 |
  | cell 63 | `Fine-tuning did not help` | 86 |
  | cell 65 | `Back to the research question` | 88 |

- Existing names this plan relies on, all already in the notebook: `df`, `TARGET`, `TAB_COLS`, `QUAL_COLS`, `LEN_COLS`, `WT_TAB_COLS`, `FORBIDDEN`, `SEED`, `SAMPLE_SIZE`, `CACHE_DIR`, `tr_mask`, `va_mask`, `te_mask`, `ytr`, `yva`, `yte`, `X_sbert`, `make_pipe`, `resolve_cols`, `make_emb_frame`, `new_clf`, `run_and_eval`, `evaluate`, `record`, `cluster_boot_idx`, `paired_boot`, `delta_ci`, `group_cv`, `make_calibrated`, `baseline_pipe`, `base_prob_cal`, `final`, `final_prob_te`, `full_sb`, `results`, `val_results`, `test_probs`.

---

## File Structure

One file changes: `yelp_usefulness_project.ipynb`. Cell numbers are the current indices.

| Cell | Responsibility | Change |
| :--- | :--- | :--- |
| 0 | Research-question header | Rewrite: two co-equal RQs + roadmap (Task 2) |
| 5 | Run configuration | Pin `SAMPLE_SIZE`, fix stale comment (Task 0) |
| 12 | Column roles / constants | Add `ASPECT_COLS`; prune dropped features (Tasks 1, 4) |
| 25 | Stage-3 run + guards | Unchanged; screening cell inserted after (Task 1) |
| 33 | `make_calibrated` | Add `ensemble` parameter (Task 8) |
| 35 | `make_pipe` / `resolve_cols` | Add the `aspect` block (Task 5) |
| 40 | The ladder | Add aspect rungs; extend `_WT_ALLOWED` (Task 5) |
| 45 | Fine-tune downstream rows | Add `store=test_probs` (Task 8) |
| 57 | Explain card | Attribute a single monotone map (Task 8) |
| 59, 60 | Guide | Rebuilt on aspects + measured ΔP (Task 7) |
| 61–66 | Conclusions | Downgrade conclusion 4; add RQ2 findings (Tasks 8, 9) |
| **new** | Feature screening | After cell 25 (Task 1) |
| **new** | Topic discovery | New Stage 6.6, after cell 50 (Task 3) |
| **new** | Aspect detector | **Stage 3.5**, after feature screening (Task 4) — NOT after topic discovery; the ladder consumes these columns and runs earlier |
| **new** | Counterfactual machinery | New Stage 8.1, before the Guide (Task 6) |

---

## Task 0: Establish the cache state and pin the sample size

Nothing else can be timed or trusted until this is settled. Three sources in the notebook disagree about the current sample size.

**Files:**
- Modify: `yelp_usefulness_project.ipynb` cell 5

**Interfaces:**
- Consumes: nothing
- Produces: a known `SAMPLE_SIZE` for Tasks 1–8, and a verified list of cache artifacts on Drive

- [ ] **Step 1: List the cache directory on Drive**

Run in a scratch cell on Colab, after the Drive mount in cell 7:

```python
for p in sorted(CACHE_DIR.iterdir()):
    print(f"{p.stat().st_size/1e6:8.1f} MB  {p.name}")
```

Expected: filenames carrying the sample size, e.g. `yelp_sample_10000.parquet`,
`sbert_10000.npy`, `w2v_10000.npy`, `ft_modernbert_probs_10000_seed42.npy`.

- [ ] **Step 2: Record what you found**

Write the number in the notebook next to the config. The evidence in the prose is
contradictory — cell 48 reports `n=2011` test rows (20% of 10k), cell 0 says
`SAMPLE_SIZE=20_000`, and the cell-5 comment says 10k while its code says 20k/40k. The
filenames are the tiebreaker.

- [ ] **Step 3: Pin the development sample and fix the stale comment**

Replace the two config lines in cell 5:

```python
# Development runs pin SAMPLE_SIZE to whatever the Drive cache already holds, so every
# artifact (sample, SBERT, word2vec, fine-tune) is a cache HIT and an iteration is ~20
# minutes instead of ~70. The REPORTING run sets DEV=False (40k) once, at the end - HEx2
# commits to N=40,000 in a submitted document, so 40k is what gets reported.
DEV         = True
SAMPLE_SIZE = 10_000 if DEV else 40_000    # <-- set 10_000 to the number Step 1 printed
```

- [ ] **Step 4: Verify every cache hits**

Re-run cells 5, 7, 17, 25, 38, 39. Expected printed output: `Loaded cached sample:`,
`Loaded cached featured frame:`, `Loaded cached SBERT:`, `Loaded cached word2vec:` —
and no streaming progress lines. If any cell streams the 7M-line review file, the pin is
wrong; go back to Step 1.

- [ ] **Step 5: Checkpoint**

Save a copy named `..._T0_pinned.ipynb`.

---

## Task 1: Feature screening with an explicit keep/drop decision

Answers the instructor's HEx2 feedback directly: check each derived variable's
distribution split by `useful_binary`, then **decide** whether it earns a place.

**Files:**
- Create: new cell immediately after cell 25
- Modify: cell 12 (`QUAL_COLS`, `TAB_COLS`) once verdicts are known

**Interfaces:**
- Consumes: `df`, `TARGET`, `TAB_COLS`, `QUAL_COLS`, `LEN_COLS`
- Produces: `screen_features(frame, cols, target, split="train") -> pd.DataFrame` with
  columns `[feature, auc, mean_pos, mean_neg, n_missing, verdict, reason]`; a pruned
  `QUAL_COLS` / `TAB_COLS`

- [ ] **Step 1: Write the contract assert first**

Add this cell and run it before writing the implementation. It must fail.

```python
_screen = screen_features(df, TAB_COLS + QUAL_COLS, TARGET)
assert set(_screen.columns) >= {"feature", "auc", "verdict", "reason"}
assert len(_screen) == len(TAB_COLS + QUAL_COLS), "one row per candidate feature"
assert _screen["verdict"].isin({"KEEP", "DROP"}).all(), "every feature gets a decision"
```

- [ ] **Step 2: Run it and confirm the failure**

Expected: `NameError: name 'screen_features' is not defined`.

- [ ] **Step 3: Implement the screener**

Univariate AUC is the one-number summary of how far apart the two class-conditional
distributions sit. It is computed on TRAIN only.

```python
def screen_features(frame, cols, target=TARGET, split="train", auc_floor=0.55):
    """One row per candidate feature: how separable are its two class-conditional
    distributions, and does it earn a place in the modelling frame?

    AUC here is UNIVARIATE - a monotone summary of the split-by-label distribution the
    instructor asked for. It is deliberately direction-free (we report max(auc, 1-auc))
    because a feature that predicts NOT-useful is just as informative as one that
    predicts useful."""
    sub = frame[frame["split"] == split]
    y   = sub[target].values
    rows = []
    for c in cols:
        x = sub[c].astype(float).values
        auc_raw = roc_auc_score(y, x)
        auc     = max(auc_raw, 1.0 - auc_raw)          # direction-free separability
        rows.append({"feature":   c,
                     "auc":       auc,
                     "direction": "+" if auc_raw >= 0.5 else "-",
                     "mean_pos":  float(x[y == 1].mean()),
                     "mean_neg":  float(x[y == 0].mean()),
                     "n_missing": int(np.isnan(x).sum())})
    out = pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)
    # Revised after peer review: a bare 0.52 knife-edge is unjustified. The real rule is
    # "KEEP if AUC >= 0.55 OR the Step-6 permutation null gives p <= 0.05" - two independent
    # chances, DROP only when both fail. This column is the AUC leg; Step 6 supplies the
    # other and overrides to KEEP. The screen is EXPLORATORY and not FWER-controlled across
    # ~20 features, so some spurious KEEPs are expected on sparse count columns.
    out["verdict"] = np.where(out["auc"] >= auc_floor, "KEEP", "DROP")
    out["reason"]  = np.where(out["auc"] >= auc_floor,
                              "separates the classes (univariate AUC >= floor)",
                              "no separation (univariate AUC < floor) - unchecked "
                              "hypothesis, removed")
    return out
```

- [ ] **Step 4: Run and confirm the asserts pass**

Expected: a table of `len(TAB_COLS + QUAL_COLS)` rows, every verdict set.

- [ ] **Step 5: Add the distribution plot the instructor actually named**

AUC is the summary; the split distribution is the thing he asked to see.

```python
_cands = TAB_COLS + QUAL_COLS
_n     = len(_cands)
fig, axes = plt.subplots((_n + 3) // 4, 4, figsize=(16, 3 * ((_n + 3) // 4)))
_trn = df[df["split"] == "train"]
for ax, c in zip(axes.ravel(), _cands):
    for lab, style in [(0, dict(alpha=.55)), (1, dict(alpha=.55))]:
        v = _trn.loc[_trn[TARGET] == lab, c].astype(float)
        v = v.clip(upper=v.quantile(.99))              # tails would hide the bulk
        ax.hist(v, bins=30, label=f"useful={lab}", **style)
    ax.set_title(c, fontsize=9); ax.tick_params(labelsize=7)
axes.ravel()[0].legend(fontsize=7)
for ax in axes.ravel()[_n:]:
    ax.set_visible(False)
plt.suptitle("Class-conditional distributions, split by useful_binary (TRAIN)")
plt.tight_layout(); plt.show()
```

- [ ] **Step 6: Add the non-monotonic guard**

A U-shaped feature has nearly equal class means and a near-0.5 univariate AUC, so Step 3
would wrongly DROP it. HEx2 Graph 2 established that `sentiment` is exactly this case.
Override on the binned useful-rate curve, and print the reasoning.

**Revised 2026-07-31 after task review (human-adjudicated).** This step originally used a
fixed bar, `spread >= 0.05`. That is not scale-free: noise in a decile mean scales as
`1/sqrt(n_bin)`, so at ~1,200 rows per decile (development size) the SE of a bin mean is
≈0.014, the expected range of 10 bins is ≈0.044, and a pure-noise feature clears the bar
about **28%** of the time — against ≈1.7% at the 40k reporting size. Mostly-zero columns
(`dollar_count`, `question_count`) make it worse: their deciles are arbitrary rank
tie-breaks rather than real quantiles, so no single fixed bar can suit both them and a
continuous feature. A screening step that rescues noise one time in four would be doing
exactly what the instructor criticised. Replaced with a **label-permutation null**, which
holds the feature's own tie structure and the sample size fixed and asks only whether the
decile curve tracks the label — so one rule is valid at any N.

```python
def binned_rate(frame, col, target=TARGET, split="train", q=10):
    """Useful-rate per decile of `col`. A flat univariate AUC with a NON-FLAT curve here
    means the relationship is non-monotonic, not absent - do not drop on AUC alone."""
    sub = frame[frame["split"] == split].copy()
    sub["_b"] = pd.qcut(sub[col].rank(method="first"), q, labels=False, duplicates="drop")
    return sub.groupby("_b")[target].mean()

def spread_pvalue(frame, col, target=TARGET, split="train", q=10, n_perm=200, seed=SEED):
    """Is this feature's decile useful-rate curve more spread out than chance?

    A FIXED spread threshold cannot work here: noise in a decile mean scales as
    1/sqrt(n_bin), so a bar tuned at 40k promotes pure noise ~28% of the time at dev
    size, and mostly-zero columns have deciles that are arbitrary tie-breaks, not
    quantiles. Permuting the LABEL holds both the tie structure and n fixed and asks
    only whether the curve tracks y.

    Returns (observed_spread, null_95th_pct, permutation_p)."""
    sub = frame[frame["split"] == split]
    b   = pd.qcut(sub[col].rank(method="first"), q, labels=False, duplicates="drop").values
    y   = sub[target].values.astype(float)

    def _spread(vals):
        m = pd.Series(vals).groupby(b).mean()
        return float(m.max() - m.min())

    obs  = _spread(y)
    rng  = np.random.default_rng(seed)
    null = np.array([_spread(rng.permutation(y)) for _ in range(n_perm)])
    return obs, float(np.percentile(null, 95)), float((null >= obs).mean())


for c in _screen.loc[_screen["verdict"] == "DROP", "feature"]:
    _auc = float(_screen.loc[_screen.feature == c, "auc"].iloc[0])
    obs, null95, p = spread_pvalue(df, c)
    print(f"{c:18s} univariate AUC {_auc:.3f} | decile spread {obs:.3f} "
          f"| null p95 {null95:.3f} | permutation p={p:.3f}")
    if p <= 0.05:
        print(f"    -> OVERRIDE to KEEP: the decile curve beats a label-permutation "
              f"null (p={p:.3f}). Flat AUC but a real non-monotonic relationship - "
              f"a mean or AUC test cannot see a U shape.")
        _screen.loc[_screen.feature == c, ["verdict", "reason"]] = [
            "KEEP", f"non-monotonic: decile spread {obs:.3f}, permutation p={p:.3f}"]
```

- [ ] **Step 7: Add the collinearity check within the length family**

Four length measures cannot all earn a place independently.

```python
_fam = [c for c in ["char_len", "log_char_len", "word_count", "sent_count", "avg_word_len"]
        if c in df.columns]
print("\nLength-family correlation (TRAIN):")
print(df.loc[df["split"] == "train", _fam].corr().round(3).to_string())
print("\nAlso paired by construction: exclaim_count/excl_per_100w, "
      "dollar_count/dollar_per_100w - keep the normalised twin only if it out-separates "
      "the raw count above.")
```

- [ ] **Step 8: Resolve the `avg_word_len` inconsistency**

`avg_word_len` is computed in cell 20 from the **pre**-winsorised `char_len`, while the
`char_len` column is clipped in cell 22. They disagree by construction. Decide from the
screening output: if `avg_word_len` is KEEP, recompute it after the clip in
`clean_numeric` (cell 22) and note the change; if DROP, remove it and the inconsistency
disappears. Record which you chose and why in the cell's markdown.

- [ ] **Step 9: Apply the verdicts**

Edit cell 12 so `QUAL_COLS` and `TAB_COLS` contain only KEEP features. Then re-run cell
25 and confirm its existing asserts still pass — in particular
`assert not (set(LADDER_COLS) - set(df.columns))` and the `LEN_COLS <= QUAL_COLS` subset
check in cell 12. If you dropped `log_char_len`, `LEN_COLS` must change too.

- [ ] **Step 10: Write the markdown that answers the instructor**

Above the cell, state: the method used (distribution split by `useful_binary`), the
verdict table, the U-shape override and why a mean comparison would have been wrong, and
which variables were removed. Name it as closing the HEx2 feedback loop.

- [ ] **Step 11: Checkpoint**

Save `..._T1_screening.ipynb`.

---

## Task 2: Declare both research questions at the top

**Files:**
- Modify: cell 0

**Interfaces:**
- Consumes: nothing
- Produces: the RQ1/RQ2 vocabulary every later markdown cell uses

- [ ] **Step 1: Rewrite the research-question block**

Cell 0 currently declares prediction in its **Research question** paragraph and demotes
guidance to bullet (3) of "what earns marks", with no evaluation metric attached.
Replace that opening with:

```markdown
**Research questions.** Using only what is known the moment a review is written, we ask
two co-equal questions.

**RQ1 - Predict.** What is the calibrated probability that a review will be voted
"useful" (`useful_binary = (useful > 0)`), surfaced as an un-thresholded score?
*Evaluated by:* ROC-AUC, PR-AUC, LogLoss, Brier, ECE and a reliability curve, with
paired cluster-bootstrap intervals on every reported gap.

**RQ2 - Guide.** Does acting on a suggested change actually raise that probability?
*Evaluated by:* counterfactual lift against a length-matched placebo -
`aspect effect = dP(aspect) - dP(placebo)` - with a 95% cluster-bootstrap CI.

RQ2 is not a classification task in itself: "make this review more useful" has no
ground-truth label. It decomposes into a classification component (does this review
cover food / service / price / logistics / ambience?) and an intervention component
(splice in the missing aspect, re-score, measure the lift).
```

- [ ] **Step 2: Add the roadmap table**

```markdown
| Stage | Answers | What it does |
| :--- | :--- | :--- |
| 1-3   | both | Data, labels, splits, engineered features, feature screening |
| 4-5   | RQ1  | TF-IDF baseline, evaluation suite, calibration |
| 6.1-6.3 | RQ1 | Representation ladder: TF-IDF / word2vec / SBERT / ModernBERT |
| 6.4-6.5 | RQ1 | Fine-tuning, pre-declared hypotheses H1-H3, Holm correction |
| 6.6   | RQ2  | Topic discovery (LDA vs NMF, K sweep, coherence) |
| 3.5   | RQ2  | Anchored aspect coverage + detector validation |
| 6.3b  | both | Aspect coverage as a ladder rung: does it beat the write-time null? |
| 7     | both | Error analysis, interpretability, the per-review explain card |
| 8.1   | RQ2  | Counterfactual lift with a length-matched placebo arm |
| 8.2   | RQ2  | The Guide product, with measured dP per tip type |
```

- [ ] **Step 3: Verify the claim in Step 1 against the notebook**

Read cell 0's existing text once more and confirm no other paragraph already promises a
guidance metric. If one does, reconcile rather than duplicate.

- [ ] **Step 4: Checkpoint**

Save `..._T2_reframe.ipynb`.

---

## Task 3: Topic discovery — LDA and NMF with a K sweep

The rubric's Topic Models technique, and its named "try several variants and explain
each" requirement.

**Files:**
- Create: new Stage 6.6 cells, after cell 50

**Interfaces:**
- Consumes: `df[TEXT_BOW]`, `tr_mask`, `CACHE_DIR`, `SAMPLE_SIZE`, `SEED`
- Produces: `topic_table -> pd.DataFrame` with columns `[method, k, coherence]`;
  `best_k_lda: int`; `best_k_nmf: int`; printed top-12 terms per topic for both methods

- [ ] **Step 1: Write the contract assert**

```python
assert set(topic_table.columns) == {"method", "k", "coherence"}
assert set(topic_table["method"]) == {"LDA", "NMF"}
assert sorted(topic_table.loc[topic_table.method == "LDA", "k"]) == [5, 10, 15, 20, 30]
```

- [ ] **Step 2: Run and confirm it fails**

Expected: `NameError: name 'topic_table' is not defined`.

- [ ] **Step 3: Fit the sweep**

Fit on TRAIN documents only. `c_v` coherence comes from gensim; NMF from sklearn.

```python
from gensim.corpora import Dictionary
from gensim.models import LdaModel, CoherenceModel
from sklearn.decomposition import NMF

K_GRID    = [5, 10, 15, 20, 30]
_tr_texts = df.loc[tr_mask, TEXT_BOW].fillna("").tolist()
_tokens   = [t.split() for t in _tr_texts]

_dic = Dictionary(_tokens)
_dic.filter_extremes(no_below=20, no_above=0.5)     # drop hapax + ubiquitous terms
_corpus = [_dic.doc2bow(t) for t in _tokens]

_cv   = TfidfVectorizer(min_df=20, max_df=0.5)      # NMF works on tf-idf
_Xtr  = _cv.fit_transform(_tr_texts)
_vocab = np.array(_cv.get_feature_names_out())

rows, lda_models, nmf_models = [], {}, {}
for k in K_GRID:
    lda = LdaModel(corpus=_corpus, id2word=_dic, num_topics=k,
                   random_state=SEED, passes=5, chunksize=2000)
    c = CoherenceModel(model=lda, texts=_tokens, dictionary=_dic,
                       coherence="c_v").get_coherence()
    rows.append({"method": "LDA", "k": k, "coherence": c}); lda_models[k] = lda
    print(f"LDA k={k:>2}  c_v={c:.4f}", flush=True)

    nmf = NMF(n_components=k, random_state=SEED, init="nndsvda", max_iter=400).fit(_Xtr)
    nmf_topics = [[_vocab[i] for i in comp.argsort()[::-1][:20]] for comp in nmf.components_]
    c = CoherenceModel(topics=nmf_topics, texts=_tokens, dictionary=_dic,
                       coherence="c_v").get_coherence()
    rows.append({"method": "NMF", "k": k, "coherence": c}); nmf_models[k] = (nmf, nmf_topics)
    print(f"NMF k={k:>2}  c_v={c:.4f}", flush=True)

topic_table = pd.DataFrame(rows)
best_k_lda = int(topic_table.query("method == 'LDA'").set_index("k")["coherence"].idxmax())
best_k_nmf = int(topic_table.query("method == 'NMF'").set_index("k")["coherence"].idxmax())
print(f"\nbest K by c_v -> LDA {best_k_lda}, NMF {best_k_nmf}")
```

- [ ] **Step 4: Run and confirm the asserts pass**

Expected: ten printed coherence lines, then the two best-K values.

- [ ] **Step 5: Plot the coherence curves**

```python
plt.figure(figsize=(6, 4))
for m, g in topic_table.groupby("method"):
    plt.plot(g["k"], g["coherence"], "o-", label=m)
plt.xlabel("number of topics K"); plt.ylabel("c_v coherence")
plt.title("Topic-model selection: coherence vs K"); plt.legend()
plt.tight_layout(); plt.show()
```

- [ ] **Step 6: Print the topics for inspection and name them**

```python
print(f"=== LDA, K={best_k_lda} ===")
for i, t in lda_models[best_k_lda].show_topics(num_topics=-1, num_words=12, formatted=False):
    print(f"  T{i:>2}: " + " ".join(w for w, _ in t))
print(f"\n=== NMF, K={best_k_nmf} ===")
for i, t in enumerate(nmf_models[best_k_nmf][1]):
    print(f"  T{i:>2}: " + " ".join(t[:12]))
```

- [ ] **Step 7: Write the interpretation markdown**

State plainly what the topics turned out to be. The expected outcome on Yelp is that
they split by **cuisine / business type** (mexican, nails, hotel) rather than by
reviewable **aspect**. If that is what you see, report it as the finding and as the
empirical justification for the anchored layer in Task 4 — not as a failure. Compare what
LDA found against what NMF found; they usually differ, and saying how is the "explain
each variant" the rubric asks for.

- [ ] **Step 8: Checkpoint**

Save `..._T3_topics.ipynb`.

---

## Task 4: Anchored aspect coverage, with a validated detector

**Files:**
- Create: new **Stage 3.5** cells, immediately after the Stage 3.4 feature-screening cells
- Modify: cell 12 (add `ASPECT_COLS` to the column roles)

**Placement revised 2026-07-31 after Task 4 review (human-adjudicated).** This stage was
originally specified as Stage 6.7, after topic discovery. That is wrong: aspect coverage
is a **model feature**, and the ladder that consumes it (Task 5) sits earlier in the
notebook at Stage 6.3. A cold top-to-bottom run would therefore execute the ladder before
the aspect columns existed and raise `KeyError: ['asp_food', ...]`. The bug is invisible
interactively — re-running the ladder after the aspect cell works fine — so it would have
survived until the first clean Colab run. Moved to **Stage 3.5** so that all feature
construction completes before any model runs, which also makes the aspect columns
available to the Stage-4 TF-IDF baseline. Cost: the MiniLM encoder is loaded here rather
than reusing the Stage-6.1 instance.

**Derive the contract from `ASPECTS`, do not hard-code five.** If the Step-7 quality gate
rejects an aspect, dropping it must be a one-line edit. Write the Step-1 asserts and every
consumer against `ASPECTS` / `len(ASPECT_COLS)` rather than the literal 5, so `ASPECTS`
is the single source of truth. Raised by the Task 4 implementer.

**Interfaces:**
- Consumes: `df`, `tr_mask`, `CACHE_DIR`, `SAMPLE_SIZE`, `SEED`
- Produces:
  - `ASPECTS: dict[str, list[str]]`
  - `aspect_centroids(encoder, aspects) -> dict[str, np.ndarray]` (unit-norm, 384-d)
  - `detect_aspects(texts, centroids, thresholds) -> pd.DataFrame` (binary columns,
    one row per text, index aligned to the caller's)
  - `ASPECT_COLS: list[str]` = `["asp_food", "asp_service", "asp_price",
    "asp_logistics", "asp_ambience"]`, plus `aspect_count`
  - `ASPECT_THRESHOLDS: dict[str, float]`

- [ ] **Step 1: Write the contract assert**

```python
assert set(ASPECTS) == {"food", "service", "price", "logistics", "ambience"}
assert ASPECT_COLS == [f"asp_{a}" for a in
                       ["food", "service", "price", "logistics", "ambience"]]
assert df[ASPECT_COLS].isin([0, 1]).all().all(), "coverage must be binary"
assert (df["aspect_count"] == df[ASPECT_COLS].sum(axis=1)).all()
assert FORBIDDEN.isdisjoint(ASPECT_COLS)
```

- [ ] **Step 2: Run and confirm it fails**

Expected: `NameError: name 'ASPECTS' is not defined`.

- [ ] **Step 3: Define the seed phrases**

Phrases, not bare words — they embed far better than single tokens.

```python
ASPECTS = {
    "food":      ["the food tasted", "the dish was delicious", "portion size",
                  "the flavour was", "we ordered the menu items", "it was overcooked"],
    "service":   ["the staff were attentive", "our server was friendly",
                  "the waiter ignored us", "customer service was", "the manager helped us",
                  "they were rude to us"],
    "price":     ["it cost about fifteen dollars", "the prices are reasonable",
                  "overpriced for what you get", "good value for money",
                  "the bill came to", "cheap and affordable"],
    "logistics": ["parking was easy to find", "we waited forty minutes for a table",
                  "they take reservations", "the location is hard to reach",
                  "open late on weekends", "the line was out the door"],
    "ambience":  ["the atmosphere was cozy", "it was very loud inside",
                  "the decor is modern", "nice patio seating", "the place felt cramped",
                  "clean and well lit"],
}
ASPECT_COLS = [f"asp_{a}" for a in ASPECTS]
```

- [ ] **Step 4: Build the centroids and the detector**

```python
from sentence_transformers import SentenceTransformer
_enc = SentenceTransformer("all-MiniLM-L6-v2")

def aspect_centroids(encoder, aspects=None):
    """Unit-norm mean embedding of each aspect's seed phrases."""
    aspects = ASPECTS if aspects is None else aspects
    out = {}
    for a, phrases in aspects.items():
        v = encoder.encode(phrases, convert_to_numpy=True, normalize_embeddings=True)
        m = v.mean(axis=0)
        out[a] = m / (np.linalg.norm(m) + 1e-12)
    return out

def _sentences(text):
    """Sentence split, dropping fragments too short to carry an aspect."""
    return [s.strip() for s in nltk.sent_tokenize(str(text)) if len(s.split()) >= 3]

def detect_aspects(texts, centroids, thresholds, encoder=None, index=None, batch=256):
    """A review COVERS aspect a if any of its sentences is closer than thresholds[a] to
    a's centroid. Sentence-level, because a 300-word review averages away a single
    sentence about parking."""
    encoder = _enc if encoder is None else encoder
    texts   = list(texts)
    sents, owner = [], []
    for i, t in enumerate(texts):
        for s in _sentences(t):
            sents.append(s); owner.append(i)
    if not sents:
        return pd.DataFrame(0, index=range(len(texts)), columns=ASPECT_COLS)
    E = encoder.encode(sents, batch_size=batch, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=True)
    owner = np.asarray(owner)
    cov = pd.DataFrame(0, index=range(len(texts)), columns=ASPECT_COLS, dtype=int)
    for a, c in centroids.items():
        hit = (E @ c) >= thresholds[a]                    # both sides unit-norm -> cosine
        if hit.any():
            cov.loc[np.unique(owner[hit]), f"asp_{a}"] = 1
    cov.index = range(len(texts)) if index is None else index
    return cov
```

- [ ] **Step 5: Hand-label 100 TRAIN reviews**

Without this the detector is another unchecked heuristic — exactly the instructor's
criticism. Print a sample and record judgements.

```python
_lab_idx = (df[df["split"] == "train"]
            .sample(100, random_state=SEED).index)          # TRAIN only
for j, i in enumerate(_lab_idx):
    print(f"\n--- {j} (idx {i}) ---\n{str(df.loc[i, 'text'])[:600]}")
```

Record your judgements as a dict, one row per labelled review:

```python
# 1 = the review says something about this aspect, 0 = it does not.
HAND_LABELS = {
    # <position in _lab_idx>: dict(food=?, service=?, price=?, logistics=?, ambience=?),
    # fill all 100
}
assert len(HAND_LABELS) == 100, "label all 100 before tuning thresholds"
```

- [ ] **Step 6: Tune one threshold per aspect on the hand labels**

```python
_gold = pd.DataFrame([HAND_LABELS[j] for j in range(100)], index=_lab_idx)
_cent = aspect_centroids(_enc)

_sents, _owner = [], []
for i in _lab_idx:
    for s in _sentences(df.loc[i, "text"]):
        _sents.append(s); _owner.append(i)
_E = _enc.encode(_sents, convert_to_numpy=True, normalize_embeddings=True)
_owner = np.asarray(_owner)

ASPECT_THRESHOLDS = {}
print(f"{'aspect':11s} {'thr':>5s} {'P':>6s} {'R':>6s} {'F1':>6s}")
for a, c in _cent.items():
    sim  = _E @ c
    best = (0.0, 0.35)
    for thr in np.arange(0.20, 0.61, 0.01):
        pred = pd.Series(0, index=_lab_idx)
        hit  = sim >= thr
        if hit.any():
            pred.loc[np.unique(_owner[hit])] = 1
        tp = int(((pred == 1) & (_gold[a] == 1)).sum())
        fp = int(((pred == 1) & (_gold[a] == 0)).sum())
        fn = int(((pred == 0) & (_gold[a] == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[0]:
            best = (f1, float(thr), tp / max(tp + fp, 1), tp / max(tp + fn, 1))
    ASPECT_THRESHOLDS[a] = best[1]
    print(f"{a:11s} {best[1]:5.2f} {best[2]:6.3f} {best[3]:6.3f} {best[0]:6.3f}")
```

- [ ] **Step 6b: Report detector F1 on HELD-OUT labels (added after peer review)**

Tuning the thresholds to maximise F1 on the same 100 labels and then *reporting* that F1
makes the number in-sample of threshold selection. It is not an estimate of detector
quality, and the 0.60 gate could be cleared by overfitting five cut-offs to 100 rows.

Split the labelled set: tune on 70, report on the held-out 30. Print both side by side and
gate on the **held-out** figure. With 30 held-out reviews the estimate is noisy — disclose
that as a limitation rather than using it as a reason to skip the split.

```python
_perm = np.random.default_rng(SEED).permutation(len(_lab_idx))
_tune, _hold = _lab_idx[_perm[:70]], _lab_idx[_perm[70:]]
# fit ASPECT_THRESHOLDS on _tune only, then report both:
print(f"{'aspect':11s} {'thr':>5s} {'F1_tune':>8s} {'F1_HELDOUT':>11s}")
```

- [ ] **Step 7: Gate on detector quality**

```python
assert min(ASPECT_THRESHOLDS.values()) > 0.0, "thresholds not tuned"
# A detector below ~0.6 F1 on any aspect is too noisy to drive tips or a counterfactual.
# Fix the seed phrases for that aspect and re-tune rather than proceeding.
```

- [ ] **Step 8: Score the whole frame and cache it**

```python
ASP_PARQUET = CACHE_DIR / f"aspects_{SAMPLE_SIZE}.parquet"
if ASP_PARQUET.exists():
    _cov = pd.read_parquet(ASP_PARQUET)
    assert len(_cov) == len(df), "aspect cache predates this sample - delete and re-run"
else:
    _cov = detect_aspects(df["text"].astype(str), _cent, ASPECT_THRESHOLDS, index=df.index)
    _cov.to_parquet(ASP_PARQUET)
df[ASPECT_COLS]     = _cov[ASPECT_COLS].values
df["aspect_count"]  = df[ASPECT_COLS].sum(axis=1)
print(df[ASPECT_COLS + ["aspect_count"]].mean().round(3))
```

- [ ] **Step 9: Run the Step-1 asserts and confirm they now pass**

- [ ] **Step 10: Register the columns in cell 12**

Add `ASPECT_COLS` and `aspect_count` beside `TAB_COLS` / `QUAL_COLS`, with a comment
recording that aspects are a deterministic function of the review's own text and are
therefore write-time. Add the same disjointness assert the other blocks have:

```python
assert FORBIDDEN.isdisjoint(ASPECT_COLS), "forbidden col in ASPECT_COLS"
assert not (set(ASPECT_COLS) & set(QUAL_COLS)), "ASPECT_COLS must be its own block"
```

- [ ] **Step 11: Report coverage against usefulness**

```python
print("useful-rate by number of aspects covered (TRAIN):")
print(df[df.split == "train"].groupby("aspect_count")[TARGET].agg(["size", "mean"]).round(3))
```

- [ ] **Step 12: Checkpoint**

Save `..._T4_aspects.ipynb`.

---

## Task 5: Aspect coverage as a ladder rung

Ties RQ2's feature back into RQ1's existing comparison, and subjects it to the same
keep/drop discipline as everything else.

**Files:**
- Modify: cell 35 (`make_pipe`, `resolve_cols`), cell 40 (`LADDER_NULLS`, `frames`,
  `_WT_ALLOWED`)

**Interfaces:**
- Consumes: `ASPECT_COLS` from Task 4
- Produces: two new ladder rows —
  `"[WT] Aspect-only null (5 aspects) + {LR,HGB}"` and
  `"[WT] WRITE-TIME NULL + aspects + {LR,HGB}"`

- [ ] **Step 1: Write the contract assert**

```python
_cols = resolve_cols("aspect")
assert _cols == ASPECT_COLS, f"aspect mode must resolve to ASPECT_COLS, got {_cols}"
assert set(resolve_cols("qual+meta+aspect", tab_cols=WT_TAB_COLS)) <= _WT_ALLOWED
```

- [ ] **Step 2: Run and confirm it fails**

Expected: `AssertionError: unknown mode component(s) {'aspect'} in mode='aspect'` from
the existing guard inside `make_pipe`/`resolve_cols`.

- [ ] **Step 3: Add the aspect block to `make_pipe` (cell 35)**

Add the parameter, the allowed-component set, the infrastructure guard, and the
transformer. Keep the late-binding idiom the existing code documents.

```python
def make_pipe(emb_prefix, n_dim, mode, clf, l2_emb=False, tab_cols=None, qual_cols=None,
              aspect_cols=None):
    tab_cols    = TAB_COLS    if tab_cols    is None else tab_cols
    qual_cols   = QUAL_COLS   if qual_cols   is None else qual_cols
    aspect_cols = ASPECT_COLS if aspect_cols is None else aspect_cols
    parts   = set(mode.split("+"))
    unknown = parts - {"text", "meta", "qual", "len", "aspect"}
    assert not unknown, f"unknown mode component(s) {unknown} in mode={mode!r}"
    for _name, _cols in (("tab_cols", tab_cols), ("qual_cols", qual_cols),
                         ("aspect_cols", aspect_cols)):
        assert not [c for c in _cols if c.startswith("_")], (
            f"infrastructure col in {_name}: {[c for c in _cols if c.startswith(chr(95))]}")
    emb_cols = [f"{emb_prefix}_{i}" for i in range(n_dim)]
    transformers = []
    if "text"   in parts: transformers.append(("emb", Normalizer() if l2_emb else "passthrough", emb_cols))
    if "meta"   in parts: transformers.append(("tab",  StandardScaler(), list(tab_cols)))
    if "qual"   in parts: transformers.append(("qual", StandardScaler(), list(qual_cols)))
    if "len"    in parts: transformers.append(("len",  StandardScaler(), list(LEN_COLS)))
    if "aspect" in parts: transformers.append(("asp",  StandardScaler(), list(aspect_cols)))
    assert transformers, f"mode={mode!r} selected no columns"
    return Pipeline([("ct", ColumnTransformer(transformers, remainder="drop")), ("clf", clf)])
```

- [ ] **Step 4: Mirror it in `resolve_cols` (cell 35)**

```python
def resolve_cols(mode, tab_cols=None, qual_cols=None, aspect_cols=None):
    tab_cols    = TAB_COLS    if tab_cols    is None else tab_cols
    qual_cols   = QUAL_COLS   if qual_cols   is None else qual_cols
    aspect_cols = ASPECT_COLS if aspect_cols is None else aspect_cols
    parts, cols = set(mode.split("+")), []
    if "text"   in parts: cols += ["<embeddings>"]
    if "meta"   in parts: cols += list(tab_cols)
    if "qual"   in parts: cols += list(qual_cols)
    if "len"    in parts: cols += list(LEN_COLS)
    if "aspect" in parts: cols += list(aspect_cols)
    return cols
```

- [ ] **Step 5: Put the aspect columns into the shared frame (cell 40)**

```python
def frames(emb, prefix):
    full = pd.concat([make_emb_frame(emb, df.index, prefix),
                      df[TAB_COLS + QUAL_COLS + ASPECT_COLS]], axis=1)
    return full[tr_mask], full[va_mask], full[te_mask]
```

- [ ] **Step 5b: Do NOT add `ASPECT_COLS` to `LADDER_COLS` (found in Task 4 review)**

`LADDER_COLS = TAB_COLS + QUAL_COLS` lives in the Stage-3 run cell (anchor
`FEAT_PARQUET = CACHE_DIR`) and is immediately followed by
`assert not (set(LADDER_COLS) - set(df.columns))`. The aspect columns are materialised in
Stage 3.5, which runs *after* that cell, so adding them to `LADDER_COLS` fails there —
**before** the ladder — and its assert message misdirects, telling the user to delete
`yelp_featured_*.parquet` and re-run from the Stage-2 sample cell, which is the wrong
cache entirely. The aspect existence and no-NaN asserts belong inside Stage 3.5, where the
columns are created. Leave `LADDER_COLS` alone.

- [ ] **Step 6: Extend the write-time allow-list and add the rungs (cell 40)**

```python
_WT_ALLOWED = set(WT_TAB_COLS) | set(QUAL_COLS) | set(ASPECT_COLS)

LADDER_NULLS = [
    ("len",              dict(),                     "[WT] Length-only null (log_char_len)"),
    ("qual",             dict(),                     "[WT] Surface-only null (text stats)"),
    ("aspect",           dict(),                     "[WT] Aspect-only null (5 aspects)"),
    ("meta",             dict(tab_cols=WT_TAB_COLS), "[WT] Rating floor (stars + rating_extreme)"),
    ("qual+meta",        dict(tab_cols=WT_TAB_COLS), "[WT] WRITE-TIME NULL (rating + surface)"),
    ("qual+meta+aspect", dict(tab_cols=WT_TAB_COLS), "[WT] WRITE-TIME NULL + aspects"),
    ("meta",             dict(),                     "[HS] Snapshot meta (7 cols)"),
    ("qual+meta",        dict(),                     "[HS] CHEAP NULL (snapshot meta + surface)"),
]
```

- [ ] **Step 7: Re-run cell 40 and read the two new rows**

Expected: the resolved-column print now lists the aspect rungs, the `[WT]` audit asserts
pass, and the val table gains four rows. The question this answers: does
`WRITE-TIME NULL + aspects` beat `WRITE-TIME NULL` at a **matched classifier**?

- [ ] **Step 8: Add the descriptive pair in cell 49**

Not a new hypothesis — the m=3 family is closed. Interval only, no p-value.

```python
ASPECT_NULL = "[WT] WRITE-TIME NULL (rating + surface) + HGB"
ASPECT_ADD  = "[WT] WRITE-TIME NULL + aspects + HGB"
DESCRIPTIVE_PAIRS = [
    ((HS_BEST or HS_TEXT), _null_at(CHEAP, _clf_of(HS_BEST or HS_TEXT))),
    (META_ONLY, RATING),
    (ASPECT_ADD, ASPECT_NULL),          # RQ2's feature, measured on RQ1's ladder
]
```

- [ ] **Step 8b: Add the Stage 6.3b interpretation markdown (added after Task 4 review)**

The roadmap in cell 0 promised a Stage 6.8, *"Aspect coverage as a ladder rung: does it
beat the write-time null?"*, but this task adds rungs to the **existing** ladder rather
than creating a new stage — so without this step the roadmap names a stage that does not
exist, and the table jumps 6.6 → 6.8 with nothing in between. Raised by the Task 4
implementer.

Fix it by writing what the roadmap promises: a short `### 6.3b · Does aspect coverage beat
the write-time null?` markdown subsection placed immediately after the ladder's output
cell. It reads the two new rungs off the ladder table already computed above and answers
the one question RQ2's feature has to answer. Include:

- the `[WT] WRITE-TIME NULL + aspects` vs `[WT] WRITE-TIME NULL` gap at a **matched
  classifier**, and the aspect-only rung against the length-only ruler;
- a `> **TO FILL AFTER RUNNING:**` placeholder for the actual numbers — do not invent them;
**Numbered 6.3b, not 6.8, and placed adjacent to the ladder (revised after Task 5 review).**
The aspect rungs are computed inside the Stage-6.1-6.3 ladder cell, so the subsection that
interprets them belongs beside that output. But the ladder precedes Stages 6.4-6.6, so a
section numbered 6.8 sitting there reads out of order against every other header in the
notebook and against the roadmap's own declared order. Keep the adjacency, number it 6.3b,
and move the roadmap row to sit directly after the 6.1-6.3 row.

- one sentence on how to read a null result honestly: aspect coverage failing to beat the
  write-time null would NOT invalidate RQ2. The counterfactual in Stage 8.1 asks a
  different question — whether *adding* a missing aspect moves the probability for an
  individual review — and a feature can be weak in aggregate while an intervention on it
  still lifts a specific draft. Say that here rather than letting a weak rung read as a
  failed deliverable.

- [ ] **Step 9: Checkpoint**

Save `..._T5_aspect_rung.ipynb`.

---

## Task 6: Counterfactual lift with a length-matched placebo arm

> **SHIPPED at `81bedc9` — code blocks below are historical.** The two-arm names in
> this section (`dp_placebo`, `dwords_placebo`) were superseded during implementation.
> Later tasks must use the **as-built interface table** further down, not these blocks.

**REVISED 2026-07-31 after external peer review. Read this before the steps.**

Four changes, in order of importance.

**(a) Three arms, not two.** A redundant-aspect placebo is not a pure length control. The
first mention of *service* opens a new topical direction in embedding space; a second
*food* sentence is a near-duplicate of a direction already present, and MiniLM mean-pool
moves less for the near-duplicate. So the redundant placebo can absorb *less* than pure
length, and the two-arm DiD would then **overstate** the aspect effect by folding in topic
novelty. Add a third arm: a **neutral pad** — a length-matched train sentence the detector
scores below *every* aspect threshold. Report all three contrasts:

| Contrast | Reads as |
| :--- | :--- |
| `dp(treat) − dp(neutral)` | effect of adding an aspect-bearing sentence vs generic text |
| `dp(redundant) − dp(neutral)` | effect of topic novelty / redundancy alone |
| `dp(treat) − dp(redundant)` | new aspect vs an aspect already covered — **the headline** |

**(b) The estimand is a scorer response, and must be named that way.** This measures
whether *our deployed scorer* raises P when a draft gains a sentence our detector marks as
covering a missing aspect. It is **not** real voter behaviour, not causal usefulness, and
not "writing this will earn votes". Every reported sentence must carry that framing. The
same honesty bar that ruled out the LLM rewrite applies here.

**(c) Disclose the MiniLM circularity.** The detector's centroids and the scorer's
`X_sbert` come from the same encoder. Splicing a sentence near the *service* centroid
therefore adds a vector in a direction the embedding already represents. That is a fair
test of the product loop — detect, tip, edit, re-score — but it is **not** independent
evidence that aspects are a latent beyond what SBERT already encodes. It also predicts a
weak Stage-6.3b ΔAUC, so a strong DiD beside a flat rung is expected rather than
contradictory. Say so in one sentence; do not leave the pair unexplained.

**(d) Report donor provenance.** Donors are train sentences drawn from reviews with a
known `useful` label, and SBERT-similarity selection tends to favour specific, well-written
prose. Report the donor pool's useful-rate per arm so a reader can see whether the
treatment arm injected "useful-sounding prose" rather than "aspect *a*".

**Not a defect — the arms are already paired.** Peer review read the spec's eligibility
prose as defining two different populations. The code applies **both** conditions with `&`
to the same rows, so every unit is a `(review, missing aspect)` pair scored in all arms on
the same review. The prose is what misleads; the estimand is paired. Keep it that way, and
print the denominators so it is visible.

**Not a multiple-comparison problem either.** Every missing aspect of an eligible review
becomes its own unit — we enumerate rather than select — so there is no data-dependent
choice of which aspect to intervene on. Units from one review share a user and are held
together by the `_user_id` cluster bootstrap.


The committed evaluation for RQ2. Develop on **val**; test is scored once, in Task 9.

**Files:**
- Create: new Stage 8.1 cells, before the Guide

**Interfaces:**
- Consumes: `ASPECTS`, `ASPECT_COLS`, `ASPECT_THRESHOLDS`, `_cent`, `_enc`, `detect_aspects`,
  `_sentences`, `final` (the shipped calibrated model), `full_sb`, `cluster_boot_idx`
- Produces:
  - `build_sentence_bank(frame) -> pd.DataFrame[sent, aspect, n_words]`
  - `boot_mean_diff(a, b, groups, B, seed) -> (mean, lo, hi, p)`
  - `counterfactual_pass(frame, bank, split) -> pd.DataFrame` with columns
    `[idx, user_id, aspect, dp_treat, dp_placebo, dwords_treat, dwords_placebo]`

- [ ] **Step 1: Note why re-scoring is simple here, then write the contract assert**

The shipped model is `SBERT[text+meta]+HGB`: its columns are `sbert_0..383` plus
`TAB_COLS`. **No `TAB_COLS` entry changes when the text is edited** (`stars`,
`business_avg_stars`, `user_*`, the `rating_*` trio are all independent of the review
text). So a counterfactual re-score needs **only** a fresh SBERT embedding of the spliced
text. Assert that, so a later refactor that adds `qual` to the shipped model fails loudly
here instead of silently producing an inconsistent input.

```python
_shipped_cols = list(full_sb.columns)
assert all(c.startswith("sbert_") or c in TAB_COLS for c in _shipped_cols), (
    "the shipped model now uses columns that CHANGE when the text is edited "
    "(e.g. qual/aspect). The counterfactual must recompute them too - update "
    "counterfactual_pass before trusting any dP.")
```

- [ ] **Step 2: Write the contract assert for the machinery**

```python
_bank = build_sentence_bank(df[df.split == "train"])
assert set(_bank.columns) == {"sent", "aspect", "n_words"}
assert set(_bank["aspect"]) <= set(ASPECTS)
assert (_bank["n_words"] >= 3).all()
```

- [ ] **Step 3: Run and confirm it fails**

Expected: `NameError: name 'build_sentence_bank' is not defined`.

- [ ] **Step 4: Build the donor sentence bank from TRAIN only**

A donor must be *unambiguous* — clearly about one aspect and not another — or the splice
adds two aspects and the arm stops being clean.

```python
def build_sentence_bank(frame, margin=0.05, max_words=30):
    """TRAIN sentences that clearly belong to exactly one aspect, PLUS a neutral pool.

    The neutral pool (aspect == "_neutral") holds sentences that clear NO aspect threshold.
    It is the pure length-and-tokens control for the third arm: it adds words and adds no
    aspect signal, which a redundant-aspect sentence does not do.

    A sentence qualifies for aspect a if it clears a's threshold AND beats every other
    aspect's similarity by `margin`. Ambiguous sentences are discarded: splicing one
    would add two aspects at once and the treatment arm would no longer isolate a."""
    sents = []
    for t in frame["text"].astype(str):
        sents.extend(s for s in _sentences(t) if len(s.split()) <= max_words)
    sents = sorted(set(sents))
    E = _enc.encode(sents, batch_size=256, convert_to_numpy=True,
                    normalize_embeddings=True, show_progress_bar=True)
    names = list(_cent)
    S = np.column_stack([E @ _cent[a] for a in names])          # (n_sent, n_aspect)
    rows = []
    for j, a in enumerate(names):
        others = np.delete(S, j, axis=1).max(axis=1)
        ok = (S[:, j] >= ASPECT_THRESHOLDS[a]) & (S[:, j] - others >= margin)
        for i in np.where(ok)[0]:
            rows.append({"sent": sents[i], "aspect": a, "n_words": len(sents[i].split())})
    # Neutral pool: below EVERY aspect threshold -> no aspect signal at all.
    below_all = np.ones(len(sents), dtype=bool)
    for j, a in enumerate(names):
        below_all &= S[:, j] < ASPECT_THRESHOLDS[a]
    for i in np.where(below_all)[0]:
        rows.append({"sent": sents[i], "aspect": "_neutral",
                     "n_words": len(sents[i].split())})
    bank = pd.DataFrame(rows)
    print(bank.groupby("aspect")["sent"].size().to_string())
    assert (bank["aspect"] == "_neutral").sum() >= 200, (
        "neutral donor pool too small for the third arm; loosen max_words or widen the "
        "sentence filter rather than reusing an aspect donor as a pad")
    return bank
```

- [ ] **Step 5: Run and confirm the Step-2 asserts pass**

Expected: a per-aspect donor count. If any aspect has fewer than ~200 donors, loosen
`margin` to 0.03 and re-run.

- [ ] **Step 6: Write the clustered mean-difference bootstrap**

`paired_boot` computes AUCs and cannot be reused unchanged; this is a mean difference.
`cluster_boot_idx` is reused as-is.

```python
def boot_mean_diff(a, b, groups, B=2000, seed=SEED):
    """95% cluster-bootstrap CI for mean(a) - mean(b), paired row-wise, clustered on
    `groups` (the reviewer). Returns (observed, lo, hi, one_sided_p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    groups = np.asarray(groups)
    assert a.shape == b.shape == groups.shape, "arms and cluster key must align row-wise"
    d = a - b
    draws = np.array([d[idx].mean() for idx in cluster_boot_idx(groups, B, seed=seed)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float((draws <= 0).mean())
```

- [ ] **Step 7: Implement the three-arm pass**

```python
def counterfactual_pass(frame, bank, split, rng_seed=SEED, max_rows=None):
    """One row per (review, missing aspect), scored in FOUR variants of the same review.

      arm 0  original
      arm 1  treatment  - splice a donor covering the MISSING aspect a
      arm 2  redundant  - splice a length-matched donor covering an aspect r ALREADY has
      arm 3  neutral    - splice a length-matched donor covering NO aspect (the pure pad)

    All four are the SAME review, so every contrast is paired within the unit. Arm 2 minus
    arm 3 isolates topic novelty; arm 1 minus arm 2 is the headline aspect effect."""
    rng = np.random.default_rng(rng_seed)
    sub = frame[frame["split"] == split]
    n_split = int((frame["split"] == split).sum())
    # BOTH conditions, on the SAME rows: >=1 covered (so a redundant donor exists) AND
    # >=1 missing (so there is something to add). This is what makes the DiD paired.
    sub = sub[(sub[ASPECT_COLS].sum(axis=1) >= 1) & (sub[ASPECT_COLS].sum(axis=1) < len(ASPECT_COLS))]
    if max_rows is not None:
        sub = sub.iloc[:max_rows]

    by_aspect = {a: g.reset_index(drop=True) for a, g in bank.groupby("aspect")}
    neutral   = by_aspect.get("_neutral")
    assert neutral is not None and len(neutral), "no neutral donors; re-run the bank builder"

    def _closest(pool, n_words):
        return pool.iloc[int((pool["n_words"] - n_words).abs().values.argmin())]

    jobs, meta, dropped = [], [], 0
    for i, row in sub.iterrows():
        base = str(row["text"])
        have = [a for a in ASPECTS if row[f"asp_{a}"] == 1]
        miss = [a for a in ASPECTS if row[f"asp_{a}"] == 0]
        pool_p = pd.concat([by_aspect[h] for h in have if h in by_aspect], ignore_index=True) \
                 if any(h in by_aspect for h in have) else None
        for a in miss:                      # ENUMERATE every missing aspect - never select
            pool_t = by_aspect.get(a)
            if pool_t is None or not len(pool_t) or pool_p is None or not len(pool_p):
                dropped += 1
                continue
            d_t = pool_t.iloc[int(rng.integers(len(pool_t)))]
            d_p = _closest(pool_p,  d_t["n_words"])        # length-matched, redundant aspect
            d_n = _closest(neutral, d_t["n_words"])        # length-matched, no aspect
            jobs += [base,
                     base + " " + d_t["sent"],
                     base + " " + d_p["sent"],
                     base + " " + d_n["sent"]]
            meta.append({"idx": i, "user_id": row["_user_id"], "aspect": a,
                         "dwords_treat":     int(d_t["n_words"]),
                         "dwords_redundant": int(d_p["n_words"]),
                         "dwords_neutral":   int(d_n["n_words"]),
                         "donor_useful_treat": float(d_t.get("donor_useful", np.nan)),
                         "donor_useful_redundant": float(d_p.get("donor_useful", np.nan))})

    print(f"[{split}] reviews in split {n_split:,} | eligible {len(sub):,} "
          f"| paired units {len(meta):,} | dropped for want of a donor {dropped:,}")
    print(f"[{split}] EXCLUDED from the DiD entirely: reviews covering ZERO aspects or "
          f"flagged unreadable - the Guide's hardest cases are outside the measured effect.")

    E = _enc.encode(jobs, batch_size=128, convert_to_numpy=True,
                    normalize_embeddings=True, show_progress_bar=True)
    tab = sub.loc[[m["idx"] for m in meta], TAB_COLS].reset_index(drop=True)

    def score(offset):
        emb = E[offset::4]
        X = pd.concat([make_emb_frame(emb, tab.index, "sbert"), tab], axis=1)
        return final.predict_proba(X[full_sb.columns])[:, 1]

    p0, p1, p2, p3 = (score(k) for k in range(4))
    out = pd.DataFrame(meta)
    out["dp_treat"]     = p1 - p0
    out["dp_redundant"] = p2 - p0
    out["dp_neutral"]   = p3 - p0
    return out
```

- [ ] **Step 8: Run it on VAL and sanity-check the arms**

```python
cf_val = counterfactual_pass(df, _bank, "val")
print(cf_val[["dp_treat", "dp_placebo", "dwords_treat", "dwords_placebo"]].describe().round(4))
assert abs(cf_val["dwords_treat"].mean() - cf_val["dwords_placebo"].mean()) < 2.0, (
    "the arms are not length-matched; the DiD would be confounded by word count")
```

- [ ] **Step 9: Report all three contrasts on VAL**

```python
_arms = {"treatment (new aspect)": "dp_treat",
         "redundant (aspect already covered)": "dp_redundant",
         "neutral pad (no aspect)": "dp_neutral"}
for lab, col in _arms.items():
    print(f"  mean dP, {lab:36s} = {cf_val[col].mean():+.4f}")

print("\ncontrasts (paired within (review, aspect) unit, cluster bootstrap on _user_id):")
for lab, a, b in [("aspect-bearing vs generic text", "dp_treat", "dp_neutral"),
                  ("topic novelty alone",            "dp_redundant", "dp_neutral"),
                  ("NEW aspect vs already-covered [HEADLINE]", "dp_treat", "dp_redundant")]:
    m, lo, hi, pv = boot_mean_diff(cf_val[a], cf_val[b], cf_val["user_id"].values)
    print(f"  {lab:42s} {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  one-sided p={pv:.4f}")

print(f"\nshare of treatment interventions with dp>0: {(cf_val['dp_treat'] > 0).mean():.3f}")
print(f"donor useful-rate  treatment {cf_val['donor_useful_treat'].mean():.3f} "
      f"| redundant {cf_val['donor_useful_redundant'].mean():.3f}   "
      f"(close together = the arms are not separated by donor quality)")
print("\nper-aspect headline contrast:")
print(cf_val.assign(did=cf_val.dp_treat - cf_val.dp_redundant)
            .groupby("aspect")[["dp_treat", "dp_redundant", "dp_neutral", "did"]]
            .mean().round(4).to_string())
```

**Read it as a scorer response, never as voter behaviour.** The number answers "does our
shipped scorer raise P when the draft gains a sentence our detector marks as covering the
missing aspect", which is evidence about the model and the product loop, not about what
real Yelp readers would vote.

- [ ] **Step 10: Pre-declare RQ2's hypothesis in markdown, before any test run**

```markdown
**RQ2 hypothesis (pre-declared, independent family, m=1).** H4: the aspect effect
`dP(aspect) - dP(placebo)` is greater than zero. Declared here before the test split is
scored for RQ2. It is NOT added to the H1-H3 family in cell 49 - that family was closed
before the data were read, and widening it after the fact would be the data-dependent
choice that section warns against. With m=1 no Holm correction applies.
```

- [ ] **Step 11: Show qualitative examples, good and bad**

```python
_s = cf_val.assign(did=cf_val.dp_treat - cf_val.dp_placebo).sort_values("did")
for tag, r in [("LARGEST LIFT", _s.iloc[-1]), ("LARGEST DROP", _s.iloc[0])]:
    print(f"\n=== {tag}: +{r['aspect']}  DiD={r['did']:+.4f} ===")
    print(str(df.loc[r["idx"], "text"])[:400])
```

Read them. If the splices are absurd for the venue, tighten donor selection to pick the
donor most similar to the target review rather than at random, and note the change.

- [ ] **Step 12: Checkpoint**

Save `..._T6_counterfactual.ipynb`.

---

## Task 7: Rebuild the Guide on aspects and measured lift

**Files:**
- Modify: cells 59, 60

**Interfaces:**
- Consumes: `ASPECT_COLS`, `cf_val`, the surviving features from Task 1
- Produces: `guide_tips(row, lift_table) -> list[str]`

- [ ] **Step 1: Write the contract assert**

```python
_lift = (cf_val.loc[cf_val["splice_fits"].fillna(True)]
         .assign(did=lambda d: d.dp_treat - d.dp_redundant)
         .groupby("aspect")["did"].mean())        # headline contrast, window-fitting units only
_r = df[df.split == "val"].iloc[0]
_t = guide_tips(_r, _lift)
assert isinstance(_t, list) and 1 <= len(_t) <= 4
assert all(isinstance(s, str) for s in _t)
```

- [ ] **Step 2: Run and confirm it fails**

Expected: `TypeError: guide_tips() takes 1 positional argument but 2 were given`.

- [ ] **Step 3: Replace `guide_tips`**

Every aspect tip now carries a **measured** lift instead of a guessed threshold.

```python
def guide_tips(row, lift_table, max_tips=4):
    """Tips for a draft review, ordered by MEASURED counterfactual lift.

    Aspect tips are interventional: `lift_table` is the difference-in-differences from
    Stage 8.1, i.e. the gain that remained after subtracting a length-matched placebo,
    so the number is about the aspect and not about the extra words. Feature tips stay
    CORRELATIONAL and only fire for features that survived Stage-3 screening."""
    tips = []
    missing = [(a, float(lift_table.get(a, 0.0))) for a in ASPECTS if row[f"asp_{a}"] == 0]
    for a, lift in sorted(missing, key=lambda t: -t[1]):
        if lift <= 0:
            continue                                   # never recommend a measured non-gain
        tips.append(f"Cover {a}: your draft says nothing about {a}. In our test, adding a "
                    f"real sentence about {a} raised P(useful) by {lift:+.3f} on average, "
                    f"over and above simply writing more.")
    # Found in Task 4 review: a review with no sentence of >=3 words is UNREADABLE to the
    # detector, so its coverage is all-zero for want of input, not for want of content.
    # Emitting five "you never mentioned X" tips for it would be a false accusation.
    if int(row.get("aspect_count", 0)) == 0 and not _has_usable_sentence(row["text"]):
        return ["This draft is too short for us to tell what it covers - add a sentence "
                "or two of detail and we can give specific suggestions."]
    if "word_count" in QUAL_COLS and row["word_count"] < SHORT_WORDS:
        tips.append(f"Add detail: this draft is ~{int(row['word_count'])} words. "
                    f"Useful-rate rises with length in our data (see Stage 1) - "
                    f"correlational, not measured as an intervention.")
    if not tips:
        return ["This draft already covers every aspect we track and shows the traits "
                "associated with useful reviews in our data."]
    return tips[:max_tips]
```

- [ ] **Step 4: Delete the stale hardcoded rates**

Remove `0.28 → 0.66` from every tip string. Those are dev-slice `char_len` quartiles and
they contradict HEx2's submitted `25% → 82%`. Recompute `SHORT_WORDS` from the reporting
run rather than leaving it at the guessed 60:

```python
SHORT_WORDS = int(df.loc[df.split == "train", "word_count"].quantile(0.25))
print(f"SHORT_WORDS = {SHORT_WORDS} (25th pct of TRAIN word_count on this run)")
```

- [ ] **Step 5: Update the demo cell 60**

```python
_te_rows = df[df["split"] == "val"]        # dev on val; switch to test only in Task 9
for i in range(3):
    r = _te_rows.iloc[i]
    print(f"\n--- review #{i} | covers: "
          f"{[a for a in ASPECTS if r[f'asp_{a}'] == 1]} ---")
    print("  text:", str(r["text"])[:220].replace("\n", " "))
    for t in guide_tips(r, _lift):
        print("   tip:", t)
```

- [ ] **Step 6: Rewrite the Stage-8 markdown (anchor `## Stage 8 - Guide`)**

That cell currently says the Guide is "descriptive… NOT causal". That was true of the old
rules layer. It is now half true: aspect tips are backed by a measured intervention with
a placebo control; length tips remain correlational. Say exactly that, and do not
overclaim causality — the counterfactual measures the model's response to an edit, which
is evidence about the model, not proof about real Yelp voters.

**Second location, do not miss it.** The same correlational framing appears again in the
closing section (anchor `Back to the research question`), which describes the Guide as
"the model's own drivers become the concrete writing tips". Reconcile both, or the
notebook will contradict its own opening cell in two places. Found during Task 2 review.

- [ ] **Step 7: Checkpoint**

Save `..._T7_guide.ipynb`.

---

## Task 8: RQ1 repairs

**Files:**
- Modify: cells 33, 36, 45, 49, 57, 63

**Interfaces:**
- Consumes: existing `make_calibrated`, `baseline_pipe`, `cal_base`
- Produces: `base_prob_cal` that a single monotone map explains; ModernBERT rows inside
  `ci_probs`

- [ ] **Step 1: Write the F1 contract assert**

The explain card's drivers must attribute the probability the card displays. That holds
only if the calibrated score is a monotone function of `baseline_pipe`'s decision
function.

```python
from scipy.stats import spearmanr
_rank = spearmanr(baseline_pipe.decision_function(te[TEXT_BOW]), base_prob_cal)[0]
assert _rank > 0.999, (
    f"explain card is misattributing: calibrated p is not a monotone map of the LR score "
    f"the drivers come from (Spearman {_rank:.4f}). CalibratedClassifierCV is averaging "
    f"several refit clones.")
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: an AssertionError with a Spearman well below 1.0. This is finding F1,
independently confirmed by peer review.

- [ ] **Step 3: Add an `ensemble` parameter to `make_calibrated` (cell 33)**

```python
def make_calibrated(estimator, method="isotonic", cv=5, ensemble=True):
    """`ensemble=True` (sklearn's default) averages one (estimator, calibrator) pair per
    fold. That is good for the SHIPPED model, but it destroys attribution: the averaged
    output is not a monotone map of any single estimator's score, so coefficient-based
    explanations no longer explain the number shown. Pass ensemble=False for anything
    the explain card displays."""
    try:
        return CalibratedClassifierCV(estimator=estimator, method=method, cv=cv,
                                      ensemble=ensemble)
    except TypeError:
        return CalibratedClassifierCV(base_estimator=estimator, method=method, cv=cv,
                                      ensemble=ensemble)
```

- [ ] **Step 4: Use it for the explain-card baseline (cell 36)**

```python
cal_base = make_calibrated(tfidf_pipe(best_min_df),
                           cv=group_cv(tr[TEXT_BOW], ytr, tr["_user_id"]),
                           ensemble=False).fit(tr[TEXT_BOW], ytr)
base_prob_cal = cal_base.predict_proba(te[TEXT_BOW])[:, 1]
```

With `ensemble=False`, sklearn fits the calibrator on out-of-fold predictions and then
refits the estimator once on all of train — a single model, a single isotonic map.

- [ ] **Step 5: Re-run the Step-1 assert and confirm it passes**

- [ ] **Step 6: Fix the stale comment in cell 57**

The claim "base_prob_cal (isotonic) is a MONOTONE map of this same LR score" is now
true, but only because of Step 4. Say so, and name the assert that enforces it, so the
next person cannot silently revert `ensemble`.

- [ ] **Step 7: Put ModernBERT into the CI machinery (cell 45)**

```python
row_ft = evaluate(yte, p_test, f"{name} [text] (fine-tuned)")
add_result(results, row_ft); record(row_ft)
test_probs[f"{name} [text] (fine-tuned)"] = p_test          # <-- was missing

full = pd.concat([make_emb_frame(emb, df.index, name.lower()), df[TAB_COLS]], axis=1)
run_and_eval(make_pipe(name.lower(), emb.shape[1], "text+meta", new_clf("HGB"), l2_emb=True),
             full[tr_mask], ytr, full[te_mask], yte, f"{name} [text+meta] + HGB", results,
             store=test_probs)                               # <-- was missing
```

- [ ] **Step 8: Add the descriptive pair in cell 49**

```python
FT_ROW    = "ModernBERT [text+meta] + HGB"
FROZEN_EQ = "[HS] SBERT [text+meta] + HGB"
if FT_ROW in ci_probs and FROZEN_EQ in ci_probs:
    DESCRIPTIVE_PAIRS.append((FROZEN_EQ, FT_ROW))
```

Note this pair violates the matched-**budget** rule only if one side was tuned; neither
was, so it is legitimate. It stays descriptive — the m=3 family is closed.

- [ ] **Step 9: Rewrite conclusion 4 (cell 63)**

Replace the claim that frozen SBERT beats the fine-tuned encoder with:

- the point estimates and the **paired CI** from Step 8;
- a plain statement that the gap is a **statistical tie** under the notebook's own rule
  (median bootstrap SD ≈ 0.012, so gaps below ~0.024 are not interpretable);
- disclosure of **F3**: `encode_meanpool` (cell 44) embeds every row with an encoder
  fine-tuned on the train labels, so the HGB fits encoder-memorised train vectors and
  predicts genuinely out-of-sample test vectors. The text-only row is unaffected — its
  probabilities come from the classifier head;
- disclosure of **F4**: `MAX_LEN=256` truncates the dominant length signal, and
  ModernBERT's long context is therefore unused;
- the conclusion: this is **not a clean negative result** about ModernBERT's capability,
  and it is reported as a point estimate rather than a finding.

- [ ] **Step 10: Checkpoint**

Save `..._T8_rq1_repairs.ipynb`.

---

## Task 9: Reporting run at 40k

**Files:**
- Modify: cell 5; then run the notebook end to end

**Interfaces:**
- Consumes: everything above
- Produces: the reportable figures for both research questions

- [ ] **Step 1: Freeze the code**

No edits after this point except transcribing numbers into markdown. Every threshold,
every seed phrase, every hand label is fixed.

- [ ] **Step 1b: Lock the aspect thresholds — do NOT re-label (added after peer review)**

`LAB_FP` binds the 100 hand labels to the sample they were read from, and
`reservoir_sample_mature` draws a different set at `k=40_000` than at the development size
with no overlap guarantee. Taken naively that means re-labelling 100 reviews, which is
hours of human work for no methodological gain.

Do this instead:

1. Label and validate the detector **once**, on the development sample, with the held-out
   split from Task 4 Step 6b.
2. Record the resulting `ASPECT_THRESHOLDS` verbatim in the notebook as a locked literal,
   with the held-out F1 per aspect beside it.
3. At 40k, **apply the locked thresholds** — skip tuning entirely. The `LAB_FP` assert must
   permit this path: labels are required only when thresholds are being *fitted*, not when
   they are being applied.

This is legitimate because a threshold is a global cosine cut-off, not a sample-specific
quantity. Disclose it in those words: *"the aspect detector was validated on the
development sample against held-out hand labels; the 40k reporting run applies those locked
thresholds without re-tuning."* State the development sample size explicitly so a reader
knows what the validation rests on.

- [ ] **Step 2: Switch to the reporting sample**

```python
DEV = False        # SAMPLE_SIZE -> 40_000, matching the N committed in HEx2
```

- [ ] **Step 3: Decide the fine-tune**

Leave `FT_MODELS` as is only if you have ~90 spare minutes on a T4. Otherwise set
`FT_MODELS = {}` — the downstream code already handles an absent encoder
(`p_test is None` → `continue`) — and state in conclusion 4 that the fine-tune was run
at the development sample only.

- [ ] **Step 4: Run top to bottom, honouring the restart**

Cell 43 requires exactly one `Runtime > Restart session` immediately before Stage 6.4.
Budget ~1.5h without the fine-tune. Every cache misses at 40k, so both 7M-line streaming
passes run.

- [ ] **Step 5: Score RQ2 on test, exactly once**

```python
cf_test = counterfactual_pass(df, _bank, "test")
_fit = cf_test.loc[cf_test["splice_fits"].fillna(True)]      # arm-symmetric window subset
_m, _lo, _hi, _p = boot_mean_diff(_fit["dp_treat"], _fit["dp_redundant"],
                                  _fit["user_id"].values)
print(f"H4 aspect effect = {_m:+.4f}  95% CI [{_lo:+.4f}, {_hi:+.4f}]  one-sided p={_p:.4f}")
print(f"topic-novelty arm (redundant) = {_fit['dp_redundant'].mean():+.4f}")
print(f"pure-length arm  (neutral)    = {_fit['dp_neutral'].mean():+.4f}")
print(f"eligible test reviews scored: {cf_test['idx'].nunique():,}")
```

- [ ] **Step 6: Regenerate every quoted number**

Sweep all markdown cells for figures. Known stale sources: the "10k dev slice" prose in
cells 41, 50, 61–66; `0.28 → 0.66` in cell 59; "n=2011" and "SE ≈ 0.012" in cells 48 and
50; `SAMPLE_SIZE=20_000` in cell 0. At 40k the test split is ~8,000 rows and
SE(AUC) ≈ 0.006, so the tie/no-tie language in conclusion 4 must be re-derived, not
copied.

- [ ] **Step 7: Write the RQ2 results section**

Report, in this order: detector precision/recall per aspect; the aspect rung vs the
write-time null (interval, descriptive); the length effect; the aspect effect with its
CI and H4's verdict; the per-aspect breakdown; the eligible-review denominator; and two
qualitative splices, one that worked and one that did not.

- [ ] **Step 8: State the limitations honestly**

At minimum: the counterfactual measures the **model's** response to an edit, which is
evidence about the model rather than proof about real Yelp voters; donor sentences come
from other reviews and may not fit the venue; the aspect detector is anchored on
hand-written seed phrases validated against 100 hand labels by the authors, not by an
independent annotator, so no inter-annotator agreement is available; `categories` was
declared in HEx2 and left unused.

- [ ] **Step 9: Final checkpoint**

Save `..._FINAL_40k.ipynb`.

---

## Self-Review

**Spec coverage.** §2 two RQs → Task 2. §3 R1 screening → Task 1; R2 F1 → Task 8 Steps
1–6; R3 conclusion 4 → Task 8 Steps 7–9; R4 tip numbers → Task 7 Step 4 and Task 9 Step
6. §4 A → Task 3; B → Task 4; C → Task 5; D → Task 6; E → Task 7. §5 evaluation table →
Tasks 4, 5, 6. §6 ordering → task order. §7 sample-size policy → Tasks 0 and 9. §8
out-of-scope → nothing built for it; Monroe log-odds and `categories` are explicitly
absent, with `categories` documented in Task 9 Step 8. §9 risks → the LDA-topics risk is
Task 3 Step 7, the detector risk is Task 4 Steps 5–7, the splice-absurdity risk is Task 6
Step 11, the length confound is Task 6 Steps 7–9, the family-widening risk is Task 6 Step
10, the 40k risk is Task 9 Step 3. §10 rubric map → no task; it is a reading aid.

**Placeholder scan.** One deliberate blank remains: `HAND_LABELS` in Task 4 Step 5 cannot
be pre-filled — it is human judgement over 100 specific reviews. Its shape, its assert,
and the code consuming it are all fully specified. Task 0 Step 3 carries a
`# <-- set 10_000 to the number Step 1 printed` marker, which is resolved by the step
immediately above it.

**Type consistency.** `detect_aspects` returns a frame of `ASPECT_COLS`; Task 4 Step 8
assigns `.values` into `df` and Task 5 reads `df[ASPECT_COLS]` — consistent.
`counterfactual_pass` returns `dp_treat` / `dp_redundant` / `dp_neutral` / `splice_fits` / `user_id`; `boot_mean_diff(a, b,
groups)` is called with exactly those in Tasks 6 and 9 — consistent. `guide_tips(row,
lift_table)` is two-argument at definition and at both call sites — consistent.
`build_sentence_bank` produces `[sent, aspect, n_words]` and `counterfactual_pass`
consumes `d_t["sent"]` / `d_t["n_words"]` — consistent. `make_pipe` and `resolve_cols`
both gain `aspect_cols` with the same default — consistent.
