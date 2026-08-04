# Serving note — which model the demo app runs (read this first)

**Serve the SBERT model. Do NOT serve YelpBERT.**

## The shipped model, exactly

`SBERT[text+meta]+HGB [tuned+isotonic]` — the notebook object named **`final`** (Stage 6 FINAL cell). Test ROC-AUC 0.7385, ECE 0.013.

The full scoring chain the app must reproduce:

1. **Encoder:** `sentence-transformers/all-MiniLM-L6-v2`, frozen, `normalize_embeddings=True` → 384 numbers per review text
2. **Tabular block:** the 7 `TAB_COLS` — `stars, user_review_count, user_fans, business_avg_stars, rating_dev, rating_dev_abs, rating_extreme`
3. **Feature frame:** embeddings + tabular, column order exactly `full_sb.columns` (the pipeline's ColumnTransformer selects by name)
4. **Score:** `final.predict_proba(X)[:, 1]` — this includes the isotonic calibration, so the output is an honest probability ("0.44" ≈ 44 of 100 such reviews get a useful vote)

Persist `final` with joblib from a session where it exists; do not refit.

## Why NOT YelpBERT (0.7483 tuned+isotonic — yes, it scores higher; still don't serve it)

- **Every product number was measured through the SBERT scorer** — the 16,682 counterfactual splices, the lift each Guide tip quotes (+0.0089 for price, etc.), the 8.3 demo. Serve YelpBERT and every tip in the app quotes a number measured on a different engine. This is the blocking reason.
- Stage 6.4c finished it with the identical recipe: **0.7483 [0.7367, 0.7594], paired +0.0099 [+0.0050, +0.0146] over the shipped model** — a real win on ranking. But its calibration is slightly worse (ECE 0.0177 vs 0.0130), and none of the Guide's evidence describes it.
- It is the **proven v2 engine**: serve it only after re-measuring the counterfactual and the tips through it (one GPU session). Until then the app's honest engine is SBERT.

## Do not load these artifacts into the app

- `ftd_modernbert_*` (YelpBERT embeddings/probs/model dir) — the 6.4b finding, not the product
- `ft_modernbert_*` (the in-sample 6.4 fine-tune) — disqualified from write-time claims entirely
- `w2v_*` — a comparison row, not the product

## One caveat for a live demo

Three of the 7 tabular columns (`user_review_count`, `user_fans`, `business_avg_stars`) are 2022-snapshot values. For a brand-new draft in the app you won't have them; the honest demo choices are (a) ask for them, (b) default them to the training medians and label the score "estimated", or (c) serve the write-time variant instead — `[WT] SBERT [text + write-time null]` (12 columns, all available at typing time, AUC 0.6927). Option (c) is the only one whose score is honestly "computable at write time"; the notebook's Stage 6 explains the distinction.
