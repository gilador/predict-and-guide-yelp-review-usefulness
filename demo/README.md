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
7. Optional: `python demo/make_examples.py` builds demo/examples.json
   (one-click real-review examples; gitignored on purpose - dataset license).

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
