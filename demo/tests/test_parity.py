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
