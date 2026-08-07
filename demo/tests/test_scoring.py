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
