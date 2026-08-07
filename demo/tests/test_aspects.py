"""Pins the aspect detector's behavior on canonical probes.

The detector reads only sentences with >= 3 words (notebook Stage 3.5); zero
readable sentences means UNREADABLE, never "covers nothing". Thresholds are
the notebook's fitted values; service (thr 0.26, precision 0.775 on hand
labels) is deliberately permissive, so generic sentences often co-fire it -
the safe error direction for a tips product. These cases pin that fitted
behavior; a change here means the detector drifted, not that these
expectations were wrong.
"""
import pytest

from scoring import BUNDLE_DIR, Scorer

pytestmark = pytest.mark.skipif(
    not BUNDLE_DIR.exists(),
    reason="demo bundle not present - run the Stage 8.4-demo notebook cell and copy "
           "demo_bundle/ + the checkpoint into demo/artifacts/")

CASES = [
    # (text, expected covered aspects, expected readable)
    ("high prices, good services",            {"price", "service"},            True),
    ("high prices",                           set(),                           False),
    ("high prices. good services.",           set(),                           False),
    ("high prices though",                    {"price"},                       True),
    ("Great food!",                           set(),                           False),
    ("Great food here!",                      {"food"},                        True),
    ("The pasta was delicious.",              {"food", "service"},             True),
    ("The coffee was fresh and strong.",      {"ambience", "food", "service"}, True),
    ("The staff were very friendly.",         {"service"},                     True),
    ("The waiter ignored us all night.",      {"service"},                     True),
    ("It cost about twenty dollars.",         {"price"},                       True),
    ("The prices are a bit high.",            {"price"},                       True),
    ("We waited forty minutes for a table.",  {"logistics", "service"},        True),
    ("Parking was easy to find.",             {"logistics", "service"},        True),
    ("The atmosphere was cozy and warm.",     {"ambience"},                    True),
    ("It was very loud inside.",              {"ambience", "food", "service"}, True),
    ("The tacos were great and our server was kind. We paid $30 and parking was easy.",
                                              {"food", "logistics", "price", "service"}, True),
    ("I visited on a Tuesday afternoon.",     set(),                           True),
    ("My cousin recommended this spot to me.", set(),                          True),
]


@pytest.fixture(scope="module")
def scorer():
    return Scorer(BUNDLE_DIR.parent)


@pytest.mark.parametrize("text,want,want_readable", CASES,
                         ids=[c[0][:40] for c in CASES])
def test_detector_pinned(scorer, text, want, want_readable):
    cov, readable = scorer.coverage(text)
    got = {a for a, v in cov.items() if v}
    assert readable == want_readable
    assert got == want
