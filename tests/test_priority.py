"""priority.priority_score / priority.tier edge cases."""
import pytest

from priority import priority_score, tier


def _score(text, **meta):
    return priority_score({"text": text, **meta})


# ---- zero-signal floor ----
def test_empty_text_scores_zero():
    s, reasons = _score("")
    assert s == 0 and reasons == []


def test_boring_text_scores_zero():
    s, reasons = _score("Please add a button somewhere in the settings page.")
    assert s == 0 and reasons == []


def test_missing_meta_defaults_to_zero():
    s, _ = priority_score({"text": "plain words only"})   # no comments/reactions keys
    assert s == 0


# ---- individual signals ----
def test_crash_wording_adds_30():
    s, reasons = _score("Application crash with a segfault traceback")
    assert s == 30 and any("crash" in r for r in reasons)


def test_severity_keywords_add_25():
    s, reasons = _score("This causes data loss in the export step")
    assert s == 25 and any("severity" in r for r in reasons)


def test_regression_claim_adds_20():
    s, _ = _score("This is a regression, it used to work before the update")
    assert s == 20


def test_version_hint_adds_10():
    s, reasons = _score("Fails on version 2.3.1")
    assert s == 10 and any("version" in r for r in reasons)


def test_comments_signal_adds_10():
    s, _ = priority_score({"text": "neutral words", "comments": 5})
    assert s == 10


def test_reactions_signal_adds_15():
    s, _ = priority_score({"text": "neutral words", "reactions": 5})
    assert s == 15


def test_below_threshold_activity_ignored():
    assert priority_score({"text": "neutral words", "comments": 4})[0] == 0
    assert priority_score({"text": "neutral words", "reactions": 4})[0] == 0


# ---- aggregate + clamp ----
def test_all_signals_sum_and_cap_at_100():
    s, _ = priority_score({"text": "crash segfault data loss regression v1.2.3",
                           "comments": 9, "reactions": 9})
    assert s == 100            # raw sum is 110 -> clamped


def test_score_never_negative_or_over_100():
    for text in ("", "crash", "x" * 500, "data loss security deadlock corrupt"):
        s, _ = _score(text, comments=100, reactions=100)
        assert 0 <= s <= 100


def test_score_is_deterministic():
    issue = {"text": "crash traceback", "comments": 3, "reactions": 2}
    assert priority_score(issue) == priority_score(issue)


# ---- tier boundaries ----
@pytest.mark.parametrize("score,want", [
    (0, "LOW"), (29, "LOW"), (30, "MEDIUM"), (59, "MEDIUM"),
    (60, "HIGH"), (100, "HIGH"),
])
def test_tier_boundaries(score, want):
    assert tier(score) == want
