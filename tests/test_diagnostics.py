"""Diagnostics helpers + data_pull merge logic + dashboard smoke test."""
import json
import os
import time

import pytest

import config


# ---- diagnostics.latency_ms ----
def test_latency_ms_fields_and_ordering():
    from diagnostics import latency_ms
    lat = latency_ms(lambda x: time.sleep(0.001), list(range(12)), warmup=2)
    assert {"p50", "p95", "mean", "n"} <= set(lat)
    assert lat["n"] == 12
    assert lat["p95"] >= lat["p50"] >= 0


def test_latency_ms_empty_items():
    from diagnostics import latency_ms
    assert latency_ms(lambda x: None, []) == {}


# ---- diagnostics.write_confusion_matrix ----
def test_confusion_matrix_roundtrip():
    from diagnostics import write_confusion_matrix
    labels = ["bug", "feature"]
    y_true = ["bug", "bug", "feature"]
    y_pred = ["bug", "feature", "feature"]
    cm = write_confusion_matrix(y_true, y_pred, labels, "pytest_tmp", "unittest")
    assert cm == [[1, 1], [0, 1]]
    out = os.path.join(config.RESULTS, "confusion_matrix_pytest_tmp_unittest.txt")
    assert os.path.exists(out)
    with open(out, encoding="utf-8") as f:
        body = f.read()
    os.remove(out)          # keep the real results/ clean
    assert "| **bug** (true) | 1 | 1 |" in body


# ---- data_pull.merge_records ----
def test_merge_records_dedupes_and_sorts_newest_first():
    from data_pull import merge_records
    old = [{"number": 1, "created_at": "2026-01-01T00:00:00Z"},
           {"number": 2, "created_at": "2026-01-03T00:00:00Z"}]
    new = [{"number": 2, "created_at": "2026-01-03T00:00:00Z"},   # duplicate
           {"number": 3, "created_at": "2026-01-05T00:00:00Z"}]
    merged = merge_records(old, new)
    assert [r["number"] for r in merged] == [3, 2, 1]     # newest first, no dup


# ---- FastAPI backend smoke test (real model + cached issues) ----
def test_api_smoke():
    pytest.importorskip("fastapi")
    pytest.importorskip("transformers")
    import api

    health = api.health()
    assert health["status"] == "ok"
    # Issues are live-only: nothing is loaded until /api/repos/load fetches a repo.
    assert health["total_issues"] == 0

    pred = api.predict_issue(
        api.PredictRequest(
            title="RuntimeError: CUDA assert triggered in training",
            body="Full traceback after upgrade; worked on previous release.",
        )
    )
    assert pred["suggested_label"] in api.LABELS
    assert 0.0 <= pred["confidence"] <= 1.0
    assert 0 <= pred["priority"] <= 100
