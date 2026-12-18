"""Split-integrity tests: the leakage story must hold on the real cache.

If data/clean/*.json is missing (fresh clone before run_all.py), the tests
skip instead of failing — the pipeline generates them.
"""
import json
import os

import pytest

import config

CLEAN = config.DATA_CLEAN


def _load(name):
    path = os.path.join(CLEAN, f"{name}.json")
    if not os.path.exists(path):
        pytest.skip(f"{name}.json not found — run prepare_data.py first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _ids(data):
    return {(d["repo"], d["number"]) for d in data}


def test_pairwise_disjoint_splits():
    train = _ids(_load("train"))
    test_in = _ids(_load("test_inrepo"))
    test_x = _ids(_load("test_crossrepo"))
    assert train & test_in == set(), "train and in-repo test overlap -> temporal leakage"
    assert train & test_x == set(), "train and cross-repo test overlap -> holdout leakage"
    assert test_in & test_x == set(), "the two test sets must not share issues"


def test_holdout_repo_absent_from_train():
    train = _load("train")
    leak = [d for d in train if d["repo"] in config.HOLDOUT_REPOS]
    assert not leak, (f"{config.HOLDOUT_REPOS} must contribute ZERO train issues "
                      "(the leak fixed in the pilot is guarded here)")


def test_labels_are_within_taxonomy():
    for name in ("train", "test_inrepo", "test_crossrepo"):
        for d in _load(name):
            assert d["label"] in config.CLASSES, f"bad label {d['label']!r} in {name}"


def test_temporal_split_is_monotone():
    """Per repo, every in-repo test issue must be at least as new as the
    newest train issue of that repo (test is the temporal tail)."""
    train = _load("train")
    test_in = _load("test_inrepo")
    newest_train = {}
    for d in train:
        newest_train[d["repo"]] = max(newest_train.get(d["repo"], ""), d["created_at"])
    for d in test_in:
        assert d["repo"] in newest_train or d["repo"] in config.HOLDOUT_REPOS
        if d["repo"] in newest_train:
            assert d["created_at"] >= newest_train[d["repo"]], (
                f"{d['repo']}#{d['number']} is older than the train tail -> leakage")


def test_issues_json_preserves_raw_github_labels():
    """Contract added with the dup-detection fix: issues.json carries the
    raw label names so evaluation can consult maintainer actions."""
    for d in _load("issues"):
        assert isinstance(d.get("labels"), list), f"missing labels on {d['repo']}#{d['number']}"


def test_minority_classes_have_real_support():
    """The class-starvation fix: question/documentation must exist beyond a
    token handful after the targeted data pull."""
    from collections import Counter
    counts = Counter(d["label"] for d in _load("issues"))
    for cls in ("documentation", "question"):
        assert counts[cls] >= 10, (
            f"{cls} has only {counts[cls]} examples — run data_pull.py --by-label")
