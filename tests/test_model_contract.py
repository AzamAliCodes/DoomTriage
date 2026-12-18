"""Model contract tests: both shipped models load and behave like classifiers.

4 classes, probabilities, sum-to-1 — the contract the dashboard relies on.
Skips (does not fail) when an artifact is absent, e.g. on a fresh clone
without `python run_all.py`.
"""
import os

import pytest

import config


def test_baseline_model_contract():
    path = os.path.join(config.MODELS, "baseline.joblib")
    if not os.path.exists(path):
        pytest.skip("models/baseline.joblib missing — run baseline.py first")
    import joblib
    clf = joblib.load(path)
    probs = clf.predict_proba(["Application crashes with a traceback when saving"])
    assert probs.shape == (1, 4), "baseline must output exactly 4 class probabilities"
    assert float(probs[0].sum()) == pytest.approx(1.0, abs=1e-6)
    assert set(clf.classes_) == set(config.CLASSES)
    pred = clf.predict(["Application crashes with a traceback when saving"])[0]
    assert pred in config.CLASSES


def test_finetuned_model_contract():
    ft_dir = os.path.join(config.MODELS, "finetune")
    if not os.path.isdir(ft_dir):
        pytest.skip("models/finetune/ missing — run train_finetune.py first")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ft_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(ft_dir)
    mdl.eval()

    # the shipped checkpoint must be the 4-class taxonomy, nothing else
    id2label = {int(k): v for k, v in mdl.config.id2label.items()}
    assert len(id2label) == 4
    assert set(id2label.values()) == set(config.CLASSES)

    inputs = tok("Docs: the installation page never mentions the Windows "
                 "prerequisite, please fix the documentation.",
                 truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(mdl(**inputs).logits, dim=-1)[0]
    assert len(probs) == 4
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-6)
    assert (probs >= 0).all() and (probs <= 1).all()
