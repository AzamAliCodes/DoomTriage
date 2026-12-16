"""Baseline model: TF-IDF + Logistic Regression (the number to beat).

Evaluates on BOTH test sets and writes metrics/:
  baseline_inrepo.json     macro-F1, per-class F1, accuracy (temporal test)
  baseline_crossrepo.json  same metrics on unseen repos
  ../results/classification_report_{split}.txt
  ../results/confusion_matrix_baseline_{split}.txt   (diagnostics.py)
  models/baseline.joblib   fitted pipeline (used by the dashboard)
Latency: per-issue CPU predict time (batch=1) is stored in the metrics JSON
and surfaced in results_table.md by make_results.py.
"""
import json
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

import config
from diagnostics import add_diagnostics, latency_ms


def load(part: str) -> tuple[list, list]:
    with open(os.path.join(config.DATA_CLEAN, f"{part}.json"), encoding="utf-8") as f:
        data = json.load(f)
    return [d["text"] for d in data], [d["label"] for d in data]


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                                  min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=4.0,
                                   class_weight="balanced", random_state=config.RANDOM_SEED)),
    ])


def evaluate(model, X, y, split: str) -> None:
    pred = model.predict(X)
    macro = f1_score(y, pred, average="macro", labels=config.CLASSES)
    acc = accuracy_score(y, pred)
    report = classification_report(y, pred, labels=config.CLASSES, zero_division=0)
    print(f"\n=== {split} ===\nmacro-F1: {macro:.3f}   accuracy: {acc:.3f}")
    print(report)
    with open(os.path.join(config.RESULTS, f"classification_report_{split}.txt"), "w") as f:
        f.write(f"macro-F1: {macro:.3f}  accuracy: {acc:.3f}\n\n" + report)
    per_class = {}
    for line in report.splitlines():
        p = line.split()
        if p and p[0] in config.CLASSES:
            per_class[p[0]] = {"precision": float(p[-4]), "recall": float(p[-3]),
                               "f1": float(p[-2]), "support": int(float(p[-1]))}
    # batch=1 latency: one full predict() call per issue (vectorizer + clf)
    lat = latency_ms(lambda t: model.predict([t]), list(X))
    print(f"per-issue latency: p50 {lat['p50']} ms  p95 {lat['p95']} ms")
    metrics = add_diagnostics(
        {"model": "tfidf+logreg", "split": split, "macro_f1": round(macro, 4),
         "accuracy": round(acc, 4), "n_test": len(y), "per_class": per_class},
        y, pred, config.CLASSES, "baseline", split, lat)
    with open(os.path.join(config.METRICS, f"baseline_{split}.json"), "w") as f:
        json.dump(metrics, f, indent=2)


def main() -> None:
    X_tr, y_tr = load("train")
    print(f"train: {len(X_tr)} issues")
    model = build_pipeline().fit(X_tr, y_tr)
    joblib.dump(model, os.path.join(config.MODELS, "baseline.joblib"))

    for split in ("test_inrepo", "test_crossrepo"):
        X, y = load(split)
        if X:
            evaluate(model, X, y, split)


if __name__ == "__main__":
    main()
