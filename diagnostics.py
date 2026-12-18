"""Shared evaluation diagnostics: confusion matrix + per-issue latency.

Used by baseline.py, embed_lr.py, train_finetune.py and zero_shot_baseline.py
so every model row reports the SAME two extras:

  - a confusion matrix, written to
    results/confusion_matrix_<stem>_<split>.txt as a markdown table
    (rows = true class, columns = predicted class) and stored inside the
    metrics/<stem>_<split>.json as {"confusion_matrix": [[...]], "cm_labels": [...]}
  - CPU per-issue inference latency, batch=1, after warm-up calls:
    {"latency_ms": {"p50": .., "p95": .., "mean": .., "n": ..}}

The p95 number is what judges can compare against "triage 200 issues in a
minute" style claims; it is measured on whatever machine ran run_all.py.
"""
import os
import time

import numpy as np

import config

LATENCY_NOTE = "CPU, batch=1, per-issue end-to-end call, median of warm-up excluded"


def write_confusion_matrix(y_true, y_pred, labels, stem: str, split: str) -> list[list[int]]:
    """Render + save a confusion matrix; return it as a nested list for metrics."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    header = "| true \\ predicted | " + " | ".join(labels) + " |"
    sep = "|---" * (len(labels) + 1) + "|"
    rows = []
    for i, lab in enumerate(labels):
        cells = " | ".join(str(int(v)) for v in cm[i])
        rows.append(f"| **{lab}** (true) | {cells} |")
    table = "\n".join([f"### Confusion matrix — {stem} — {split}",
                       "", "Rows = true class, columns = predicted class.", "",
                       header, sep] + rows)
    path = os.path.join(config.RESULTS, f"confusion_matrix_{stem}_{split}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    return cm.tolist()


def latency_ms(fn, items: list, warmup: int = 3) -> dict:
    """Per-issue wall-clock latency of `fn(item)` in milliseconds.

    Runs `warmup` unmeasured calls first (first-touch import/cache effects
    would otherwise inflate p50), then times every item once, batch=1.
    """
    if not items:
        return {}
    for it in items[:warmup]:
        fn(it)
    times = []
    for it in items:
        t0 = time.perf_counter()
        fn(it)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {"p50": round(float(np.percentile(times, 50)), 2),
            "p95": round(float(np.percentile(times, 95)), 2),
            "mean": round(float(np.mean(times)), 2),
            "n": len(times), "note": LATENCY_NOTE}


def add_diagnostics(metrics: dict, y_true, y_pred, labels, stem: str, split: str,
                    latency: dict) -> dict:
    """Attach cm (file + JSON) and latency to a metrics dict; return it."""
    metrics["confusion_matrix"] = write_confusion_matrix(y_true, y_pred, labels,
                                                         stem, split)
    metrics["cm_labels"] = list(labels)
    metrics["latency_ms"] = latency
    return metrics
