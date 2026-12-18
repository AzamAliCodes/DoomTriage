"""Merge metrics/*.json into results/results_table.md (paste into README/PPT).

Also rolls up:
  results/latency.md              per-model CPU latency table (p50/p95 ms/issue)
  results/confusion_matrices.md   every results/confusion_matrix_*.txt in one file
"""
import glob
import json
import os

import config

ROWS = [
    ("baseline", "test_inrepo", "TF-IDF + LogReg"),
    ("baseline", "test_crossrepo", "TF-IDF + LogReg (unseen repos)"),
    ("embedlr", "test_inrepo", "MiniLM-L6-v2 frozen + LogReg"),
    ("embedlr", "test_crossrepo", "MiniLM-L6-v2 frozen + LogReg (unseen repos)"),
    ("finetune", "test_inrepo", None),          # filled from the metrics' model field
    ("finetune", "test_crossrepo", None),
    ("zeroshot", "test_inrepo", None),          # so the table names the model ACTUALLY run
    ("zeroshot", "test_crossrepo", None),
]


def short_model(model: str) -> str:
    return (model.replace("sentence-transformers/all-", "")
                 .replace("typeform/", ""))


def nice_name(stem: str, metrics: dict) -> str:
    model = short_model(metrics.get("model", stem))
    if stem == "embedlr":
        return f"{model} (frozen) + LogReg"
    if stem == "finetune":
        return f"{model} fine-tuned"
    if stem == "zeroshot":
        return f"{model} zero-shot"
    return model


def main() -> None:
    lines = ["| Model | Test set | macro-F1 | accuracy | n | p95 ms/issue |",
             "|---|---|---|---|---|---|"]
    lat_lines = ["| Model | Test set | p50 ms | p95 ms | mean ms | n | note |",
                 "|---|---|---|---|---|---|---|"]
    for stem, split, nice in ROWS:
        path = os.path.join(config.METRICS, f"{stem}_{split}.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        label = nice if nice else nice_name(stem, m)
        lat = m.get("latency_ms", {})
        p95 = f"{lat['p95']:.1f}" if "p95" in lat else "—"
        lines.append(f"| {label} | {split} | {m['macro_f1']:.3f} | "
                     f"{m['accuracy']:.3f} | {m['n_test']} | {p95} |")
        if lat:
            lat_lines.append(f"| {label} | {split} | {lat['p50']:.1f} | {lat['p95']:.1f} "
                             f"| {lat.get('mean', 0):.1f} | {lat.get('n', m['n_test'])} "
                             f"| {lat.get('note', '')} |")

    # confusion-matrix rollup (every model x split written by diagnostics.py)
    cm_files = sorted(glob.glob(os.path.join(config.RESULTS, "confusion_matrix_*.txt")))
    if cm_files:
        cm_lines = ["# Confusion matrices (rows = true class, columns = predicted)", ""]
        for p in cm_files:
            with open(p, encoding="utf-8") as f:
                cm_lines += [f.read(), ""]
        with open(os.path.join(config.RESULTS, "confusion_matrices.md"), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(cm_lines))

    dup_path = os.path.join(config.METRICS, "dup_recall.json")
    if os.path.exists(dup_path):
        with open(dup_path, encoding="utf-8") as f:
            d = json.load(f)
        marker = d.get("marker", "heuristic text marker")
        lines += ["", f"Related-issue recall@{d['k']} on {d['n_evaluated']} "
                  f"duplicate-marked issues: **{d['recall_at_k']:.3f}** (backend: {d['backend']}, "
                  f"index: {d['n_indexed']} issues; maintainer-label-marked: "
                  f"{d.get('n_label_marked', 0)})",
                  f"*Provenance: the duplicate-marked subset uses {marker}. "
                  "The number is an indicative smoke test, not a benchmark-grade metric.*"]
    table = "\n".join(lines)
    with open(os.path.join(config.RESULTS, "results_table.md"), "w") as f:
        f.write(table + "\n")
    with open(os.path.join(config.RESULTS, "latency.md"), "w") as f:
        f.write("# Per-issue CPU inference latency (batch=1, this machine)\n\n"
                + "\n".join(lat_lines) + "\n")
    print(table)
    if cm_files:
        print(f"\nconfusion matrices -> results/confusion_matrices.md ({len(cm_files)} files)")


if __name__ == "__main__":
    main()
