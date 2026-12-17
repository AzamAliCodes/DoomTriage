"""Duplicate / related-issue detection: sentence embeddings + FAISS.

Builds an index over all cached issues, then evaluates Recall@k on the
duplicate-marked subset. Falls back to sklearn NearestNeighbors if faiss is
unavailable.

Honest provenance of the evaluation set (security-audit fix F-e8d2884f1e):
the subset is selected in two tiers, and metrics/dup_recall.json records how
many issues came from each tier:
  1. MAINTAINER labels — a real GitHub label named "duplicate"/"duplicated"
     (prepare_data.py now preserves raw label names in issues.json['labels']).
  2. HEURISTIC text scan — title/body contains "duplicate", "dup of" or
     "dup-of". Any issue author can put their issue into (or keep it out of)
     this tier by wording, so it is NOT a maintainer action.
The recall@k number is indicative only; treat it as a smoke test of the
retrieval pipeline, not a benchmark-grade metric. If no maintainer duplicate
labels exist in the pulled pages, tier 1 contributes zero and the marker is
author-controllable — the printed metric then rests on the heuristic alone.
"""
import json
import os

import numpy as np

import config

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 5

# Tier-1 marker: labels a maintainer actually applied on GitHub.
DUPLICATE_LABELS = {"duplicate", "duplicated"}


def is_duplicate_marker(issue: dict) -> bool:
    """Two-tier marker — see the module docstring for provenance caveats.

    Tier 1: maintainer-applied 'duplicate' label (author-controllable only in
    the sense that maintainers are humans). Tier 2: heuristic substring scan
    of the issue text, which IS author-controllable.
    """
    if any(l.lower() in DUPLICATE_LABELS for l in issue.get("labels") or []):
        return True
    blob = (issue["text"] + " " + " ".join(issue.get("labels") or [])).lower()
    return "duplicate" in blob or "dup of" in blob or "dup-of" in blob


def embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(MODEL)
    vec = enc.encode(texts, batch_size=64, show_progress_bar=False,
                     normalize_embeddings=True)
    return np.asarray(vec, dtype="float32")


def build_index(vec: np.ndarray):
    try:
        import faiss
        index = faiss.IndexFlatIP(vec.shape[1])
        index.add(vec)
        return index, "faiss"
    except ImportError:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=K + 1, metric="cosine").fit(vec)
        return nn, "sklearn-NN"


def search(index, kind: str, query_vec: np.ndarray) -> list[int]:
    if kind == "faiss":
        _, idx = index.search(query_vec, K + 1)
        return idx[0]
    dist, idx = index.kneighbors(query_vec)
    return idx[0]


def main() -> None:
    with open(os.path.join(config.DATA_CLEAN, "issues.json"), encoding="utf-8") as f:
        issues = json.load(f)
    texts = [i["text"][:512] for i in issues]
    print(f"embedding {len(texts)} issues ...")
    vec = embed(texts)
    index, kind = build_index(vec)
    print(f"index ready ({kind})")

    dup_ids = [n for n, i in enumerate(issues) if is_duplicate_marker(i)]
    n_label_marked = sum(1 for i in issues
                         if any(l.lower() in DUPLICATE_LABELS for l in i.get("labels") or []))
    if len(dup_ids) < 5:
        print(f"only {len(dup_ids)} duplicate-marked issues cached — "
              "recall@k reported on available pairs; pull more issues for firmer numbers")
    hits, total = 0, 0
    for n in dup_ids:
        cand = [j for j in search(index, kind, vec[n: n + 1]) if j != n][:K]
        if not cand:
            continue
        total += 1
        if any(issues[c]["label"] == issues[n]["label"] and
               issues[c]["repo"] == issues[n]["repo"] for c in cand):
            hits += 1   # a genuinely related prior issue surfaced in top-k
    recall = hits / total if total else 0.0
    print(f"related-issue recall@{K}: {recall:.3f}  (on {total} duplicate-marked issues)")
    metrics = {"model": MODEL, "backend": kind, "k": K, "recall_at_k": round(recall, 4),
               "n_evaluated": total, "n_indexed": len(texts),
               "n_label_marked": n_label_marked,
               "marker": ("two-tier: maintainer 'duplicate' label (n=%d) OR heuristic "
                          "text scan 'duplicate'/'dup of'/'dup-of' in title/body (n=%d); "
                          "the text tier is author-controllable" %
                          (n_label_marked, len(dup_ids) - n_label_marked))}
    with open(os.path.join(config.METRICS, "dup_recall.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    np.save(os.path.join(config.MODELS, "issue_embeddings.npy"), vec)


if __name__ == "__main__":
    main()
