"""DoomTriage FastAPI backend — serves ML predictions, FAISS related issues,
priority signals, evaluation metrics, and human-in-the-loop CSV decisions.

Run:
    python -m uvicorn api:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from functools import lru_cache, wraps
from typing import Literal

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config
from prepare_data import clean_text
from priority import priority_score, tier

LABELS = list(config.CLASSES)
NEEDS_REVIEW_MAX_PROB = 0.60
NEEDS_REVIEW_MIN_MARGIN = 0.15
DECISIONS_PATH = os.environ.get("DECISIONS_PATH") or os.path.join(
    config.ROOT, "triage_decisions.csv"
)
GITHUB_API = "https://api.github.com"

_CSV_LOCK = threading.Lock()
_CUSTOM_LOCK = threading.Lock()
_CUSTOM_REPOS: dict[str, list[dict]] = {}
_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

PRESETS = [
    {
        "id": "bug",
        "label": "Bug (crash)",
        "title": "RuntimeError: device-side assert triggered in loss",
        "body": (
            "Since upgrading to v2.1 the training loop crashes with a CUDA "
            "device-side assert inside the loss function. Full traceback "
            "below. Steps to reproduce: run examples/demo.py on any GPU. "
            "v1.9 worked fine — this looks like a regression."
        ),
    },
    {
        "id": "feature",
        "label": "Feature request",
        "title": "FR: add an option to export metrics to CSV",
        "body": (
            "It would be great to have a flag that dumps the evaluation "
            "metrics to a CSV file at the end of training. Most other "
            "frameworks support this and it makes comparing runs easier."
        ),
    },
    {
        "id": "documentation",
        "label": "Documentation gap",
        "title": "Docs: installation page missing the Windows prerequisite",
        "body": (
            "The installation guide does not mention that MSVC build tools "
            "are required on Windows. Following the docs step by step fails "
            "at the compile step. Please update the documentation."
        ),
    },
    {
        "id": "question",
        "label": "Usage question",
        "title": "How do I resume training from the last checkpoint?",
        "body": (
            "Is there a supported way to resume a interrupted run from the "
            "saved checkpoint? I could not find it in the docs. Any example "
            "would help. Thanks!"
        ),
    },
]


# --------------------------------------------------------------------------- #
# Model & index loaders (cached once in process)                              #
# --------------------------------------------------------------------------- #
_UNSET = object()


def _cached_loader(fn):
    """Memoize a slow loader and serialize concurrent first calls.

    lru_cache alone does not dedupe concurrent misses, so the startup warm-up
    and the first request could each load the transformer and double memory.
    """
    lock = threading.Lock()
    state = {"done": False, "value": None}

    @wraps(fn)
    def load(*args, **kwargs):
        if state["done"]:
            return state["value"]
        with lock:
            if not state["done"]:
                state["value"] = fn(*args, **kwargs)
                state["done"] = True
        return state["value"]

    load.peek = lambda: state["value"] if state["done"] else _UNSET
    return load


def _memory_limit_mb() -> int | None:
    """Container memory limit in MiB from cgroup, if explicitly set.

    Do NOT fall back to /proc/meminfo: inside a container that reports the
    host's RAM, not the container limit.
    """
    for path in (
        "/sys/fs/cgroup/memory.max",                    # cgroup v2
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",  # cgroup v1
    ):
        try:
            with open(path, encoding="ascii") as f:
                raw = f.read().strip()
        except OSError:
            continue
        if raw.isdigit():
            mb = int(raw) // (1024 * 1024)
            if 0 < mb < 1_000_000:  # ignore unlimited sentinels
                return mb
    return None


def _has_model_headroom() -> bool:
    """Whether this host can hold a torch transformer in memory.

    Render's free tier is 512 MB, which cannot load torch + the model. A paid
    instance (>= 2 GB) reports a cgroup limit that clears the threshold.
    """
    limit = _memory_limit_mb()
    if limit is not None:
        return limit >= 1500
    # No cgroup limit visible. Render sets RENDER=true; assume free tier (512 MB)
    # unless a larger cgroup limit was detected above.
    return os.environ.get("RENDER", "").strip().lower() != "true"


def _use_finetune() -> bool:
    forced = os.environ.get("DOOMTRIAGE_CLASSIFIER", "").strip().lower()
    if forced in {"baseline", "tfidf", "tf-idf"}:
        return False
    if forced in {"finetune", "transformer", "minilm"}:
        return True
    return _has_model_headroom()


def _can_load_embedder() -> bool:
    forced = os.environ.get("DOOMTRIAGE_EMBEDDER", "").strip().lower()
    if forced in {"0", "false", "no", "off"}:
        return False
    if forced in {"1", "true", "yes", "on"}:
        return True
    return _has_model_headroom()


def resolve_finetune_name() -> str:
    raw = None
    metrics_path = os.path.join(config.METRICS, "finetune_test_inrepo.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, encoding="utf-8") as f:
                raw = json.load(f).get("model")
        except Exception:
            raw = None
    if not raw:
        cfg_path = os.path.join(config.MODELS, "finetune", "config.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as f:
                    raw = json.load(f).get("_name_or_path")
            except Exception:
                raw = None
    if not raw:
        return "transformer (fine-tuned)"
    return f"{raw.split('/')[-1].replace('all-', '')} (fine-tuned)"


@_cached_loader
def get_classifier():
    ft_dir = os.path.join(config.MODELS, "finetune")
    has_finetune = os.path.isdir(ft_dir) and os.path.exists(
        os.path.join(ft_dir, "config.json")
    )
    use_finetune = has_finetune and _use_finetune()
    if has_finetune and not use_finetune:
        logging.getLogger("doomtriage").warning(
            "Low-memory host: serving TF-IDF baseline instead of the fine-tuned "
            "transformer (set DOOMTRIAGE_CLASSIFIER=finetune to override)."
        )
    if use_finetune:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(ft_dir)
        mdl = AutoModelForSequenceClassification.from_pretrained(ft_dir)
        mdl.eval()
        max_len = min(256, getattr(mdl.config, "max_position_embeddings", 512))
        id2label = {int(k): v for k, v in mdl.config.id2label.items()}
        return {
            "kind": "finetune",
            "tok": tok,
            "mdl": mdl,
            "torch": torch,
            "id2label": id2label,
            "max_len": max_len,
            "name": resolve_finetune_name(),
        }

    baseline_path = os.path.join(config.MODELS, "baseline.joblib")
    if os.path.exists(baseline_path):
        import joblib

        clf = joblib.load(baseline_path)
        return {"kind": "tfidf", "clf": clf, "name": "TF-IDF + LogReg"}
    return None


@_cached_loader
def get_embedder():
    # A HuggingFace download here can stall for minutes on a cold host. Use
    # only a model shipped in the image; opt in to downloads explicitly.
    if not _can_load_embedder():
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    allow_download = os.environ.get(
        "DOOMTRIAGE_ALLOW_MODEL_DOWNLOAD", ""
    ).strip().lower() in {"1", "true", "yes"}
    try:
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            local_files_only=not allow_download,
        )
    except Exception:
        return None


@_cached_loader
def get_related_index():
    emb_path = os.path.join(config.MODELS, "issue_embeddings.npy")
    issues_path = os.path.join(config.DATA_CLEAN, "issues.json")
    if not os.path.exists(emb_path) or not os.path.exists(issues_path):
        return None
    with open(issues_path, encoding="utf-8") as f:
        issues = json.load(f)
    vec = np.load(emb_path)
    if len(vec) != len(issues):
        return None
    try:
        import faiss

        index = faiss.IndexFlatIP(vec.shape[1])
        index.add(vec)
        backend = "faiss"
    except ImportError:
        index, backend = vec, "numpy"
    return {"issues": issues, "vec": vec, "index": index, "backend": backend}


def predict_many(bundle, texts: list[str]) -> list[dict] | None:
    if bundle is None:
        return None
    if bundle["kind"] == "finetune":
        tok, mdl, torch = bundle["tok"], bundle["mdl"], bundle["torch"]
        id2label = bundle["id2label"]
        out = []
        for i in range(0, len(texts), 32):
            batch = [t[:4000] for t in texts[i : i + 32]]
            inputs = tok(
                batch,
                truncation=True,
                max_length=bundle["max_len"],
                padding=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = mdl(**inputs).logits
            out.extend(torch.softmax(logits, dim=-1).tolist())
        return [{id2label[j]: float(p[j]) for j in id2label} for p in out]

    clf = bundle["clf"]
    probs = clf.predict_proba([t[:4000] for t in texts])
    return [dict(zip(clf.classes_, map(float, row))) for row in probs]


def review_flags(probs: dict[str, float]) -> tuple[bool, list[str]]:
    vals = sorted(probs.values(), reverse=True)
    pmax = vals[0]
    margin = vals[0] - vals[1] if len(vals) > 1 else 1.0
    reasons = []
    if pmax < NEEDS_REVIEW_MAX_PROB:
        reasons.append(f"top prob {pmax:.0%} < {NEEDS_REVIEW_MAX_PROB:.0%}")
    if margin < NEEDS_REVIEW_MIN_MARGIN:
        reasons.append(f"top-2 margin {margin:.0%} < {NEEDS_REVIEW_MIN_MARGIN:.0%}")
    return bool(reasons), reasons


def dry_run_payload(repo: str, number: int, labels: list[str]) -> dict:
    return {
        "dry_run": True,
        "writes": "disabled — DoomTriage never mutates GitHub on its own",
        "method": "POST",
        "would_call": f"POST /repos/{repo}/issues/{number}/labels",
        "url": f"{GITHUB_API}/repos/{repo}/issues/{number}/labels",
        "json": {"labels": labels},
    }


def _clean_preview(text: str) -> str:
    """Turn raw markdown body into a clean plain-text preview snippet."""
    if not text:
        return ""
    s = re.sub(r"```[\s\S]*?```", " [code] ", text)
    s = re.sub(r"<!--[\s\S]*?-->", " ", s)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"[#*_`>|]+", " ", s)
    return " ".join(s.split())


@lru_cache(maxsize=1)
def _load_raw_lookup() -> dict[tuple[str, int], dict]:
    lookup: dict[tuple[str, int], dict] = {}
    if not os.path.isdir(config.DATA_RAW):
        return lookup
    for fname in sorted(os.listdir(config.DATA_RAW)):
        if not fname.endswith(".json"):
            continue
        repo = fname[:-5].replace("__", "/")
        try:
            with open(os.path.join(config.DATA_RAW, fname), encoding="utf-8") as f:
                items = json.load(f)
            for it in items:
                num = it.get("number")
                if num is not None:
                    lookup[(repo, int(num))] = {
                        "title": (it.get("title") or "").strip(),
                        "body": _clean_preview(it.get("body") or ""),
                        "url": it.get("url") or "",
                    }
        except Exception:
            continue
    return lookup


def _format_related(rel, indices, q_vec, exclude: tuple[str, int] | None, k: int) -> list[dict]:
    issues, vec = rel["issues"], rel["vec"]
    raw_lookup = _load_raw_lookup()
    out = []
    for n in indices:
        idx_int = int(n)
        if idx_int < 0 or idx_int >= len(issues):
            continue
        it = issues[idx_int]
        if exclude and (it["repo"], it["number"]) == exclude:
            continue
        sim = float(vec[idx_int] @ q_vec)
        raw_meta = raw_lookup.get((it["repo"], int(it["number"])))
        title_line = (
            raw_meta["title"][:110]
            if raw_meta and raw_meta["title"]
            else _clean_preview(it["text"])[:110]
        )
        out.append(
            {
                "repo": it["repo"],
                "number": it["number"],
                "ref": f"{it['repo']}#{it['number']}",
                "similarity": round(sim, 4),
                "snippet": title_line,
                "label": it.get("label", ""),
            }
        )
        if len(out) >= k:
            break
    return out


def similar_for_text(rel, text: str, exclude: tuple[str, int] | None = None, k: int = 3) -> list[dict]:
    if rel is None or get_embedder() is None:
        return []
    enc = get_embedder()
    q = enc.encode([text[:512]], normalize_embeddings=True).astype("float32")
    if rel["backend"] == "faiss":
        _, idx = rel["index"].search(q, k + 4)
        indices = list(idx[0])
    else:
        sims = rel["vec"] @ q[0]
        indices = list(np.argsort(-sims)[: k + 4])
    return _format_related(rel, indices, q[0], exclude=exclude, k=k)


def similar_for_cached(rel, text: str, repo: str, number: int, k: int = 3) -> list[dict]:
    if rel is None:
        return []
    issues, vec = rel["issues"], rel["vec"]
    q = None
    for n, it in enumerate(issues):
        if it["repo"] == repo and it["number"] == number:
            q = vec[n : n + 1]
            break
    if q is None:
        return similar_for_text(rel, text, exclude=(repo, number), k=k)
    if rel["backend"] == "faiss":
        _, idx = rel["index"].search(q, k + 2)
        indices = list(idx[0])
    else:
        sims = vec @ q[0]
        indices = list(np.argsort(-sims)[: k + 2])
    return _format_related(rel, indices, q[0], exclude=(repo, number), k=k)


@_cached_loader
def get_scored_issues() -> list[dict]:
    issues_path = os.path.join(config.DATA_CLEAN, "issues.json")
    if not os.path.exists(issues_path):
        return []
    with open(issues_path, encoding="utf-8") as f:
        raw_issues = json.load(f)

    bundle = get_classifier()
    rel = get_related_index()
    raw_lookup = _load_raw_lookup()
    texts = [it.get("text", "") for it in raw_issues]
    scores = predict_many(bundle, texts) if bundle else None

    # Pre-build fast lookup for cached index rows to avoid O(N^2) scan
    cached_pos = {}
    if rel is not None:
        for idx_pos, it in enumerate(rel["issues"]):
            cached_pos[(it["repo"], it["number"])] = idx_pos

    enriched = []
    for i, it in enumerate(raw_issues):
        text = it.get("text", "")
        raw_meta = raw_lookup.get((it.get("repo", ""), int(it.get("number", 0))))
        if raw_meta and raw_meta["title"]:
            title = raw_meta["title"]
            body = raw_meta["body"]
            github_url = raw_meta["url"]
        else:
            cleaned = _clean_preview(text)
            title = cleaned[:110].rsplit(" ", 1)[0] if len(cleaned) > 110 else cleaned
            body = cleaned[len(title) :].strip()
            github_url = ""
        p_score, reasons = priority_score(it)
        p_tier = tier(p_score)

        probs = scores[i] if scores is not None else None
        if probs is not None:
            suggested = max(probs, key=probs.get)
            conf = float(probs[suggested])
            needs_rev, rev_reasons = review_flags(probs)
        else:
            suggested = None
            conf = 0.0
            needs_rev = False
            rev_reasons = []

        # Fast related lookup
        related = []
        if rel is not None:
            pos = cached_pos.get((it["repo"], it["number"]))
            if pos is not None:
                q = rel["vec"][pos : pos + 1]
                if rel["backend"] == "faiss":
                    _, idx = rel["index"].search(q, 4)
                    indices = list(idx[0])
                else:
                    sims = rel["vec"] @ q[0]
                    indices = list(np.argsort(-sims)[:4])
                related = _format_related(
                    rel, indices, q[0], exclude=(it["repo"], it["number"]), k=3
                )

        enriched.append(
            {
                "id": f"{it['repo'].replace('/', '_')}_{it['number']}",
                "repo": it.get("repo", ""),
                "number": it.get("number", 0),
                "title": title,
                "body": body,
                "url": github_url,
                "text": text,
                "raw_labels": it.get("labels", []),
                "ground_truth": it.get("label"),
                "created_at": it.get("created_at"),
                "priority": p_score,
                "tier": p_tier,
                "priority_reasons": reasons,
                "probs": probs,
                "suggested_label": suggested,
                "confidence": round(conf, 4),
                "needs_review": needs_rev,
                "review_reasons": rev_reasons,
                "related": related,
            }
        )
    return enriched


# --------------------------------------------------------------------------- #
# Decisions CSV helpers                                                       #
# --------------------------------------------------------------------------- #
def read_decisions() -> list[dict]:
    if not os.path.exists(DECISIONS_PATH):
        return []
    with _CSV_LOCK:
        try:
            df = pd.read_csv(DECISIONS_PATH, keep_default_na=False)
            return df.to_dict(orient="records")
        except Exception:
            return []


def append_decision(rec: dict) -> None:
    fieldnames = [
        "ts",
        "repo",
        "number",
        "decision",
        "suggested_label",
        "final_label",
        "priority",
    ]
    with _CSV_LOCK:
        exists = os.path.exists(DECISIONS_PATH)
        with open(DECISIONS_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerow(rec)


# --------------------------------------------------------------------------- #
# Metrics parsing helpers                                                     #
# --------------------------------------------------------------------------- #
def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def _parse_md_table(md_text: str) -> list[dict]:
    lines = [ln.strip() for ln in md_text.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return []
    headers = [h.strip() for h in lines[0].strip("|").split("|")]
    rows = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) != len(headers):
            continue
        rows.append(dict(zip(headers, cells)))
    return rows


def _parse_confusion_matrix(txt: str) -> dict:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    title = lines[0].lstrip("#").strip() if lines else ""
    table_lines = [ln for ln in lines if ln.startswith("|")]
    if len(table_lines) < 3:
        return {"title": title, "labels": [], "rows": []}
    headers = [h.strip() for h in table_lines[0].strip("|").split("|")][1:]
    matrix_rows = []
    for ln in table_lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        row_label = re.sub(r"\*+", "", cells[0]).replace("(true)", "").strip()
        vals = []
        for v in cells[1:]:
            try:
                vals.append(int(v))
            except ValueError:
                vals.append(0)
        matrix_rows.append({"true_label": row_label, "values": vals})
    return {"title": title, "labels": headers, "rows": matrix_rows}


# --------------------------------------------------------------------------- #
# FastAPI app & routes                                                        #
# --------------------------------------------------------------------------- #
app = FastAPI(title="DoomTriage API", version="2.0.0")

_cors_raw = os.environ.get(
    "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
)
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_WARMUP_STARTED = False


@app.on_event("startup")
def _start_warm_cache():
    """Warm caches without blocking uvicorn's socket bind.

    uvicorn runs startup handlers before it opens the listening port. Loading
    the transformer, FAISS index and scored issues inline here meant no port
    was ever detected and Render timed out the deploy. The loaders are also
    lazy (cached per process), so this thread only removes the cold-start cost.
    """
    global _WARMUP_STARTED
    if _WARMUP_STARTED:
        return
    _WARMUP_STARTED = True

    def _warm() -> None:
        for name, loader in (
            ("classifier", get_classifier),
            ("related index", get_related_index),
            ("embedder", get_embedder),
        ):
            try:
                loader()
            except Exception:
                logging.getLogger("doomtriage").exception(
                    "background warm-up failed for %s", name
                )

    threading.Thread(target=_warm, name="doomtriage-warmup", daemon=True).start()


def _if_cached(loader):
    """Return a cached value without triggering a slow first load."""
    value = loader.peek() if hasattr(loader, "peek") else _UNSET
    return None if value is _UNSET else value


@app.get("/")
def root():
    return {"status": "ok", "service": "DoomTriage API"}


@app.get("/api/health")
def health():
    # Keep readiness probes cheap: never force model loading on a health check.
    bundle = _if_cached(get_classifier)
    decisions = read_decisions()
    rel = _if_cached(get_related_index)
    with _CUSTOM_LOCK:
        issues = [it for scored in _CUSTOM_REPOS.values() for it in scored]
    return {
        "status": "ok",
        "model_name": bundle["name"] if bundle else None,
        "model_kind": bundle["kind"] if bundle else None,
        "related_backend": rel["backend"] if rel else None,
        "total_issues": len(issues),
        "needs_review_count": sum(1 for i in issues if i["needs_review"]),
        "high_priority_count": sum(1 for i in issues if i["tier"] == "HIGH"),
        "decisions_count": len(decisions),
    }


@app.get("/api/presets")
def get_presets():
    return {"presets": PRESETS}


def _parse_repo_slug(raw: str) -> str:
    s = raw.strip().rstrip("/")
    if s.endswith(".git"):
        s = s[:-4]
    s = re.sub(r"^https?://(?:www\.)?github\.com/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^github\.com/", "", s, flags=re.IGNORECASE)
    parts = [p for p in s.split("/") if p]
    if len(parts) < 2:
        raise HTTPException(
            status_code=400,
            detail="Enter a valid GitHub URL or owner/repo (e.g. tiangolo/fastapi).",
        )
    slug = f"{parts[0]}/{parts[1]}"
    if not _REPO_SLUG_RE.match(slug):
        raise HTTPException(
            status_code=400,
            detail="Invalid repository slug format.",
        )
    return slug


def _score_live_repo(repo_slug: str, raw_issues: list[dict]) -> list[dict]:
    bundle = get_classifier()
    if bundle is None:
        raise HTTPException(status_code=503, detail="No trained model loaded.")

    prepared = []
    for it in raw_issues:
        if "pull_request" in it:
            continue
        title = (it.get("title") or "").strip()
        raw_body = (it.get("body") or "")[:6000]
        cleaned = clean_text(title, raw_body)
        if len(cleaned) < 10:
            cleaned = (title + " " + raw_body).strip()[:4000]
        if not cleaned:
            continue
        prepared.append(
            {
                "repo": repo_slug,
                "number": int(it.get("number", 0)),
                "title": title,
                "body": _clean_preview(raw_body),
                "url": it.get("html_url") or "",
                "text": cleaned,
                "labels": [l.get("name", "") for l in (it.get("labels") or [])],
                "created_at": it.get("created_at"),
                "comments": int(it.get("comments") or 0),
                "reactions": int((it.get("reactions") or {}).get("total_count") or 0),
            }
        )

    if not prepared:
        return []

    texts = [p["text"] for p in prepared]
    scores = predict_many(bundle, texts)

    # Embed repo issues once so related-issue similarity works within the repo
    enc = get_embedder()
    vecs = None
    if enc is not None and len(prepared) > 1:
        try:
            vecs = np.asarray(
                enc.encode(
                    [t[:512] for t in texts],
                    batch_size=32,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                ),
                dtype="float32",
            )
        except Exception:
            vecs = None

    enriched = []
    for i, p in enumerate(prepared):
        probs = scores[i]
        suggested = max(probs, key=probs.get)
        conf = float(probs[suggested])
        needs_rev, rev_reasons = review_flags(probs)
        p_score, p_reasons = priority_score(p)
        p_tier = tier(p_score)

        related = []
        if vecs is not None and len(prepared) > 1:
            sims = vecs @ vecs[i]
            order = np.argsort(-sims)
            for j in order:
                j_int = int(j)
                if j_int == i:
                    continue
                other = prepared[j_int]
                related.append(
                    {
                        "repo": other["repo"],
                        "number": other["number"],
                        "ref": f"{other['repo']}#{other['number']}",
                        "similarity": round(float(sims[j_int]), 4),
                        "snippet": other["title"][:110],
                        "label": "",
                    }
                )
                if len(related) >= 3:
                    break

        enriched.append(
            {
                "id": f"{repo_slug.replace('/', '_')}_{p['number']}",
                "repo": repo_slug,
                "number": p["number"],
                "title": p["title"],
                "body": p["body"],
                "url": p["url"],
                "text": p["text"],
                "raw_labels": p["labels"],
                "ground_truth": None,
                "created_at": p["created_at"],
                "priority": p_score,
                "tier": p_tier,
                "priority_reasons": p_reasons,
                "probs": probs,
                "suggested_label": suggested,
                "confidence": round(conf, 4),
                "needs_review": needs_rev,
                "review_reasons": rev_reasons,
                "related": related,
            }
        )
    return enriched


class LoadRepoRequest(BaseModel):
    repo: str
    state: Literal["open", "all"] = "all"
    limit: int = Field(default=50, ge=5, le=100)


@app.get("/api/repos")
def list_repos():
    # Live only: repositories are whatever has been fetched from GitHub.
    with _CUSTOM_LOCK:
        custom = [
            {"repo": k, "count": len(v)} for k, v in _CUSTOM_REPOS.items()
        ]
    return {"repos": custom}


@app.post("/api/repos/load")
def load_custom_repo(req: LoadRepoRequest):
    slug = _parse_repo_slug(req.repo)
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "doomtriage/1.0",
    }
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        r = requests.get(
            f"{GITHUB_API}/repos/{slug}/issues",
            headers=headers,
            params={
                "state": req.state,
                "per_page": 100,
                "sort": "created",
                "direction": "desc",
            },
            timeout=20,
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502, detail=f"GitHub request failed: {exc}"
        ) from exc

    if r.status_code == 404:
        raise HTTPException(
            status_code=404,
            detail=f"Repository '{slug}' not found or private.",
        )
    if r.status_code in (403, 429):
        remaining = r.headers.get("X-RateLimit-Remaining")
        retry_after = r.headers.get("Retry-After")
        reset = r.headers.get("X-RateLimit-Reset")
        limited = (
            r.status_code == 429
            or remaining == "0"
            or retry_after is not None
            or "rate limit" in r.text.lower()
        )
        if limited:
            when = ""
            if reset and reset.isdigit():
                reset_dt = datetime.fromtimestamp(int(reset), tz=timezone.utc)
                mins = max(
                    0,
                    int(
                        (reset_dt - datetime.now(timezone.utc)).total_seconds() // 60
                    ),
                )
                when = f" Resets at {reset_dt.strftime('%H:%M UTC')} (~{mins} min)."
            elif retry_after and retry_after.isdigit():
                when = f" Retry in ~{retry_after}s."
            raise HTTPException(
                status_code=429,
                detail=(
                    f"GitHub API rate limit reached.{when} Add a GITHUB_TOKEN "
                    "environment variable on the server for 5000 requests/hr."
                ),
            )
        raise HTTPException(
            status_code=403,
            detail=f"GitHub denied access to '{slug}' (private or forbidden).",
        )
    if r.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub API returned HTTP {r.status_code}.",
        )

    raw_batch = [it for it in r.json() if "pull_request" not in it][: req.limit]
    if not raw_batch:
        raise HTTPException(
            status_code=404,
            detail=f"No matching issues found in '{slug}'.",
        )

    scored = _score_live_repo(slug, raw_batch)
    with _CUSTOM_LOCK:
        _CUSTOM_REPOS[slug] = scored

    return {
        "repo": slug,
        "count": len(scored),
        "needs_review_count": sum(1 for x in scored if x["needs_review"]),
        "high_priority_count": sum(1 for x in scored if x["tier"] == "HIGH"),
    }


@app.delete("/api/repos")
def clear_custom_repos():
    with _CUSTOM_LOCK:
        _CUSTOM_REPOS.clear()
    return {"status": "cleared"}


@app.get("/api/issues")
def list_issues(
    repo: str = "all",
    tiers: str = "HIGH,MEDIUM,LOW",
    needs_review_only: bool = False,
    sort: Literal["needs_review", "priority", "confidence"] = "needs_review",
    search: str = "",
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=50),
):
    with _CUSTOM_LOCK:
        custom_repos = list(_CUSTOM_REPOS.keys())
        if repo == "all":
            repo_scoped = [
                it for scored in _CUSTOM_REPOS.values() for it in scored
            ]
        else:
            repo_scoped = list(_CUSTOM_REPOS.get(repo, []))

    tier_set = {t.strip().upper() for t in tiers.split(",") if t.strip()}

    filtered = []
    q = search.strip().lower()
    for it in repo_scoped:
        if tier_set and it["tier"] not in tier_set:
            continue
        if needs_review_only and not it["needs_review"]:
            continue
        if q:
            hay = f"{it['repo']}#{it['number']} {it['text']}".lower()
            if q not in hay:
                continue
        filtered.append(it)

    if sort == "needs_review":
        filtered.sort(key=lambda x: (x["needs_review"], x["priority"]), reverse=True)
    elif sort == "confidence":
        filtered.sort(key=lambda x: x["confidence"])
    else:
        filtered.sort(key=lambda x: x["priority"], reverse=True)

    total = len(filtered)
    total_pages = max(1, (total + page_size - 1) // page_size)
    safe_page = min(page, total_pages)
    start = (safe_page - 1) * page_size
    items = filtered[start : start + page_size]

    return {
        "items": items,
        "total": total,
        "page": safe_page,
        "page_size": page_size,
        "total_pages": total_pages,
        "needs_review_total": sum(1 for x in filtered if x["needs_review"]),
        "repos": custom_repos,
        "custom_repos": custom_repos,
        "repo_stats": {
            "total": len(repo_scoped),
            "needs_review": sum(1 for x in repo_scoped if x["needs_review"]),
            "high_priority": sum(1 for x in repo_scoped if x["tier"] == "HIGH"),
        },
    }


class PredictRequest(BaseModel):
    title: str = ""
    body: str = ""
    repo: str = "owner/repo"
    number: int = Field(default=1234, ge=1)


@app.post("/api/predict")
def predict_issue(req: PredictRequest):
    text = (req.title + "\n" + req.body).strip()
    if len(text) < 10:
        raise HTTPException(
            status_code=400, detail="Provide at least 10 characters across title and body."
        )
    bundle = get_classifier()
    if bundle is None:
        raise HTTPException(status_code=503, detail="No trained model found.")

    probs = predict_many(bundle, [text])[0]
    ordered = sorted(probs.items(), key=lambda kv: -kv[1])
    suggested, conf = ordered[0]
    needs_rev, rev_reasons = review_flags(probs)

    p_score, p_reasons = priority_score({"text": text})
    p_tier = tier(p_score)

    rel = get_related_index()
    similar = similar_for_text(rel, text, k=3)
    payload = dry_run_payload(
        req.repo.strip() or "owner/repo",
        req.number,
        [suggested, f"priority: {p_tier.lower()}"],
    )

    return {
        "model_name": bundle["name"],
        "suggested_label": suggested,
        "confidence": round(float(conf), 4),
        "probs": [{"label": k, "probability": round(float(v), 4)} for k, v in ordered],
        "needs_review": needs_rev,
        "review_reasons": rev_reasons,
        "priority": p_score,
        "tier": p_tier,
        "priority_reasons": p_reasons,
        "similar": similar,
        "dry_run_payload": payload,
    }


class DecisionRequest(BaseModel):
    repo: str
    number: int
    decision: Literal["approved", "edited", "rejected"]
    suggested_label: str = ""
    final_label: str = ""
    priority: int = 0


@app.get("/api/decisions")
def get_decisions():
    rows = read_decisions()
    return {"items": list(reversed(rows)), "total": len(rows)}


@app.post("/api/decisions")
def create_decision(req: DecisionRequest):
    if req.decision in ("approved", "edited") and req.final_label not in LABELS:
        raise HTTPException(status_code=400, detail=f"final_label must be one of {LABELS}")

    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": req.repo,
        "number": req.number,
        "decision": req.decision,
        "suggested_label": req.suggested_label,
        "final_label": req.final_label,
        "priority": req.priority,
    }
    append_decision(rec)

    payload = None
    if req.decision in ("approved", "edited"):
        payload = dry_run_payload(req.repo, req.number, [req.final_label])

    return {"record": rec, "dry_run_payload": payload}


@app.delete("/api/decisions")
def reset_decisions():
    with _CSV_LOCK:
        if os.path.exists(DECISIONS_PATH):
            os.remove(DECISIONS_PATH)
    return {"status": "cleared"}


@app.get("/api/decisions/csv")
def download_decisions_csv():
    if not os.path.exists(DECISIONS_PATH):
        raise HTTPException(status_code=404, detail="No decisions recorded yet.")
    return FileResponse(
        DECISIONS_PATH,
        media_type="text/csv",
        filename="triage_decisions.csv",
    )


@app.get("/api/metrics")
def get_metrics():
    results_md = _read_text(os.path.join(config.RESULTS, "results_table.md"))
    latency_md = _read_text(os.path.join(config.RESULTS, "latency.md"))

    raw_results = _parse_md_table(results_md)
    results_rows = []
    for r in raw_results:
        results_rows.append(
            {
                "model": r.get("Model", ""),
                "test_set": r.get("Test set", ""),
                "macro_f1": float(r.get("macro-F1", 0)),
                "accuracy": float(r.get("accuracy", 0)),
                "n": int(r.get("n", 0)),
                "p95_ms": float(r.get("p95 ms/issue", 0)),
            }
        )

    raw_latency = _parse_md_table(latency_md)
    latency_rows = []
    for r in raw_latency:
        latency_rows.append(
            {
                "model": r.get("Model", ""),
                "test_set": r.get("Test set", ""),
                "p50_ms": float(r.get("p50 ms", 0)),
                "p95_ms": float(r.get("p95 ms", 0)),
                "mean_ms": float(r.get("mean ms", 0)),
                "n": int(r.get("n", 0)),
            }
        )

    dup_recall = None
    dup_path = os.path.join(config.METRICS, "dup_recall.json")
    if os.path.exists(dup_path):
        try:
            with open(dup_path, encoding="utf-8") as f:
                dup_recall = json.load(f)
        except Exception:
            dup_recall = None

    reports = {}
    cms = {}
    if os.path.isdir(config.RESULTS):
        for fname in sorted(os.listdir(config.RESULTS)):
            fpath = os.path.join(config.RESULTS, fname)
            if fname.startswith("classification_report") and fname.endswith(".txt"):
                reports[fname] = _read_text(fpath)
            elif fname.startswith("confusion_matrix") and fname.endswith(".txt"):
                cms[fname] = _parse_confusion_matrix(_read_text(fpath))

    limitations = [
        {
            "title": "Pilot cache scale",
            "detail": "~1,001 mapped issues across 4 open-source repos pulled via unauthenticated GitHub REST API (60 req/h). Scales directly with GITHUB_TOKEN.",
        },
        {
            "title": "Explicit label mapping",
            "detail": "Usage (pandas) and kind/support (kubernetes) map to question. Ambiguous multi-class issues are dropped, not guessed; raw labels are preserved.",
        },
        {
            "title": "Duplicate recall provenance",
            "detail": "Zero maintainer 'duplicate' labels existed in the pulled pages; recall@5 (0.844 on 32 issues) relies on the author-controllable text heuristic smoke test.",
        },
        {
            "title": "Priority is a transparent heuristic",
            "detail": "No ground-truth priority labels exist in public GitHub issues. Priority (0–100) surfaces explicit signals as a suggestion, never a claimed ML metric.",
        },
        {
            "title": "Honest cross-repo holdout",
            "detail": "kubernetes/kubernetes is excluded from training entirely. Cross-repo macro-F1 drops as expected on unseen domain vocabulary.",
        },
        {
            "title": "Dry-run safety by design",
            "detail": "DoomTriage never mutates GitHub. Every Approve/Edit only emits a dry-run REST payload preview and records the decision locally.",
        },
    ]

    return {
        "results": results_rows,
        "latency": latency_rows,
        "dup_recall": dup_recall,
        "reports": reports,
        "confusion_matrices": cms,
        "limitations": limitations,
    }
