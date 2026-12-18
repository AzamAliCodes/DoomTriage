# DoomTriage — Open-Source GitHub Issue Auto-Triage

**Doomsnight 2026 · Tier 3 (Doom's Protocol) · Problem Statement 03**

DoomTriage is an automated GitHub issue triage and duplicate-detection system built for open-source maintainers. For any incoming issue, it predicts a **category** (`bug`, `feature`, `documentation`, `question`), assigns an explainable **priority score (`P0–P3`)**, retrieves **related/duplicate prior issues** using dense embeddings + FAISS, and surfaces low-confidence predictions for human-in-the-loop review before any label changes are applied.

---

## Key Capabilities

- **4-Model Classification Benchmark:** Compares Zero-Shot NLI (`distilbert-base-uncased-mnli`), TF-IDF + Logistic Regression, Frozen Embedding + Logistic Regression, and Fine-Tuned transformer classification under identical temporal and cross-repo evaluation splits.
- **Leak-Free Evaluation:** Uses strict per-repository temporal train/test splits alongside a full-repository holdout (`kubernetes/kubernetes`) never seen during training.
- **Confidence Gating:** Flags uncertain predictions (`top prob < 0.60` or `top-2 margin < 0.15`) as **Needs Review** so maintainers only inspect edge cases.
- **Explainable Priority Scoring (`0–100` / `P0–P3`):** Computes urgency from transparent keyword, severity, and context signals.
- **Semantic Duplicate Search:** Embeds issue titles and bodies with `all-MiniLM-L6-v2` and retrieves top-$k$ candidate prior issues via FAISS (`IndexFlatIP`).
- **Live Public GitHub Repo Analysis:** Paste any public `github.com/owner/repo` URL in the web workbench to pull open issues on demand, classify them, score priority, and find similar issues.
- **Human-in-the-Loop Audit Log:** Maintainer approvals, label overrides, and dry-run GitHub API payloads are logged with one-click CSV export (`triage_decisions.csv`).

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 2. Run the Web Application (FastAPI + Next.js)

Start the API backend on `http://127.0.0.1:8000`:

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Start the Next.js frontend on `http://127.0.0.1:3000`:

```bash
cd frontend
npm run dev
```

Open **http://localhost:3000** in your browser. The workbench includes:
- **Issues:** Filterable triage queue with confidence badges, priority explanations, duplicate candidates, approve/edit/reject actions, and a live **GitHub Repo URL** loader in the header.
- **Decisions:** Full maintainer audit trail with dry-run payload inspection and CSV export.
- **Playground:** Test custom issue text or curated presets with live per-class probability breakdowns.
- **Models & Metrics:** Live benchmark comparison tables, per-class classification reports, confusion matrices, and CPU latency stats.
- **Light / Dark Theme:** Switch between GitHub-inspired Light and Dark themes from the header toggle.

### 3. Deploy Split (Vercel Frontend + Python Backend)

Because the PyTorch + Transformers + FAISS backend exceeds Vercel's 250 MB serverless bundle limit, deploy the two tiers separately:

- **Backend (`Dockerfile` / Python Web Service — Hugging Face Spaces Docker, Railway, or Render):**
  - Build from the repository root (`Dockerfile` exposes port `7860`, or run `uvicorn api:app --host 0.0.0.0 --port $PORT`).
  - Optional env vars: `CORS_ORIGINS`, `DECISIONS_PATH`, `GITHUB_TOKEN`, `DOOMTRIAGE_ALLOW_MODEL_DOWNLOAD=1` (only if you intentionally want a HuggingFace download at runtime; default is offline-only).
  - `DOOMTRIAGE_CLASSIFIER=finetune|baseline` — on hosts with under ~1.5 GB RAM the API automatically serves the lightweight TF-IDF baseline (Render's free 512 MB tier cannot hold torch + the MiniLM transformer). Set `finetune` to force the transformer (needs a paid instance, >= 2 GB).
  - `DOOMTRIAGE_EMBEDDER=0|1` — live-text related-issue embeddings; automatically disabled on low-memory hosts. Cached related issues still work via the shipped FAISS index.
  - Startup binds the port immediately; ML caches warm in a background thread, so a deploy is never held up by model loading.
- **Frontend (`frontend/` on Vercel):**
  - Set Vercel **Root Directory** to `frontend`.
  - Add Environment Variable `BACKEND_URL=https://<your-backend-domain>` (rewritten server-side via `frontend/next.config.ts`). In production the config falls back to `https://doomtriage.onrender.com` if unset.

### 4. Run the End-to-End ML Pipeline & Tests

```bash
python run_all.py                # data -> splits -> baseline -> embed_lr -> fine-tune -> zero-shot -> duplicates -> results
python run_all.py --force        # ignore cached checkpoints and rebuild all stages
python run_all.py --no-finetune  # fast pass without transformer fine-tuning
python run_all.py --tests        # run pipeline + offline pytest suite (44 tests)
```

---

## Dataset & Split Design

The local benchmark corpus comprises **1,001 mapped closed issues** (`437 bug`, `222 feature`, `73 documentation`, `269 question`) collected across four open-source repositories:

| Repository | Evaluation Role | Train (80%) | Test (20%) |
| :--- | :--- | :---: | :---: |
| `nodejs/node` | In-repo temporal split | 231 | 58 |
| `pandas-dev/pandas` | In-repo temporal split | 140 | 35 |
| `scikit-learn/scikit-learn` | In-repo temporal split | 244 | 61 |
| `kubernetes/kubernetes` | Cross-repo holdout (unseen in train) | 0 | 232 |

- Raw GitHub labels are stripped from model inputs (`title + body` only) to prevent label leakage.
- Ambiguous multi-class issues are excluded; temporal ordering between train and test splits is verified in `tests/test_splits.py`.

---

## Benchmark Results

Generated reproducibly by `run_all.py` (see [results/results_table.md](results/results_table.md) and [results/latency.md](results/latency.md)):

| Model | In-Repo Temporal (`n=154`) Macro-F1 / Acc | Cross-Repo Holdout (`n=232`) Macro-F1 / Acc | CPU p95 Latency (`batch=1`) |
| :--- | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | `0.691` / `79.2%` | `0.508` / `53.9%` | `1.2 ms` |
| Frozen Transformer Embeddings + LogReg | `0.540` / `62.3%` | `0.364` / `49.1%` | `59.7 ms` |
| **Fine-Tuned Transformer (`all-MiniLM-L6-v2`)** | **`0.726`** / **`77.9%`** | **`0.503`** / **`62.1%`** | `60.2 ms` |
| Zero-Shot NLI (`distilbert-base-uncased-mnli`) | `0.279` / `31.8%` | `0.198` / `24.5%` (`n=200`) | `518.1 ms` |

- **Duplicate Retrieval (FAISS `IndexFlatIP`):** `0.844` Recall@5 across `1,001` indexed issues on `32` duplicate-marked test issues (heuristic marker evaluation).

---

## Architecture & Repository Layout

```text
api.py                  FastAPI backend (/api/issues, /api/predict, /api/decisions, /api/metrics, /api/repos/load)
frontend/               Next.js 16 + TypeScript + Tailwind v4 workbench UI
run_all.py              End-to-end training, evaluation, and reporting orchestrator
config.py               Repositories, label mappings, split ratios, and artifact paths
data_pull.py            GitHub REST API ingestion (--closed-pages, --by-label, rate-limit safe)
prepare_data.py         Text cleaning, label mapping, temporal & holdout splits
baseline.py             TF-IDF + Logistic Regression baseline
embed_lr.py             Frozen sentence embeddings + Logistic Regression probe
train_finetune.py       Class-weighted multi-seed fine-tuning with validation epoch selection
zero_shot_baseline.py   Zero-shot NLI comparison baseline
dup_detection.py        Normalized sentence embeddings + FAISS index & Recall@k check
diagnostics.py          Shared confusion matrices, reports, and CPU latency benchmarking
priority.py             Explainable 0-100 urgency & P0-P3 priority scoring
make_results.py         Aggregates metrics/*.json into Markdown result tables
tests/                  44 offline pytest cases (splits, data prep, contracts, priority, diagnostics)
```

---

## Testing

```bash
python -m pytest tests/ -q
```

All **44 offline unit & contract tests** verify label mapping, text sanitization, train/test split disjointness and temporal monotonicity, cross-repo holdout isolation, priority boundaries, and model prediction invariants.

---

## Scope & Limitations

- **Priority Ground Truth:** Priority scoring uses transparent, inspectable urgency heuristics because GitHub repositories lack standardized ground-truth priority labels.
- **Duplicate Evaluation:** Pulled snapshots contain zero explicit maintainer `duplicate` labels, so Recall@5 (`0.844`) is evaluated against a heuristic duplicate-text subset (`n=32`).
- **Write Safety:** Live GitHub mutations are intentionally disabled by default; every triage approval generates a dry-run REST API payload preview for maintainer review.
