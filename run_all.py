"""DoomTriage end-to-end runner — ONE command runs the whole pipeline.

    python run_all.py                 # full pipeline; skips stages whose artifacts exist
    python run_all.py --force         # re-run every stage from scratch
    python run_all.py --no-finetune   # skip the fine-tune (slow on CPU-only laptops)
    python run_all.py --tests         # also run the offline pytest suite at the end

Stage order (each stage is a checkpoint — commit after every green stage):
    prepare_data.py        -> data/clean/{train,test_inrepo,test_crossrepo,issues}.json
    baseline.py            -> models/baseline.joblib + metrics/baseline_*.json
    embed_lr.py            -> models/embed_lr.joblib + metrics/embedlr_*.json
    train_finetune.py      -> models/finetune/ + metrics/finetune_*.json
    zero_shot_baseline.py  -> metrics/zeroshot_*.json
    dup_detection.py       -> models/issue_embeddings.npy + metrics/dup_recall.json
    make_results.py        -> results/results_table.md (+ latency.md,
                              confusion_matrices.md)

Hardware adaptive: fine-tune uses CUDA automatically if present, otherwise CPU
(fp32, small default: 3 epochs x 216 issues ~ a few minutes). Env knobs:
    DT_MODEL   (default distilbert-base-uncased)
    DT_EPOCHS  (default 3)      DT_BATCH (default 16)
    DT_ZS_MODEL (default facebook/bart-large-mnli; override with
                 typeform/distilbert-base-uncased-mnli for slow CPUs)
    DT_ZS_N    (default 200)
"""
import argparse
import json
import os
import subprocess
import sys
import time

import config

PY = sys.executable


def artifact_exists(path: str) -> bool:
    return os.path.exists(path)


def stage(name: str, script: str, done_marker: str, extra_args=None):
    """Return (name, cmd, done_marker). done_marker="" -> always run."""
    return {"name": name, "cmd": [PY, script] + (extra_args or []),
            "marker": os.path.join(config.ROOT, done_marker) if done_marker else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-run stages even if artifacts exist")
    ap.add_argument("--no-finetune", action="store_true", help="skip the fine-tune stage")
    ap.add_argument("--tests", action="store_true", help="run the offline pytest suite at the end")
    args = ap.parse_args()

    # ---- hardware-adaptive defaults -----------------------------------------
    # DistilBERT training wants ~4-6 GB RAM; a CPU-only box (or a 4 GB VM)
    # would get OOM-killed. So the SAME one command works everywhere:
    # GPU        -> distilbert-base-uncased, 3 epochs, batch 16 (as before)
    # CPU only   -> all-MiniLM-L6-v2 (22M params, ~90 MB), batch 8
    # Override anytime: DT_MODEL / DT_EPOCHS / DT_BATCH win over the defaults.
    gpu = False
    try:
        import torch
        gpu = torch.cuda.is_available()
    except ImportError:
        pass
    adaptive_note = ""
    if not gpu and "DT_MODEL" not in os.environ:
        os.environ["DT_MODEL"] = "sentence-transformers/all-MiniLM-L6-v2"
        os.environ.setdefault("DT_BATCH", "8")   # epochs/lr adapt inside train_finetune.py
        os.environ.setdefault("DT_SEEDS", "42,7,123")  # tiny model: 3 seeds are cheap
        adaptive_note = ("CPU only -> auto-switched to all-MiniLM-L6-v2 "
                         "(export DT_MODEL=distilbert-base-uncased on a GPU box)")

    stages = [
        stage("prepare  (clean + label-map + splits)", "prepare_data.py",
              "data/clean/train.json"),
        stage("baseline (TF-IDF + LogReg)", "baseline.py",
              "metrics/baseline_test_crossrepo.json"),
        stage("embed_lr (frozen MiniLM + LogReg)", "embed_lr.py",
              "metrics/embedlr_test_crossrepo.json"),
    ]
    if not args.no_finetune:
        stages.append(stage("fine-tune (transformer)", "train_finetune.py",
                            "metrics/finetune_test_crossrepo.json"))
    stages += [
        stage("zero-shot (NLI comparison)", "zero_shot_baseline.py",
              "metrics/zeroshot_test_crossrepo.json",
              ["--n", os.environ.get("DT_ZS_N", "200")]),
        stage("duplicates (MiniLM + FAISS)", "dup_detection.py",
              "metrics/dup_recall.json"),
        stage("results  (merge -> table)", "make_results.py", ""),
    ]

    # ---- environment report -------------------------------------------------
    gpu = "unknown"
    try:
        import torch
        gpu = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        gpu = "cpu (torch not installed — fine-tune will fail)"
    print("=" * 72)
    print("DoomTriage END-TO-END RUN")
    print(f"python : {PY}\ndevice : {gpu}")
    print(f"model  : {os.environ.get('DT_MODEL', 'distilbert-base-uncased')}  "
          f"epochs: {os.environ.get('DT_EPOCHS', '3')}  batch: {os.environ.get('DT_BATCH', '16')}")
    if adaptive_note:
        print(f"note   : {adaptive_note}")
    print("=" * 72)

    status, timings = [], []
    for st in stages:
        skip = st["marker"] is not None and artifact_exists(st["marker"]) and not args.force
        print(f"\n--- [{st['name']}] {'SKIP (artifact exists)' if skip else 'RUN'} ---")
        if skip:
            status.append((st["name"], "skipped"))
            continue
        t0 = time.time()
        r = subprocess.run(st["cmd"], cwd=config.ROOT)
        dt = time.time() - t0
        if r.returncode != 0:
            print(f"\n!!! stage FAILED: {st['name']} (exit {r.returncode})")
            status.append((st["name"], f"FAILED after {dt:.0f}s"))
            timings.append((st["name"], dt))
            break
        status.append((st["name"], f"ok ({dt:.0f}s)"))
        timings.append((st["name"], dt))
        print(f">>> checkpoint: git add -A && git commit -m 'doomtriage: {st['name'].split()[0]} stage'")

    # ---- summary ------------------------------------------------------------
    print("\n" + "=" * 72)
    print("STAGE SUMMARY")
    for name, s in status:
        print(f"  {name:45s} {s}")
    table_path = os.path.join(config.RESULTS, "results_table.md")
    if os.path.exists(table_path):
        with open(table_path, encoding="utf-8") as f:
            print("\nRESULTS TABLE\n" + f.read())

    # persistent evidence for judges / teammates
    with open(os.path.join(config.RESULTS, "run_all_summary.txt"), "w") as f:
        f.write(f"DoomTriage end-to-end run — device: {gpu}\n")
        for name, s in status:
            f.write(f"  {name:45s} {s}\n")
        if os.path.exists(table_path):
            f.write("\n" + open(table_path, encoding="utf-8").read())

    failed = any("FAILED" in s for _, s in status)
    print("\nnext: " + ("fix the failed stage above, then re-run `python run_all.py` "
          "(it resumes after the last green stage)." if failed else
          "start `python -m uvicorn api:app --host 127.0.0.1 --port 8000` and `cd frontend && npm run dev`."))
    print("git : cd", config.ROOT, "&& git add -A && git commit -m 'doomtriage: e2e run'")

    if args.tests and not failed:
        print("\n--- [pytest suite] RUN ---")
        r = subprocess.run([PY, "-m", "pytest", "tests/", "-q"], cwd=config.ROOT)
        if r.returncode != 0:
            print("!!! tests FAILED — fix before pushing")
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
