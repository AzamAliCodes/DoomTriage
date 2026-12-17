"""Fine-tune a small encoder as the main classifier — the methodological core.

Default model: distilbert-base-uncased (GPU, ~20-40 min on a Colab T4).
CPU fallback (auto-selected by run_all.py): google/bert_uncased_L-2_H-128_A-2
(BERT-tiny; 17 MB, minutes on any laptop).

Methodology (what judges will ask about):
  1. train/val split  — the val set is the temporal tail of the TRAIN set only;
     both test sets are never touched during training or tuning.
  2. class-weighted loss — the pilot cache is skewed (233 bug / 49 feature /
     32 documentation / 1 question); sqrt-inverse-frequency weights keep
     minority classes learnable without letting the 1-example class dominate.
  3. multi-seed training with best-epoch selection on val macro-F1
     (load_best_model_at_end); the seed whose model scores best on VAL wins —
     small-data fine-tunes are high-variance, and selecting on val (never
     test) is the honest way to report a stable number.
  4. the test sets are then evaluated exactly once with the selected model,
     with full_determinism so every re-run reproduces the same table.

Env knobs (all optional):
    DT_MODEL         model id           (default distilbert-base-uncased)
    DT_EPOCHS        training epochs    (default: 3 big models, 15 tiny)
    DT_LR            learning rate      (default: 2e-5 big, 3e-4 tiny)
    DT_BATCH         per-device batch   (default 16; run_all.py uses 8 on CPU)
    DT_ACCUM         grad accumulation  (default 1)
    DT_VAL_FRACTION  temporal val fraction (default 0.15)
    DT_SEEDS         comma-separated seeds (default "42"; use "42,7,123")

    python train_finetune.py --eval-only
        no training: reload the saved models/finetune checkpoint and re-run
        test evaluation only (adds/refreshes the confusion matrix + p95
        latency diagnostics without touching the weights or metrics'
        training metadata). Useful after a data refresh.

Writes models/finetune/ and metrics/finetune_{test_inrepo,test_crossrepo}.json
plus results/confusion_matrix_finetune_{split}.txt (see diagnostics.py).
"""
import argparse
import collections
import json
import os
import shutil

import numpy as np

import config
from diagnostics import add_diagnostics, latency_ms

MODEL_NAME = os.environ.get("DT_MODEL", "distilbert-base-uncased")
IS_TINY = "L-2_H-128" in MODEL_NAME or "tiny" in MODEL_NAME
IS_MINILM = "MiniLM" in MODEL_NAME
MAX_LEN = 256
# epoch defaults sized to the model: tiny needs more passes, MiniLM 10 at
# 2e-5, full-size encoders 3 (GPU path)
EPOCHS = int(os.environ.get("DT_EPOCHS", "15" if IS_TINY else "10" if IS_MINILM else "3"))
LR = float(os.environ.get("DT_LR", "3e-4" if IS_TINY else "2e-5"))
BATCH = int(os.environ.get("DT_BATCH", "16"))
GRAD_ACCUM = int(os.environ.get("DT_ACCUM", "1"))
VAL_FRACTION = float(os.environ.get("DT_VAL_FRACTION", "0.15"))
SEEDS = [int(s) for s in os.environ.get("DT_SEEDS", "42").split(",")]


def load(part):
    with open(os.path.join(config.DATA_CLEAN, f"{part}.json"), encoding="utf-8") as f:
        return json.load(f)


def texts_labels(data):
    return [d["text"] for d in data], [d["label"] for d in data]


def evaluate_split(eval_trainer, tok, model, split: str, data: list,
                   id2label: dict, model_name: str, extra_meta: dict) -> None:
    """One-shot test evaluation + confusion matrix + batch-1 CPU latency."""
    if not data:
        return
    import torch
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from transformers import Trainer, TrainingArguments, DataCollatorWithPadding

    texts, labels = texts_labels(data)
    preds = eval_trainer.predict(to_hf_local(tok, texts, labels))
    pred_labels = [id2label[i] for i in np.argmax(preds.predictions, axis=1)]
    macro = f1_score(labels, pred_labels, average="macro", labels=config.CLASSES)
    acc = accuracy_score(labels, pred_labels)
    report = classification_report(labels, pred_labels, labels=config.CLASSES, zero_division=0)

    def issue_latency(text: str) -> None:
        """One issue end-to-end: tokenize + single forward pass, batch=1."""
        inputs = tok(text[:4000], truncation=True, max_length=MAX_LEN, return_tensors="pt")
        with torch.no_grad():
            model(**inputs)

    lat = latency_ms(issue_latency, list(texts))
    print(f"\n=== {split} ===\nmacro-F1: {macro:.3f}  accuracy: {acc:.3f}")
    print(report)
    print(f"per-issue latency: p50 {lat['p50']} ms  p95 {lat['p95']} ms")
    with open(os.path.join(config.RESULTS,
                           f"classification_report_{split}_finetune.txt"), "w") as f:
        f.write(f"model: {model_name}\n"
                f"macro-F1: {macro:.3f}  accuracy: {acc:.3f}\n\n" + report)
    metrics = {"model": model_name, "split": split, "macro_f1": round(macro, 4),
               "accuracy": round(acc, 4), "n_test": len(labels)}
    metrics.update(extra_meta)          # training metadata (seed / epochs / refit)
    metrics = add_diagnostics(metrics, labels, pred_labels, config.CLASSES,
                              "finetune", split, lat)
    with open(os.path.join(config.METRICS, f"finetune_{split}.json"), "w") as f:
        json.dump(metrics, f, indent=2)


def to_hf_local(tok, texts, labels=None):
    """Build an HF Dataset for predict(); labels optional (dummy id if absent)."""
    from datasets import Dataset
    d = {"text": texts}
    if labels is not None:
        d["label"] = [0] * len(texts)   # predict() only needs the column to exist
    ds = Dataset.from_dict(d)
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN),
                  batched=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training; re-evaluate the saved models/finetune "
                         "checkpoint (adds confusion matrix + latency diagnostics)")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, EarlyStoppingCallback,
                              Trainer, TrainingArguments)

    label2id = {c: i for i, c in enumerate(config.CLASSES)}
    id2label = {i: c for c, i in label2id.items()}

    if args.eval_only:
        out_dir = os.path.join(config.MODELS, "finetune")
        if not os.path.isdir(out_dir):
            raise SystemExit("--eval-only needs models/finetune/ — run training first")
        print(f"eval-only: loading saved checkpoint {out_dir}")
        tok = AutoTokenizer.from_pretrained(out_dir)
        model = AutoModelForSequenceClassification.from_pretrained(out_dir)
        model.eval()
        eval_trainer = Trainer(model=model,
                               args=TrainingArguments(output_dir=config.MODELS + "/finetune_ckpts",
                                                      per_device_eval_batch_size=BATCH,
                                                      report_to=[]),
                               data_collator=DataCollatorWithPadding(tok))
        # keep the training metadata from the previous full run
        meta = {}
        old = os.path.join(config.METRICS, "finetune_test_inrepo.json")
        if os.path.exists(old):
            with open(old, encoding="utf-8") as f:
                prev = json.load(f)
            for k in ("val_macro_f1", "selected_seed", "selected_epoch",
                      "seed_val_scores", "epochs", "lr", "batch", "refit", "loss"):
                if k in prev:
                    meta[k] = prev[k]
        meta["eval_mode"] = "eval-only re-run (no retraining)"
        for split in ("test_inrepo", "test_crossrepo"):
            evaluate_split(eval_trainer, tok, model, split, load(split),
                           id2label, MODEL_NAME, meta)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  model: {MODEL_NAME}  epochs: {EPOCHS}  batch: {BATCH}  "
          f"lr: {LR}  seeds: {SEEDS}")

    # Legacy repos (e.g. prajjwal1/bert-tiny) ship only vocab.txt, which
    # transformers v5 cannot auto-convert; all models here share the standard
    # 30522-wordpiece uncased vocab, so fall back when tokenizer.json is absent.
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    except ValueError:
        tok = AutoTokenizer.from_pretrained("bert-base-uncased")

    label2id = {c: i for i, c in enumerate(config.CLASSES)}
    id2label = {i: c for c, i in label2id.items()}

    def to_hf(texts, labels):
        ds = Dataset.from_dict({"text": texts, "label": [label2id[l] for l in labels]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN),
                      batched=True)

    # ---- split train -> train + temporal val (test sets stay untouched) ----
    train = sorted(load("train"), key=lambda d: d["created_at"])
    n_val = max(1, int(len(train) * VAL_FRACTION))
    val_data, train_data = train[-n_val:], train[:-n_val]
    print(f"train {len(train_data)} / val {len(val_data)} (temporal tail — test untouched)")

    tr_texts, tr_labels = texts_labels(train_data)
    va_texts, va_labels = texts_labels(val_data)
    ds_train = to_hf(tr_texts, tr_labels)
    ds_val = to_hf(va_texts, va_labels)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"f1": f1_score(labels, preds, average="macro",
                               labels=list(range(len(config.CLASSES))), zero_division=0),
                "accuracy": accuracy_score(labels, preds)}

    # Sqrt-inverse-frequency class weights: plain CE ignores the minority
    # classes; full inverse frequency lets a 1-example class dominate the
    # gradient. The square root is the standard dampening between the two.
    counts = collections.Counter(tr_labels)
    total = sum(counts.values())
    w = torch.tensor([np.sqrt(total / (len(config.CLASSES) * max(counts[c], 1)))
                      for c in config.CLASSES], dtype=torch.float32)
    print(f"class weights: {dict(zip(config.CLASSES, w.round(decimals=2).tolist()))}")

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = F.cross_entropy(outputs.logits, labels,
                                   weight=w.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    def make_trainer(model, seed):
        eff_batch = max(1, BATCH * GRAD_ACCUM)
        total_steps = -(-len(ds_train) // eff_batch) * EPOCHS
        args = TrainingArguments(
            output_dir=config.MODELS + "/finetune_ckpts", num_train_epochs=EPOCHS,
            learning_rate=LR, per_device_train_batch_size=BATCH,
            per_device_eval_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=max(1, int(0.1 * total_steps)), weight_decay=0.01,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
            fp16=torch.cuda.is_available(),   # fp16 only on GPU; CPU stays fp32
            full_determinism=True,            # identical numbers on every re-run
            logging_steps=20, seed=seed, report_to=[])
        return WeightedTrainer(model=model, args=args, train_dataset=ds_train,
                               eval_dataset=ds_val, data_collator=DataCollatorWithPadding(tok),
                               compute_metrics=compute_metrics,
                               callbacks=[EarlyStoppingCallback(early_stopping_patience=4)])

    # ---- multi-seed training, model chosen on VAL macro-F1 ----
    seed_dir = {}
    seed_val = {}
    seed_epoch = {}
    for seed in SEEDS:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=len(config.CLASSES), id2label=id2label, label2id=label2id)
        trainer = make_trainer(model, seed)
        trainer.train()
        seed_val[seed] = round(trainer.state.best_metric, 4)
        eval_f1s = [h["eval_f1"] for h in trainer.state.log_history if "eval_f1" in h]
        seed_epoch[seed] = int(np.argmax(eval_f1s)) + 1
        seed_dir[seed] = os.path.join(config.MODELS, f"finetune_seed{seed}")
        trainer.save_model(seed_dir[seed])
        tok.save_pretrained(seed_dir[seed])
        print(f"seed {seed}: best val macro-F1 {trainer.state.best_metric:.3f} "
              f"@ epoch {seed_epoch[seed]}")
        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best_seed = max(seed_val, key=seed_val.get)
    best_epoch = seed_epoch[best_seed]
    print(f"\nselected seed {best_seed} on val macro-F1 ({seed_val[best_seed]:.3f}) "
          f"-> refit on train+val for {best_epoch} epochs")

    # ---- refit on train+val at the selected epoch count ----
    # Val-selection should not permanently cost 15% of a small train set:
    # standard practice is to refit the selected configuration on train+val.
    full_train = to_hf(tr_texts + va_texts, tr_labels + va_labels)
    eff_batch = max(1, BATCH * GRAD_ACCUM)
    refit_steps = -(-len(full_train) // eff_batch) * best_epoch
    refit_args = TrainingArguments(
        output_dir=config.MODELS + "/finetune_ckpts", num_train_epochs=best_epoch,
        learning_rate=LR, per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACCUM,
        warmup_steps=max(1, int(0.1 * refit_steps)), weight_decay=0.01,
        eval_strategy="no", save_strategy="no", seed=best_seed,
        fp16=torch.cuda.is_available(), full_determinism=True, report_to=[])
    refit_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(config.CLASSES), id2label=id2label, label2id=label2id)
    refit_trainer = WeightedTrainer(model=refit_model, args=refit_args,
                                    train_dataset=full_train,
                                    data_collator=DataCollatorWithPadding(tok))
    refit_trainer.train()

    out_dir = os.path.join(config.MODELS, "finetune")
    refit_trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    best_model = refit_trainer.model
    eval_trainer = Trainer(model=best_model,
                           args=TrainingArguments(output_dir=config.MODELS + "/finetune_ckpts",
                                                  per_device_eval_batch_size=BATCH,
                                                  report_to=[]),
                           data_collator=DataCollatorWithPadding(tok))

    # ---- one-shot test evaluation with the selected model ----
    train_meta = {"val_macro_f1": seed_val[best_seed], "selected_seed": best_seed,
                  "selected_epoch": best_epoch, "seed_val_scores": seed_val,
                  "epochs": EPOCHS, "lr": LR, "batch": BATCH,
                  "refit": "retrained on train+val at the selected epoch",
                  "loss": "sqrt-inverse-frequency class weights"}
    for split in ("test_inrepo", "test_crossrepo"):
        evaluate_split(eval_trainer, tok, best_model, split, load(split),
                       id2label, MODEL_NAME, train_meta)

    # clean per-seed dirs (the final model is the refit in models/finetune)
    for seed, path in seed_dir.items():
        shutil.rmtree(path, ignore_errors=True)
    shutil.rmtree(config.MODELS + "/finetune_ckpts", ignore_errors=True)


if __name__ == "__main__":
    main()
