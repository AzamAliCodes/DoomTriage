# Per-issue CPU inference latency (batch=1, this machine)

| Model | Test set | p50 ms | p95 ms | mean ms | n | note |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg | test_inrepo | 1.0 | 1.2 | 0.9 | 154 | CPU, batch=1, per-issue end-to-end call, median of warm-up excluded |
| TF-IDF + LogReg (unseen repos) | test_crossrepo | 0.9 | 1.2 | 0.9 | 232 | CPU, batch=1, per-issue end-to-end call, median of warm-up excluded |
| MiniLM-L6-v2 frozen + LogReg | test_inrepo | 32.0 | 59.7 | 39.9 | 154 | CPU, batch=1, per-issue end-to-end call, median of warm-up excluded |
| MiniLM-L6-v2 frozen + LogReg (unseen repos) | test_crossrepo | 32.4 | 59.6 | 41.1 | 232 | CPU, batch=1, per-issue end-to-end call, median of warm-up excluded |
| MiniLM-L6-v2 fine-tuned | test_inrepo | 32.1 | 60.2 | 40.7 | 154 | CPU, batch=1, per-issue end-to-end call, median of warm-up excluded |
| MiniLM-L6-v2 fine-tuned | test_crossrepo | 32.6 | 60.0 | 41.5 | 232 | CPU, batch=1, per-issue end-to-end call, median of warm-up excluded |
| distilbert-base-uncased-mnli zero-shot | test_inrepo | 352.6 | 518.1 | 366.2 | 154 | CPU, batch=1, per-issue pipeline() call |
| distilbert-base-uncased-mnli zero-shot | test_crossrepo | 329.9 | 448.6 | 337.4 | 200 | CPU, batch=1, per-issue pipeline() call |
