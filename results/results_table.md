| Model | Test set | macro-F1 | accuracy | n | p95 ms/issue |
|---|---|---|---|---|---|
| TF-IDF + LogReg | test_inrepo | 0.691 | 0.792 | 154 | 1.2 |
| TF-IDF + LogReg (unseen repos) | test_crossrepo | 0.508 | 0.539 | 232 | 1.2 |
| MiniLM-L6-v2 frozen + LogReg | test_inrepo | 0.540 | 0.623 | 154 | 59.7 |
| MiniLM-L6-v2 frozen + LogReg (unseen repos) | test_crossrepo | 0.364 | 0.491 | 232 | 59.6 |
| MiniLM-L6-v2 fine-tuned | test_inrepo | 0.726 | 0.779 | 154 | 60.2 |
| MiniLM-L6-v2 fine-tuned | test_crossrepo | 0.503 | 0.621 | 232 | 60.0 |
| distilbert-base-uncased-mnli zero-shot | test_inrepo | 0.279 | 0.318 | 154 | 518.1 |
| distilbert-base-uncased-mnli zero-shot | test_crossrepo | 0.198 | 0.245 | 200 | 448.6 |

Related-issue recall@5 on 32 duplicate-marked issues: **0.844** (backend: faiss, index: 1001 issues; maintainer-label-marked: 0)
*Provenance: the duplicate-marked subset uses two-tier: maintainer 'duplicate' label (n=0) OR heuristic text scan 'duplicate'/'dup of'/'dup-of' in title/body (n=32); the text tier is author-controllable. The number is an indicative smoke test, not a benchmark-grade metric.*
