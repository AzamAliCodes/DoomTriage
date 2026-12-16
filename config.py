"""DoomTriage — shared configuration: repos, label maps, paths."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_RAW = os.path.join(ROOT, "data", "raw")
DATA_CLEAN = os.path.join(ROOT, "data", "clean")
MODELS = os.path.join(ROOT, "models")
METRICS = os.path.join(ROOT, "metrics")
RESULTS = os.path.join(ROOT, "results")

for d in (DATA_RAW, DATA_CLEAN, MODELS, METRICS, RESULTS):
    os.makedirs(d, exist_ok=True)

# Target taxonomy (Tier 3 PS 03 statement: bug reports, feature requests,
# documentation issues, user queries)
CLASSES = ["bug", "feature", "documentation", "question"]

# Per-repo mapping of maintainer labels -> our taxonomy. A repo contributes an
# issue only if ALL its labels resolve through this map and exactly one class
# remains. Repos are also the cross-repo holdout units.
REPOS = {
    "scikit-learn/scikit-learn": {
        "Bug": "bug",
        "Enhancement": "feature",
        "Documentation": "documentation",
        "Question": "question",
    },
    "pandas-dev/pandas": {
        "Bug": "bug",
        "Enhancement": "feature",
        "Docs": "documentation",
        "Usage": "question",
    },
    "nodejs/node": {
        "confirmed-bug": "bug",
        "feature request": "feature",
        "doc": "documentation",
        "question": "question",
    },
}

# Cross-repo holdout: train never sees these repos (the credibility move).
# kind/support is mapped to question (user queries) — stated in the README.
HOLDOUT_REPOS = ["kubernetes/kubernetes"]
for _name, _map in {
    "kubernetes/kubernetes": {
        "kind/bug": "bug",
        "kind/feature": "feature",
        "kind/documentation": "documentation",
        "kind/support": "question",
    }
}.items():
    REPOS[_name] = _map

TEMPORAL_TRAIN_FRACTION = 0.8  # per-repo chronological split
RANDOM_SEED = 42
MAX_PAGES_PER_REPO = 5         # 100 issues/page; raise after adding GITHUB_TOKEN
