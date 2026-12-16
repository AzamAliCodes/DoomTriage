"""Clean raw issues, map labels to the 4-class taxonomy, build splits.

Splits (the evaluation story):
  1. temporal  : per-repo chronological 80/20 -> train/test (no leakage:
                 test issues are strictly newer than train issues)
  2. crossrepo : entirely held-out repos (config.HOLDOUT_REPOS) as an
                 additional unseen-repo test set

Outputs:
  data/clean/issues.json    all mapped issues with 'label' field; the RAW
                            GitHub label names are preserved in a 'labels'
                            list so downstream evaluation (e.g. duplicate
                            detection) can consult maintainer-assigned
                            labels instead of heuristics only
  data/clean/train.json / test_inrepo.json / test_crossrepo.json
"""
import json
import os
from collections import Counter

import config


def map_label(raw_labels: list[str], repo: str) -> str | None:
    label_map = config.REPOS[repo]
    mapped = {label_map[name] for name in raw_labels if name in label_map}
    return mapped.pop() if len(mapped) == 1 else None


def clean_text(title: str, body: str) -> str:
    """Strip boilerplate that would leak repo-specific artifacts."""
    text = (title + "\n" + body).replace("\r", " ")
    lines = [ln.strip() for ln in text.split("\n")]
    keep = [ln for ln in lines
            if not ln.startswith(("#", "###", "**", "<!--", "- [ ]", "- [x]"))]
    return " ".join(" ".join(keep).split())[:4000]


def main() -> None:
    issues = []
    for fname in sorted(os.listdir(config.DATA_RAW)):
        if not fname.endswith(".json"):
            continue
        repo = fname[:-5].replace("__", "/")
        with open(os.path.join(config.DATA_RAW, fname), encoding="utf-8") as f:
            raw = json.load(f)
        kept = 0
        for it in raw:
            label = map_label(it["labels"], repo)
            if not label:
                continue
            text = clean_text(it["title"], it["body"])
            if len(text) < 30:  # too short to classify reliably
                continue
            issues.append({"repo": repo, "number": it["number"], "text": text,
                           "label": label, "labels": list(it.get("labels", [])),
                           "created_at": it["created_at"],
                           "comments": it["comments"], "reactions": it["reactions"]})
            kept += 1
        print(f"{repo}: mapped {kept}/{len(raw)} issues")

    print("\nclass distribution:", dict(Counter(i["label"] for i in issues)))

    with open(os.path.join(config.DATA_CLEAN, "issues.json"), "w", encoding="utf-8") as f:
        json.dump(issues, f, ensure_ascii=False)

    by_repo = {}
    for it in issues:
        by_repo.setdefault(it["repo"], []).append(it)

    train, test_in = [], []
    for repo, items in sorted(by_repo.items()):
        items.sort(key=lambda x: x["created_at"])          # chronological
        if repo in config.HOLDOUT_REPOS:
            # ENTIRE repo stays out of training — the cross-repo test set is
            # truly unseen. (Adding its chronological head to train, even
            # "just 80%", would leak the holdout into the model.)
            continue
        cut = int(len(items) * config.TEMPORAL_TRAIN_FRACTION)
        train += items[:cut]
        test_in += items[cut:]
        print(f"{repo}: train {cut} / in-repo test {len(items) - cut}")

    test_cross = [i for i in issues if i["repo"] in config.HOLDOUT_REPOS]

    for name, part in (("train", train), ("test_inrepo", test_in),
                       ("test_crossrepo", test_cross)):
        with open(os.path.join(config.DATA_CLEAN, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(part, f, ensure_ascii=False)
        print(f"{name}: {len(part)} issues")


if __name__ == "__main__":
    main()
