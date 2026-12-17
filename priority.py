"""Priority score — an explicit, transparent HEURISTIC (no ground truth claim).

The PS statement asks for priority, but no standard labels exist, so this is
a 0-100 urgency score from observable signals. Presented as a suggestion,
never as a measured metric.
"""
import re

CRASH_PATTERNS = re.compile(
    r"\b(crash|traceback|exception|segfault|core dump|stack trace|panic)\b", re.I)
REGRESSION = re.compile(r"\b(regression|used to work|since v?\d+\.\d+|broke after)\b", re.I)
VERSION_HINT = re.compile(r"\bv?\d+\.\d+(\.\d+)?\b")
SEVERE = re.compile(r"\b(data loss|memory leak|security|deadlock|corrupt|hangs|freeze)\b", re.I)


def priority_score(issue: dict) -> tuple[int, list[str]]:
    """Return (score 0-100, list of reasons). Deterministic and explainable."""
    text = issue.get("text", "")
    reasons, score = [], 0

    if CRASH_PATTERNS.search(text):
        score += 30; reasons.append("crash/exception wording")
    if SEVERE.search(text):
        score += 25; reasons.append("severity keywords")
    if REGRESSION.search(text):
        score += 20; reasons.append("regression claim")
    if VERSION_HINT.search(text):
        score += 10; reasons.append("version info present (reproducible)")
    n_comments = issue.get("comments", 0)
    if n_comments >= 5:
        score += 10; reasons.append(f"{n_comments} comments (activity)")
    n_react = issue.get("reactions", 0)
    if n_react >= 5:
        score += 15; reasons.append(f"{n_react} reactions (user demand)")

    return min(score, 100), reasons


def tier(score: int) -> str:
    return "HIGH" if score >= 60 else "MEDIUM" if score >= 30 else "LOW"


if __name__ == "__main__":
    import collections
    import json
    import os

    import config
    with open(os.path.join(config.DATA_CLEAN, "issues.json"), encoding="utf-8") as f:
        issues = json.load(f)
    dist = collections.Counter(tier(priority_score(i)[0]) for i in issues)
    print("priority tiers over cached issues:", dict(dist))
    print("\ntop 5 by urgency:")
    for i in sorted(issues, key=lambda x: -priority_score(x)[0])[:5]:
        s, r = priority_score(i)
        print(f"  [{tier(s):6}] {s:3} {i['text'][:70]!r} <- {'; '.join(r)}")
