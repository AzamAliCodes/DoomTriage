"""Pull labeled GitHub issues into data/raw/{owner}_{repo}.json.

Uses the GitHub REST API. Unauthenticated: 60 requests/hour -> keep
MAX_PAGES_PER_REPO low. With GITHUB_TOKEN set (env var): 5000/hour.

    export GITHUB_TOKEN=ghp_xxx   # optional but strongly recommended
    python data_pull.py                    # open issues, cache-resumable
    python data_pull.py --closed-pages 3   # + 3 pages of CLOSED issues/repo,
                                           #   merged & deduped into the cache
    python data_pull.py --by-label         # + 1 page per MAPPED label per repo
                                           #   (state=all), minority-class targeted
Closed issues matter: they carry the label diversity (answered questions,
completed docs/features) that open issues — which skew heavily to bug — lack.
--by-label goes further: it queries /issues?labels=<mapped label> directly, so
every fetched issue carries a trainable label instead of the ~45% mapping
yield of a generic pull. That is the direct fix for minority-class starvation
(e.g. 3 `question` examples in the pilot cache); with a token, raise
--label-pages to 3+ for real support in every class.
"""
import argparse
import json
import os
import time

import requests

import config

API = "https://api.github.com"


def fetch_repo(full_name: str, token: str | None, state: str = "open",
               max_pages: int | None = None, labels: list[str] | None = None) -> list[dict]:
    """Fetch issues (PRs excluded) newest-first, paginated.

    `labels` filters server-side by GitHub label names (comma-joined) — the
    targeted pull used by --by-label. Paces requests (1/s) to stay clear of
    GitHub's secondary burst limits; on a 403 sleeps at most 90s, and gives
    up after 3 consecutive 403s.
    """
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "doomtriage/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    issues, seen_pages, hits_403 = [], 0, 0
    limit = max_pages if max_pages else config.MAX_PAGES_PER_REPO
    params = {"state": state, "per_page": 100, "sort": "created", "direction": "desc"}
    if labels:
        params["labels"] = ",".join(labels)
    while seen_pages < limit:
        params["page"] = seen_pages + 1
        r = requests.get(f"{API}/repos/{full_name}/issues", headers=headers,
                         params=params, timeout=30)
        if r.status_code == 403:
            hits_403 += 1
            if hits_403 > 3:
                print(f"  giving up after 3 consecutive 403s", flush=True)
                break
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(10, min(reset - time.time(), 90))
            print(f"  403 ({hits_403}/3) — backing off {int(wait)}s ...", flush=True)
            time.sleep(wait)
            continue
        hits_403 = 0
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        issues.extend(batch)
        seen_pages += 1
        remaining = r.headers.get("X-RateLimit-Remaining", "?")
        print(f"  page {seen_pages}: +{len(batch)} issues (rate left: {remaining})", flush=True)
        time.sleep(1.0)          # pace: 1 req/s, secondary-limit friendly
    return [i for i in issues if "pull_request" not in i]


def to_record(issue: dict) -> dict:
    return {
        "number": issue["number"],
        "title": issue["title"] or "",
        "body": (issue["body"] or "")[:6000],   # truncate long bodies
        "labels": [l["name"] for l in issue.get("labels", [])],
        "created_at": issue["created_at"],
        "comments": issue.get("comments", 0),
        "reactions": (issue.get("reactions") or {}).get("total_count", 0),
        "url": issue["html_url"],
    }


def merge_records(old: list[dict], new: list[dict]) -> list[dict]:
    """Dedupe by issue number, keep the newest order."""
    seen = {r["number"] for r in old}
    merged = old + [r for r in new if r["number"] not in seen]
    merged.sort(key=lambda r: r["created_at"], reverse=True)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--closed-pages", type=int, default=0,
                    help="also pull N pages of CLOSED issues per repo, merge into cache")
    ap.add_argument("--by-label", action="store_true",
                    help="also pull 1+ page per mapped label per repo (state=all) — "
                         "directly targets the minority classes")
    ap.add_argument("--label-pages", type=int, default=1,
                    help="pages per label when --by-label is on (default 1)")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        print("NOTE: GITHUB_TOKEN not set — 60 req/hour limit applies.\n", flush=True)
    for repo in config.REPOS:
        out = os.path.join(config.DATA_RAW, repo.replace("/", "__") + ".json")
        cached = []
        if os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                cached = json.load(f)
            print(f"{repo}: {len(cached)} issues cached")
        else:
            print(f"pulling {repo} (open) ...")
            cached = [to_record(i) for i in fetch_repo(repo, token, state="open")]
            print(f"  saved {len(cached)} open issues")
        if args.closed_pages > 0:
            print(f"pulling {repo} (closed, {args.closed_pages} pages) ...")
            closed = [to_record(i) for i in
                      fetch_repo(repo, token, state="closed", max_pages=args.closed_pages)]
            before = len(cached)
            cached = merge_records(cached, closed)
            print(f"  +{len(cached) - before} closed issues (deduped) -> total {len(cached)}")
        if args.by_label:
            for label_name in config.REPOS[repo]:
                print(f"pulling {repo} (label '{label_name}', {args.label_pages} page(s)) ...")
                got = [to_record(i) for i in
                       fetch_repo(repo, token, state="all", max_pages=args.label_pages,
                                  labels=[label_name])]
                before = len(cached)
                cached = merge_records(cached, got)
                print(f"  '{label_name}': +{len(cached) - before} new (deduped) "
                      f"-> total {len(cached)}")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(cached, f, ensure_ascii=False)
        print(f"  cache -> {out}\n")


if __name__ == "__main__":
    main()
