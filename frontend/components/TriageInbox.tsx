"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowUp,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  CircleDot,
  ExternalLink,
  Link2,
  Loader2,
  Pencil,
  Search,
  X,
} from "lucide-react";
import { getIssues, loadCustomRepo, submitDecision } from "@/lib/api";
import type {
  DryRunPayload,
  HealthResponse,
  IssueItem,
  IssueLabel,
} from "@/lib/types";
import { CATEGORY_META, DryRunCard, LabelBadge, TierBadge } from "./Badges";

const ALL_LABELS: IssueLabel[] = ["bug", "feature", "documentation", "question"];

const STARTER_SUGGESTIONS: Array<{
  title: string;
  subtitle: string;
  repo: string;
}> = [
  {
    title: "kubernetes/kubernetes",
    subtitle: "Analyze repository issues",
    repo: "kubernetes/kubernetes",
  },
  {
    title: "tiangolo/fastapi",
    subtitle: "Analyze repository issues",
    repo: "tiangolo/fastapi",
  },
  {
    title: "pallets/flask",
    subtitle: "Analyze repository issues",
    repo: "pallets/flask",
  },
  {
    title: "rust-lang/rust",
    subtitle: "Analyze repository issues",
    repo: "rust-lang/rust",
  },
];

export function TriageInbox({
  health,
  onDecisionsChanged,
  started,
  onStartedChange,
}: {
  health: HealthResponse | null;
  onDecisionsChanged: () => void;
  started: boolean;
  onStartedChange: (started: boolean) => void;
}) {
  const [repo, setRepo] = useState("all");
  const [tierFilter, setTierFilter] = useState("ALL");
  const [needsReviewOnly, setNeedsReviewOnly] = useState(false);
  const [searchInput, setSearchInput] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);

  const [repoUrlInput, setRepoUrlInput] = useState("");
  const [loadingRepo, setLoadingRepo] = useState(false);
  const [repoError, setRepoError] = useState<string | null>(null);

  const [items, setItems] = useState<IssueItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showDetails, setShowDetails] = useState(false);
  const [customRepos, setCustomRepos] = useState<string[]>([]);
  const [repoStats, setRepoStats] = useState<{
    total: number;
    needs_review: number;
    high_priority: number;
  } | null>(null);
  const [total, setTotal] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editLabel, setEditLabel] = useState<IssueLabel>("bug");
  const [dryRunMap, setDryRunMap] = useState<Record<string, DryRunPayload>>({});
  const [actedMap, setActedMap] = useState<
    Record<string, { decision: "approved" | "edited" | "rejected"; label: string }>
  >({});
  const [busyId, setBusyId] = useState<string | null>(null);
  const [toast, setToast] = useState<{
    msg: string;
    tone: "success" | "info" | "error";
  } | null>(null);

  useEffect(() => {
    const t = setTimeout(() => {
      setSearch(searchInput);
      setPage(1);
    }, 220);
    return () => clearTimeout(t);
  }, [searchInput]);

  const loadIssues = useCallback(() => {
    let cancelled = false;
    const tiers =
      tierFilter === "ALL" ? ["HIGH", "MEDIUM", "LOW"] : [tierFilter];
    getIssues({
      repo,
      tiers,
      needsReviewOnly,
      sort: "needs_review",
      search,
      page,
      pageSize: 8,
    })
      .then((data) => {
        if (cancelled) return;
        setItems(data.items);
        setTotal(data.total);
        setTotalPages(data.total_pages);
        setCustomRepos(data.custom_repos ?? []);
        setRepoStats(data.repo_stats ?? null);
        setSelectedId((prev) =>
          prev && data.items.some((it) => it.id === prev)
            ? prev
            : data.items[0]?.id ?? null
        );
        setError(null);
      })
      .catch((e) => {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : "Failed to load issues");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [repo, tierFilter, needsReviewOnly, search, page]);

  useEffect(() => {
    return loadIssues();
  }, [loadIssues]);

  const showToast = (msg: string, tone: "success" | "info" | "error") => {
    setToast({ msg, tone });
    setTimeout(() => setToast(null), 2600);
  };

  const openRepoView = (targetRepo: string) => {
    setRepo(targetRepo);
    setNeedsReviewOnly(false);
    setTierFilter("ALL");
    setSearchInput("");
    setSearch("");
    setPage(1);
    setRepoError(null);
    onStartedChange(true);
  };

  const analyzeAndOpenRepo = async (raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed || loadingRepo) return;
    setLoadingRepo(true);
    setRepoError(null);
    try {
      const res = await loadCustomRepo(trimmed);
      setRepoUrlInput("");
      openRepoView(res.repo);
      showToast(`Loaded ${res.count} issues from ${res.repo}`, "success");
    } catch (err) {
      setRepoError(
        err instanceof Error ? err.message : "Failed to load repository"
      );
    } finally {
      setLoadingRepo(false);
    }
  };

  const handleLoadRepo = async (e: React.FormEvent) => {
    e.preventDefault();
    await analyzeAndOpenRepo(repoUrlInput);
  };

  const handleDecision = async (
    issue: IssueItem,
    decision: "approved" | "edited" | "rejected",
    finalLabel: string
  ) => {
    setBusyId(issue.id);
    try {
      const res = await submitDecision({
        repo: issue.repo,
        number: issue.number,
        decision,
        suggested_label: issue.suggested_label ?? "",
        final_label: finalLabel,
        priority: issue.priority,
      });
      setActedMap((prev) => ({
        ...prev,
        [issue.id]: { decision, label: finalLabel },
      }));
      if (res.dry_run_payload) {
        setDryRunMap((prev) => ({
          ...prev,
          [issue.id]: res.dry_run_payload!,
        }));
        setShowDetails(true);
      }
      setEditingId(null);
      onDecisionsChanged();
      if (decision === "rejected") {
        showToast(`Rejected ${issue.repo}#${issue.number}`, "info");
      } else {
        showToast(
          `${decision === "approved" ? "Approved" : "Saved"} '${finalLabel}'`,
          "success"
        );
      }
    } catch (e) {
      showToast(
        e instanceof Error ? e.message : "Failed to save decision",
        "error"
      );
    } finally {
      setBusyId(null);
    }
  };

  const buildPreviewPayload = (issue: IssueItem): DryRunPayload =>
    dryRunMap[issue.id] ?? {
      dry_run: true,
      writes: "disabled — DoomTriage never mutates GitHub on its own",
      method: "POST",
      would_call: `POST /repos/${issue.repo}/issues/${issue.number}/labels`,
      url: `https://api.github.com/repos/${issue.repo}/issues/${issue.number}/labels`,
      json: { labels: [issue.suggested_label ?? "bug"] },
    };

  const selectedIssue =
    items.find((it) => it.id === selectedId) ?? items[0] ?? null;

  const statTotal = repoStats?.total ?? health?.total_issues ?? 0;
  const statReview = repoStats?.needs_review ?? health?.needs_review_count ?? 0;
  const statHigh = repoStats?.high_priority ?? health?.high_priority_count ?? 0;

  return (
    <div className="space-y-3">
      {toast && (
        <div
          className={`fixed bottom-4 right-4 z-50 rounded-md border px-3.5 py-2 text-xs font-medium shadow-md ${
            toast.tone === "error"
              ? "border-[#FF8182]/50 bg-[#FFEBE9] text-[#CF222E] dark:border-[#F85149]/40 dark:bg-[#3B1719] dark:text-[#FF7B72]"
              : toast.tone === "success"
                ? "border-[#1A7F37]/30 bg-[#DAFBE1] text-[#1A7F37] dark:border-[#3FB950]/40 dark:bg-[#122D1B] dark:text-[#56D364]"
                : "border-[#D0D7DE] bg-[#F6F8FA] text-[#1F2328] dark:border-[#30363D] dark:bg-[#161B22] dark:text-[#E6EDF3]"
          }`}
        >
          {toast.msg}
        </div>
      )}

      {!started ? (
        <div className="mx-auto flex min-h-[calc(100vh-170px)] max-w-2xl flex-col items-center justify-center px-2 py-8">
          <h1 className="text-center text-2xl font-semibold tracking-tight text-[#1F2328] dark:text-[#E6EDF3]">
            Which repository do you want to triage?
          </h1>
          <p className="mt-2 max-w-lg text-center text-xs text-[#656D76] dark:text-[#8B949E]">
            Paste any public GitHub repository URL to analyze issues, or
            choose one below.
          </p>

          <form
            onSubmit={handleLoadRepo}
            className="mt-6 w-full rounded-xl border border-[#D0D7DE] bg-[#FFFFFF] p-2.5 shadow-sm transition focus-within:border-[#0969DA] focus-within:ring-2 focus-within:ring-[#0969DA]/15 dark:border-[#30363D] dark:bg-[#161B22] dark:focus-within:border-[#58A6FF] dark:focus-within:ring-[#58A6FF]/20"
          >
            <div className="flex items-center gap-2 px-1.5 py-1">
              <Link2 className="h-4 w-4 shrink-0 text-[#656D76] dark:text-[#8B949E]" />
              <input
                type="text"
                value={repoUrlInput}
                onChange={(e) => setRepoUrlInput(e.target.value)}
                placeholder="Paste GitHub URL or owner/repo (e.g. tiangolo/fastapi)..."
                disabled={loadingRepo}
                className="w-full bg-transparent text-sm text-[#1F2328] placeholder-[#656D76] outline-none dark:text-[#E6EDF3] dark:placeholder-[#8B949E]"
              />
              <button
                type="submit"
                disabled={loadingRepo || !repoUrlInput.trim()}
                className="gh-btn-primary inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium disabled:opacity-45"
              >
                {loadingRepo ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <ArrowUp className="h-3.5 w-3.5" />
                )}
                <span>{loadingRepo ? "Analyzing..." : "Analyze"}</span>
              </button>
            </div>
          </form>

          {repoError && (
            <div className="mt-3 flex w-full items-center justify-between rounded-md border border-[#FF8182]/40 bg-[#FFEBE9] px-3 py-2 text-xs text-[#CF222E] dark:border-[#F85149]/40 dark:bg-[#3B1719] dark:text-[#FF7B72]">
              <span>{repoError}</span>
              <button
                type="button"
                onClick={() => setRepoError(null)}
                className="ml-2 underline"
              >
                Dismiss
              </button>
            </div>
          )}

          <div className="mt-4 flex w-full items-center gap-2">
            <span className="text-[10px] uppercase tracking-wider font-semibold text-[#656D76] dark:text-[#8B949E]">
              Suggested repositories
            </span>
          </div>
          <div className="mt-2 grid w-full grid-cols-1 gap-2 sm:grid-cols-2">
            {STARTER_SUGGESTIONS.map((item) => (
              <div
                key={item.title}
                className="gh-box flex items-center justify-between gap-2 px-3.5 py-2.5 transition hover:border-[#0969DA] hover:bg-[#F6F8FA] dark:hover:border-[#58A6FF] dark:hover:bg-[#1C2128]"
              >
                <button
                  type="button"
                  disabled={loadingRepo}
                  onClick={() => void analyzeAndOpenRepo(item.repo)}
                  className="min-w-0 flex-1 cursor-pointer text-left disabled:opacity-50"
                >
                  <div className="truncate text-xs font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
                    {item.title}
                  </div>
                  <div className="mt-0.5 truncate text-[11px] text-[#656D76] dark:text-[#8B949E]">
                    {item.subtitle}
                  </div>
                </button>
                <div className="flex shrink-0 items-center gap-1.5">
                  <a
                    href={`https://github.com/${item.repo}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    title={`Open ${item.repo} on GitHub`}
                    aria-label={`Open ${item.repo} on GitHub`}
                    className="rounded-md p-1 text-[#656D76] transition hover:bg-[#EAECEF] hover:text-[#1F2328] dark:text-[#8B949E] dark:hover:bg-[#21262D] dark:hover:text-[#E6EDF3]"
                  >
                    <svg
                      viewBox="0 0 16 16"
                      width="14"
                      height="14"
                      fill="currentColor"
                      aria-hidden="true"
                    >
                      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z" />
                    </svg>
                  </a>
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <>
      {/* Repo Loader + Filter Bar */}
      <div className="space-y-2">
        <form
          onSubmit={handleLoadRepo}
          className="flex flex-wrap items-center gap-2"
        >
          <button
            type="button"
            onClick={() => {
              onStartedChange(false);
              setRepoError(null);
            }}
            className="gh-btn inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#1F2328] dark:text-[#E6EDF3]"
            title="Back to repository prompt"
          >
            <ArrowLeft className="h-3.5 w-3.5 text-[#656D76] dark:text-[#8B949E]" />
            Home
          </button>
          <div className="relative min-w-[240px] flex-1">
            <Link2 className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#656D76] dark:text-[#8B949E]" />
            <input
              type="text"
              value={repoUrlInput}
              onChange={(e) => setRepoUrlInput(e.target.value)}
              placeholder="Paste any GitHub repo URL or owner/repo (e.g. tiangolo/fastapi)..."
              className="gh-input w-full py-1.5 pl-8 pr-3 text-xs"
            />
          </div>
          <button
            type="submit"
            disabled={loadingRepo || !repoUrlInput.trim()}
            className="gh-btn inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium disabled:opacity-50"
          >
            {loadingRepo && <Loader2 className="h-3 w-3 animate-spin" />}
            {loadingRepo ? "Analyzing..." : "Analyze repo"}
          </button>
          {customRepos.includes(repo) && (
            <button
              type="button"
              onClick={() => {
                setRepo("all");
                setPage(1);
              }}
              className="gh-btn px-2.5 py-1.5 text-xs font-medium text-[#656D76] dark:text-[#8B949E]"
            >
              All repositories
            </button>
          )}
        </form>

        {repoError && (
          <div className="flex items-center justify-between gap-2 rounded-md border border-[#FF8182]/50 bg-[#FFEBE9] px-3 py-1.5 text-xs text-[#CF222E] dark:border-[#F85149]/40 dark:bg-[#3B1719] dark:text-[#FF7B72]">
            <span>{repoError}</span>
            <button
              type="button"
              onClick={() => setRepoError(null)}
              className="text-[11px] font-medium underline"
            >
              Dismiss
            </button>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative min-w-[220px] flex-1">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#656D76] dark:text-[#8B949E]" />
            <input
              type="text"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="Search issues..."
              className="gh-input w-full py-1.5 pl-8 pr-3 text-xs"
            />
          </div>

          <div className="inline-flex overflow-hidden rounded-md border border-[#D0D7DE] bg-[#F6F8FA] text-xs font-medium dark:border-[#30363D] dark:bg-[#161B22]">
            <button
              type="button"
              onClick={() => {
                setNeedsReviewOnly(false);
                setTierFilter("ALL");
                setPage(1);
              }}
              className={`px-2.5 py-1.5 transition ${
                !needsReviewOnly && tierFilter === "ALL"
                  ? "bg-[#0969DA] text-white dark:bg-[#1F6FEB]"
                  : "text-[#1F2328] hover:bg-[#EAECEF] dark:text-[#E6EDF3] dark:hover:bg-[#21262D]"
              }`}
            >
              All ({statTotal})
            </button>
            <button
              type="button"
              onClick={() => {
                setNeedsReviewOnly((v) => !v);
                setPage(1);
              }}
              className={`border-l border-[#D0D7DE] px-2.5 py-1.5 transition dark:border-[#30363D] ${
                needsReviewOnly
                  ? "bg-[#9A6700] text-white dark:bg-[#9E6A03]"
                  : "text-[#1F2328] hover:bg-[#EAECEF] dark:text-[#E6EDF3] dark:hover:bg-[#21262D]"
              }`}
            >
              Review ({statReview})
            </button>
            <button
              type="button"
              onClick={() => {
                setTierFilter((t) => (t === "HIGH" ? "ALL" : "HIGH"));
                setPage(1);
              }}
              className={`border-l border-[#D0D7DE] px-2.5 py-1.5 transition dark:border-[#30363D] ${
                tierFilter === "HIGH"
                  ? "bg-[#CF222E] text-white dark:bg-[#DA3633]"
                  : "text-[#1F2328] hover:bg-[#EAECEF] dark:text-[#E6EDF3] dark:hover:bg-[#21262D]"
              }`}
            >
              High ({statHigh})
            </button>
          </div>

          <select
            value={repo}
            onChange={(e) => {
              setRepo(e.target.value);
              setPage(1);
            }}
            aria-label="Filter by repository"
            className="gh-btn px-2.5 py-1.5 text-xs font-medium"
          >
            <option value="all">All repositories</option>
            {customRepos.length > 0 && (
              <optgroup label="Loaded repositories">
                {customRepos.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </optgroup>
            )}
          </select>
        </div>
      </div>

      {error && (
        <div className="flex items-center justify-between gap-3 rounded-md border border-[#FF8182]/50 bg-[#FFEBE9] px-3 py-2 text-xs text-[#CF222E] dark:border-[#F85149]/40 dark:bg-[#3B1719] dark:text-[#FF7B72]">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => loadIssues()}
            className="gh-btn px-2 py-0.5 text-xs font-medium text-[#CF222E] dark:text-[#FF7B72]"
          >
            Retry
          </button>
        </div>
      )}

      {/* Split Workspace */}
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12">
        {/* LEFT: Issue List */}
        <section className="gh-box overflow-hidden lg:col-span-6">
          <div className="gh-header flex items-center justify-between px-3 py-2 text-xs">
            <span className="inline-flex items-center gap-1.5 font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
              <CircleDot className="h-3.5 w-3.5 text-[#1A7F37] dark:text-[#3FB950]" />
              {total} Issues
              <span className="font-normal text-[#656D76] dark:text-[#8B949E]">
                · Page {page}/{totalPages}
              </span>
            </span>

            <div className="flex items-center gap-1">
              <button
                type="button"
                disabled={page <= 1 || loading}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="gh-btn inline-flex items-center gap-0.5 px-2 py-0.5 text-[11px] font-medium disabled:opacity-40"
              >
                <ChevronLeft className="h-3 w-3" />
                Prev
              </button>
              <button
                type="button"
                disabled={page >= totalPages || loading}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="gh-btn inline-flex items-center gap-0.5 px-2 py-0.5 text-[11px] font-medium disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3 w-3" />
              </button>
            </div>
          </div>

          {loading ? (
            <div className="divide-y divide-[#D8DEE4] dark:divide-[#21262D]">
              {[1, 2, 3, 4, 5, 6].map((s) => (
                <div
                  key={s}
                  className="h-14 animate-pulse bg-white px-3 py-2 dark:bg-[#0D1117]"
                />
              ))}
            </div>
          ) : items.length === 0 ? (
            <div className="p-8 text-center text-xs text-[#656D76] dark:text-[#8B949E]">
              No issues match your filters.
            </div>
          ) : (
            <div className="divide-y divide-[#D8DEE4] dark:divide-[#21262D]">
              {items.map((issue) => {
                const isSelected = selectedIssue?.id === issue.id;
                const acted = actedMap[issue.id];
                return (
                  <div
                    key={issue.id}
                    role="button"
                    tabIndex={0}
                    onClick={() => {
                      setSelectedId(issue.id);
                      setEditingId(null);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        setSelectedId(issue.id);
                      }
                    }}
                    className={`relative flex cursor-pointer items-start gap-2.5 px-3 py-2.5 transition ${
                      isSelected
                        ? "bg-[#F6F8FA] dark:bg-[#161B22]"
                        : "bg-white hover:bg-[#F6F8FA] dark:bg-[#0D1117] dark:hover:bg-[#161B22]"
                    }`}
                  >
                    {isSelected && (
                      <span className="absolute bottom-0 left-0 top-0 w-[2.5px] bg-[#0969DA] dark:bg-[#2F81F7]" />
                    )}

                    <CircleDot
                      className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                        issue.needs_review
                          ? "text-[#9A6700] dark:text-[#D29922]"
                          : "text-[#1A7F37] dark:text-[#3FB950]"
                      }`}
                    />

                    <div className="min-w-0 flex-1">
                      <div className="line-clamp-1 text-[13px] font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
                        {issue.title || "(untitled issue)"}
                      </div>
                      <div className="mt-1 flex items-center justify-between gap-2 text-[11px] text-[#656D76] dark:text-[#8B949E]">
                        <div className="flex items-center gap-2">
                          <span className="font-mono">
                            {issue.repo}#{issue.number}
                          </span>
                          {acted && (
                            <span className="font-semibold capitalize text-[#1A7F37] dark:text-[#3FB950]">
                              · {acted.decision}
                            </span>
                          )}
                        </div>
                        <div className="flex items-center gap-1.5">
                          <LabelBadge label={issue.suggested_label} />
                          {issue.tier === "HIGH" && (
                            <TierBadge
                              tier={issue.tier}
                              score={issue.priority}
                            />
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* RIGHT: Detail Panel */}
        <aside className="gh-box overflow-hidden lg:sticky lg:top-4 lg:col-span-6">
          {selectedIssue ? (
            <div>
              <div className="gh-header flex flex-wrap items-start justify-between gap-3 px-4 py-3">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 text-[11px] text-[#656D76] dark:text-[#8B949E]">
                    {selectedIssue.url ? (
                      <a
                        href={selectedIssue.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 font-mono font-medium text-[#0969DA] hover:underline dark:text-[#58A6FF]"
                      >
                        {selectedIssue.repo}#{selectedIssue.number}
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    ) : (
                      <span className="font-mono">
                        {selectedIssue.repo}#{selectedIssue.number}
                      </span>
                    )}
                  </div>
                  <h2 className="mt-1 text-[15px] font-semibold leading-snug text-[#1F2328] dark:text-[#E6EDF3]">
                    {selectedIssue.title || "(untitled issue)"}
                  </h2>
                </div>

                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    type="button"
                    disabled={
                      busyId === selectedIssue.id ||
                      !selectedIssue.suggested_label
                    }
                    onClick={() =>
                      handleDecision(
                        selectedIssue,
                        "approved",
                        selectedIssue.suggested_label ?? "bug"
                      )
                    }
                    className="gh-btn-primary inline-flex items-center gap-1 px-3 py-1 text-xs font-semibold disabled:opacity-40"
                  >
                    <Check className="h-3.5 w-3.5" />
                    Approve
                  </button>
                  <button
                    type="button"
                    title="Edit label"
                    onClick={() => {
                      setEditingId(
                        editingId === selectedIssue.id ? null : selectedIssue.id
                      );
                      setEditLabel(
                        (selectedIssue.suggested_label as IssueLabel) ?? "bug"
                      );
                    }}
                    className="gh-btn inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium"
                  >
                    <Pencil className="h-3 w-3 text-[#656D76] dark:text-[#8B949E]" />
                    Edit
                  </button>
                  <button
                    type="button"
                    title="Reject"
                    disabled={busyId === selectedIssue.id}
                    onClick={() =>
                      handleDecision(selectedIssue, "rejected", "")
                    }
                    className="gh-btn inline-flex items-center px-2 py-1 text-xs text-[#656D76] hover:text-[#CF222E] disabled:opacity-40 dark:text-[#8B949E] dark:hover:text-[#F85149]"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              <div className="space-y-4 p-4">
                {editingId === selectedIssue.id && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#D0D7DE] bg-[#F6F8FA] p-2.5 dark:border-[#30363D] dark:bg-[#161B22]">
                    <div className="flex flex-wrap gap-1.5">
                      {ALL_LABELS.map((lab) => (
                        <button
                          key={lab}
                          type="button"
                          onClick={() => setEditLabel(lab)}
                          className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize ${
                            editLabel === lab
                              ? "bg-[#0969DA] text-white dark:bg-[#1F6FEB]"
                              : "gh-btn"
                          }`}
                        >
                          {lab}
                        </button>
                      ))}
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={busyId === selectedIssue.id}
                        onClick={() =>
                          handleDecision(selectedIssue, "edited", editLabel)
                        }
                        className="gh-btn-primary px-2.5 py-1 text-xs font-semibold"
                      >
                        Save
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingId(null)}
                        className="px-2 py-1 text-xs text-[#656D76] hover:text-[#1F2328] dark:text-[#8B949E] dark:hover:text-[#E6EDF3]"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#D0D7DE] bg-[#F6F8FA] px-3 py-2 text-xs dark:border-[#30363D] dark:bg-[#161B22]">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[#656D76] dark:text-[#8B949E]">
                      Suggested:
                    </span>
                    <LabelBadge label={selectedIssue.suggested_label} />
                    <span className="font-mono font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
                      {Math.round(selectedIssue.confidence * 100)}%
                    </span>
                    {selectedIssue.needs_review && (
                      <span className="rounded-full border border-[#D4A72C]/40 bg-[#FFF8C5] px-2 py-0.5 text-[10.5px] font-medium text-[#9A6700] dark:border-[#D29922]/35 dark:bg-[#D29922]/15 dark:text-[#E3B341]">
                        Needs review
                      </span>
                    )}
                  </div>
                  <TierBadge
                    tier={selectedIssue.tier}
                    score={selectedIssue.priority}
                  />
                </div>

                <p className="max-h-40 overflow-y-auto text-xs leading-relaxed text-[#1F2328] dark:text-[#E6EDF3]">
                  {selectedIssue.body || "No description provided."}
                </p>

                <div className="border-t border-[#D8DEE4] pt-3 dark:border-[#21262D]">
                  <button
                    type="button"
                    onClick={() => setShowDetails((v) => !v)}
                    className="gh-btn inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium"
                  >
                    <span>
                      {showDetails
                        ? "Hide analysis & payload"
                        : "Show analysis & payload"}
                    </span>
                    {showDetails ? (
                      <ChevronUp className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5" />
                    )}
                  </button>

                  {showDetails && (
                    <div className="mt-3 space-y-3">
                      {selectedIssue.probs && (
                        <div className="grid grid-cols-2 gap-x-5 gap-y-2 rounded-md border border-[#D0D7DE] p-3 dark:border-[#30363D]">
                          {Object.entries(selectedIssue.probs)
                            .sort((a, b) => b[1] - a[1])
                            .map(([lab, pr]) => {
                              const bar =
                                CATEGORY_META[lab]?.bar ?? "bg-zinc-400";
                              return (
                                <div key={lab}>
                                  <div className="mb-0.5 flex items-center justify-between text-[11px]">
                                    <span className="capitalize text-[#1F2328] dark:text-[#E6EDF3]">
                                      {lab}
                                    </span>
                                    <span className="font-mono tabular-nums text-[#656D76] dark:text-[#8B949E]">
                                      {(pr * 100).toFixed(0)}%
                                    </span>
                                  </div>
                                  <div className="h-1.5 overflow-hidden rounded-full bg-[#EAEEF2] dark:bg-[#21262D]">
                                    <div
                                      className={`h-full rounded-full ${bar}`}
                                      style={{
                                        width: `${Math.max(4, pr * 100)}%`,
                                      }}
                                    />
                                  </div>
                                </div>
                              );
                            })}
                        </div>
                      )}

                      {selectedIssue.priority_reasons.length > 0 && (
                        <div className="text-[11px] text-[#656D76] dark:text-[#8B949E]">
                          <span className="font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
                            Priority signals:{" "}
                          </span>
                          {selectedIssue.priority_reasons.join(", ")}
                        </div>
                      )}

                      {selectedIssue.related.length > 0 && (
                        <div className="divide-y divide-[#D8DEE4] rounded-md border border-[#D0D7DE] dark:divide-[#21262D] dark:border-[#30363D]">
                          {selectedIssue.related.map((r) => (
                            <div
                              key={r.ref}
                              className="flex items-center justify-between gap-2 px-3 py-1.5 text-[11px]"
                            >
                              <span className="truncate font-mono text-[#0969DA] dark:text-[#58A6FF]">
                                {r.ref}
                              </span>
                              <span className="shrink-0 font-mono font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
                                {r.similarity.toFixed(2)}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}

                      <DryRunCard
                        payload={buildPreviewPayload(selectedIssue)}
                      />
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div className="p-8 text-center text-xs text-[#656D76] dark:text-[#8B949E]">
              Select an issue from the list.
            </div>
          )}
        </aside>
      </div>
        </>
      )}
    </div>
  );
}
