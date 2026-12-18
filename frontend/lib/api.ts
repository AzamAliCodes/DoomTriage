import type {
  DecisionRecord,
  DryRunPayload,
  HealthResponse,
  IssuesResponse,
  LoadRepoResponse,
  MetricsResponse,
  PredictResponse,
  PresetItem,
} from "./types";

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore json parse errors
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const getHealth = () => apiFetch<HealthResponse>("/api/health");

export const getPresets = () =>
  apiFetch<{ presets: PresetItem[] }>("/api/presets");

export const getIssues = (params: {
  repo: string;
  tiers: string[];
  needsReviewOnly: boolean;
  sort: "needs_review" | "priority" | "confidence";
  search: string;
  page: number;
  pageSize?: number;
}) => {
  const qs = new URLSearchParams({
    repo: params.repo,
    tiers: params.tiers.join(","),
    needs_review_only: String(params.needsReviewOnly),
    sort: params.sort,
    search: params.search,
    page: String(params.page),
    page_size: String(params.pageSize ?? 10),
  });
  return apiFetch<IssuesResponse>(`/api/issues?${qs.toString()}`);
};

export const predictIssue = (payload: {
  title: string;
  body: string;
  repo: string;
  number: number;
}) =>
  apiFetch<PredictResponse>("/api/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const getDecisions = () =>
  apiFetch<{ items: DecisionRecord[]; total: number }>("/api/decisions");

export const submitDecision = (payload: {
  repo: string;
  number: number;
  decision: "approved" | "edited" | "rejected";
  suggested_label: string;
  final_label: string;
  priority: number;
}) =>
  apiFetch<{ record: DecisionRecord; dry_run_payload: DryRunPayload | null }>(
    "/api/decisions",
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );

export const resetDecisions = () =>
  apiFetch<{ status: string }>("/api/decisions", { method: "DELETE" });

export const getMetrics = () => apiFetch<MetricsResponse>("/api/metrics");

export const loadCustomRepo = (repo: string) =>
  apiFetch<LoadRepoResponse>("/api/repos/load", {
    method: "POST",
    body: JSON.stringify({ repo, state: "all", limit: 50 }),
  });
