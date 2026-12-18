export type IssueLabel = "bug" | "feature" | "documentation" | "question";
export type PriorityTier = "HIGH" | "MEDIUM" | "LOW";

export interface RelatedIssue {
  repo: string;
  number: number;
  ref: string;
  similarity: number;
  snippet: string;
  label: string;
}

export interface IssueItem {
  id: string;
  repo: string;
  number: number;
  title: string;
  body: string;
  url?: string;
  text: string;
  raw_labels: string[];
  ground_truth: string | null;
  created_at: string | null;
  priority: number;
  tier: PriorityTier;
  priority_reasons: string[];
  probs: Record<string, number> | null;
  suggested_label: string | null;
  confidence: number;
  needs_review: boolean;
  review_reasons: string[];
  related: RelatedIssue[];
}

export interface IssuesResponse {
  items: IssueItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  needs_review_total: number;
  repos: string[];
  custom_repos: string[];
  repo_stats: {
    total: number;
    needs_review: number;
    high_priority: number;
  };
}

export interface LoadRepoResponse {
  repo: string;
  count: number;
  needs_review_count: number;
  high_priority_count: number;
}

export interface HealthResponse {
  status: string;
  model_name: string | null;
  model_kind: string | null;
  related_backend: string | null;
  total_issues: number;
  needs_review_count: number;
  high_priority_count: number;
  decisions_count: number;
}

export interface PresetItem {
  id: string;
  label: string;
  title: string;
  body: string;
}

export interface DryRunPayload {
  dry_run: boolean;
  writes: string;
  method: string;
  would_call: string;
  url: string;
  json: { labels: string[] };
}

export interface PredictResponse {
  model_name: string;
  suggested_label: string;
  confidence: number;
  probs: { label: string; probability: number }[];
  needs_review: boolean;
  review_reasons: string[];
  priority: number;
  tier: PriorityTier;
  priority_reasons: string[];
  similar: RelatedIssue[];
  dry_run_payload: DryRunPayload;
}

export interface DecisionRecord {
  ts: string;
  repo: string;
  number: number;
  decision: "approved" | "edited" | "rejected";
  suggested_label: string;
  final_label: string;
  priority: number;
}

export interface MetricsResultRow {
  model: string;
  test_set: string;
  macro_f1: number;
  accuracy: number;
  n: number;
  p95_ms: number;
}

export interface LatencyRow {
  model: string;
  test_set: string;
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
  n: number;
}

export interface ConfusionMatrixData {
  title: string;
  labels: string[];
  rows: { true_label: string; values: number[] }[];
}

export interface MetricsResponse {
  results: MetricsResultRow[];
  latency: LatencyRow[];
  dup_recall: {
    k: number;
    backend: string;
    n_indexed: number;
    n_duplicate_marked: number;
    n_maintainer_label_marked: number;
    n_heuristic_text_only: number;
    recall_at_k: number;
    provenance_note?: string;
  } | null;
  reports: Record<string, string>;
  confusion_matrices: Record<string, ConfusionMatrixData>;
  limitations: { title: string; detail: string }[];
}
