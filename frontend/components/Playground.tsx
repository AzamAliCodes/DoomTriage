"use client";

import { useEffect, useState } from "react";
import { AlertTriangle, ChevronDown, ChevronUp, Loader2 } from "lucide-react";
import { getPresets, predictIssue } from "@/lib/api";
import type { PredictResponse, PresetItem } from "@/lib/types";
import { CATEGORY_META, DryRunCard, LabelBadge, TierBadge } from "./Badges";

export function Playground() {
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [repo, setRepo] = useState("owner/repo");
  const [issueNumber, setIssueNumber] = useState(1234);
  const [showExtra, setShowExtra] = useState(false);

  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getPresets()
      .then((d) => {
        setPresets(d.presets);
        if (d.presets.length > 0) {
          setTitle(d.presets[0].title);
          setBody(d.presets[0].body);
        }
      })
      .catch(() => {});
  }, []);

  const runPrediction = async (t: string, b: string, r: string, n: number) => {
    const combined = (t + "\n" + b).trim();
    if (combined.length < 10) {
      setResult(null);
      setError(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await predictIssue({
        title: t,
        body: b,
        repo: r,
        number: n,
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const timer = setTimeout(() => {
      runPrediction(title, body, repo, issueNumber);
    }, 280);
    return () => clearTimeout(timer);
  }, [title, body, repo, issueNumber]);

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      <div className="gh-box overflow-hidden lg:col-span-6">
        <div className="gh-header flex flex-wrap items-center justify-between gap-2 px-4 py-2">
          <h2 className="text-xs font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
            New issue input
          </h2>
          <div className="flex flex-wrap gap-1">
            {presets.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setTitle(p.title);
                  setBody(p.body);
                }}
                className="gh-btn px-2 py-0.5 text-[11px] font-medium"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-3 p-4">
          <div>
            <label className="mb-1 block text-xs font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
              Title
            </label>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Issue title..."
              className="gh-input w-full px-3 py-1.5 text-sm"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
              Body
            </label>
            <textarea
              rows={7}
              value={body}
              onChange={(e) => setBody(e.target.value)}
              placeholder="Paste issue description, traceback, or question..."
              className="gh-input w-full px-3 py-2 text-xs leading-relaxed"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <input
              type="text"
              value={repo}
              onChange={(e) => setRepo(e.target.value)}
              aria-label="Target repository"
              className="gh-input w-full px-3 py-1.5 font-mono text-xs"
            />
            <input
              type="number"
              min={1}
              value={issueNumber}
              onChange={(e) =>
                setIssueNumber(Math.max(1, Number(e.target.value) || 1))
              }
              aria-label="Issue number"
              className="gh-input w-full px-3 py-1.5 font-mono text-xs"
            />
          </div>
        </div>
      </div>

      <div className="gh-box overflow-hidden lg:col-span-6">
        <div className="gh-header flex items-center justify-between px-4 py-2">
          <h2 className="text-xs font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
            Triage prediction
          </h2>
          {loading && (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0969DA] dark:text-[#58A6FF]" />
          )}
        </div>

        <div className="space-y-3.5 p-4">
          {error && (
            <div className="flex items-center gap-2 rounded-md border border-[#FF8182]/50 bg-[#FFEBE9] p-3 text-xs text-[#CF222E] dark:border-[#F85149]/40 dark:bg-[#3B1719] dark:text-[#FF7B72]">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {!result && !error ? (
            <div className="rounded-md border border-dashed border-[#D0D7DE] p-8 text-center text-xs text-[#656D76] dark:border-[#30363D] dark:text-[#8B949E]">
              Type at least 10 characters to score.
            </div>
          ) : (
            result && (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#D0D7DE] bg-[#F6F8FA] px-3 py-2 text-xs dark:border-[#30363D] dark:bg-[#161B22]">
                  <div className="flex items-center gap-2">
                    <LabelBadge label={result.suggested_label} />
                    <span className="font-mono font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
                      {(result.confidence * 100).toFixed(1)}%
                    </span>
                    {result.needs_review && (
                      <span className="rounded-full border border-[#D4A72C]/40 bg-[#FFF8C5] px-2 py-0.5 text-[10.5px] font-medium text-[#9A6700] dark:border-[#D29922]/35 dark:bg-[#D29922]/15 dark:text-[#E3B341]">
                        Needs review
                      </span>
                    )}
                  </div>
                  <TierBadge tier={result.tier} score={result.priority} />
                </div>

                <div className="grid grid-cols-2 gap-x-5 gap-y-2 rounded-md border border-[#D0D7DE] p-3 dark:border-[#30363D]">
                  {result.probs.map((row) => {
                    const bar = CATEGORY_META[row.label]?.bar ?? "bg-zinc-400";
                    return (
                      <div key={row.label}>
                        <div className="mb-0.5 flex items-center justify-between text-[11px]">
                          <span className="capitalize text-[#1F2328] dark:text-[#E6EDF3]">
                            {row.label}
                          </span>
                          <span className="font-mono tabular-nums text-[#656D76] dark:text-[#8B949E]">
                            {(row.probability * 100).toFixed(0)}%
                          </span>
                        </div>
                        <div className="h-1.5 overflow-hidden rounded-full bg-[#EAEEF2] dark:bg-[#21262D]">
                          <div
                            className={`h-full rounded-full ${bar}`}
                            style={{
                              width: `${Math.max(4, row.probability * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="border-t border-[#D8DEE4] pt-3 dark:border-[#21262D]">
                  <button
                    type="button"
                    onClick={() => setShowExtra((v) => !v)}
                    className="gh-btn inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium"
                  >
                    <span>
                      {showExtra
                        ? "Hide related & dry-run JSON"
                        : "Show related & dry-run JSON"}
                    </span>
                    {showExtra ? (
                      <ChevronUp className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5" />
                    )}
                  </button>

                  {showExtra && (
                    <div className="mt-3 space-y-3">
                      {result.similar.length > 0 && (
                        <div className="divide-y divide-[#D8DEE4] rounded-md border border-[#D0D7DE] dark:divide-[#21262D] dark:border-[#30363D]">
                          {result.similar.map((s) => (
                            <div
                              key={s.ref}
                              className="flex items-center justify-between gap-2 px-3 py-1.5 text-[11px]"
                            >
                              <span className="truncate font-mono text-[#0969DA] dark:text-[#58A6FF]">
                                {s.ref}
                              </span>
                              <span className="shrink-0 font-mono font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
                                {s.similarity.toFixed(2)}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                      <DryRunCard payload={result.dry_run_payload} />
                    </div>
                  )}
                </div>
              </>
            )
          )}
        </div>
      </div>
    </div>
  );
}
