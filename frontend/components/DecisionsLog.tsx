"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Download, Trash2 } from "lucide-react";
import { getDecisions, resetDecisions } from "@/lib/api";
import type { DecisionRecord } from "@/lib/types";
import { LabelBadge } from "./Badges";

export function DecisionsLog({
  onDecisionsChanged,
}: {
  onDecisionsChanged: () => void;
}) {
  const [items, setItems] = useState<DecisionRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);

  const load = useCallback(() => {
    let cancelled = false;
    getDecisions()
      .then((d) => {
        if (!cancelled) {
          setItems(d.items);
          setError(null);
        }
      })
      .catch((e) => {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : "Failed to load decisions");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return load();
  }, [load]);

  const handleReset = async () => {
    if (!confirmReset) {
      setConfirmReset(true);
      return;
    }
    try {
      await resetDecisions();
      setConfirmReset(false);
      setItems([]);
      onDecisionsChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to reset decisions");
    }
  };

  if (loading) {
    return <div className="gh-box h-48 animate-pulse" />;
  }

  return (
    <div className="space-y-3">
      {error && (
        <div className="flex items-center gap-2 rounded-md border border-[#FF8182]/50 bg-[#FFEBE9] p-3 text-xs text-[#CF222E] dark:border-[#F85149]/40 dark:bg-[#3B1719] dark:text-[#FF7B72]">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <section className="gh-box overflow-hidden">
        <div className="gh-header flex flex-wrap items-center justify-between gap-2 px-4 py-2 text-xs">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
              Decisions ({items.length})
            </span>
            <span className="text-[#656D76] dark:text-[#8B949E]">
              · Saved locally to{" "}
              <code className="font-mono text-[11px] text-[#1F2328] dark:text-[#E6EDF3]">
                triage_decisions.csv
              </code>
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            {items.length > 0 && (
              <>
                <a
                  href="/api/decisions/csv"
                  download="triage_decisions.csv"
                  className="gh-btn inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium"
                >
                  <Download className="h-3 w-3" />
                  Export CSV
                </a>
                <button
                  type="button"
                  onClick={handleReset}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium ${
                    confirmReset
                      ? "gh-btn-danger"
                      : "gh-btn text-[#CF222E] dark:text-[#FF7B72]"
                  }`}
                >
                  <Trash2 className="h-3 w-3" />
                  {confirmReset ? "Confirm reset" : "Reset"}
                </button>
              </>
            )}
          </div>
        </div>

        {items.length === 0 ? (
          <div className="p-10 text-center text-xs text-[#656D76] dark:text-[#8B949E]">
            No decisions logged yet. Approve, edit, or reject an issue in the
            Issues tab to record it here.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#D8DEE4] bg-[#F6F8FA] text-[11px] text-[#656D76] dark:border-[#21262D] dark:bg-[#161B22] dark:text-[#8B949E]">
                  <th className="px-4 py-2 font-medium">Timestamp</th>
                  <th className="px-4 py-2 font-medium">Issue</th>
                  <th className="px-4 py-2 font-medium">Action</th>
                  <th className="px-4 py-2 font-medium">Suggested</th>
                  <th className="px-4 py-2 font-medium">Final</th>
                  <th className="px-4 py-2 font-medium">Priority</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#D8DEE4] dark:divide-[#21262D]">
                {items.map((d, idx) => (
                  <tr key={`${d.ts}-${d.repo}-${d.number}-${idx}`}>
                    <td className="px-4 py-2 font-mono text-[11px] text-[#656D76] dark:text-[#8B949E]">
                      {d.ts}
                    </td>
                    <td className="px-4 py-2 font-mono text-[11px] text-[#0969DA] dark:text-[#58A6FF]">
                      {d.repo}#{d.number}
                    </td>
                    <td className="px-4 py-2">
                      <span
                        className={`inline-flex rounded-full px-2 py-0.5 text-[10.5px] font-medium capitalize ${
                          d.decision === "approved"
                            ? "bg-[#DAFBE1] text-[#1A7F37] dark:bg-[#3FB950]/15 dark:text-[#56D364]"
                            : d.decision === "edited"
                              ? "bg-[#FBEFFF] text-[#8250DF] dark:bg-[#A371F7]/15 dark:text-[#D2A8FF]"
                              : "bg-[#F6F8FA] text-[#656D76] dark:bg-[#21262D] dark:text-[#8B949E]"
                        }`}
                      >
                        {d.decision}
                      </span>
                    </td>
                    <td className="px-4 py-2">
                      {d.suggested_label ? (
                        <LabelBadge label={d.suggested_label} />
                      ) : (
                        "—"
                      )}
                    </td>
                    <td className="px-4 py-2">
                      {d.final_label ? (
                        <LabelBadge label={d.final_label} />
                      ) : (
                        <span className="text-[#656D76] dark:text-[#8B949E]">
                          —
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2 font-mono tabular-nums text-[#656D76] dark:text-[#8B949E]">
                      {d.priority}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
