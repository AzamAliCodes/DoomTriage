"use client";

import { useEffect, useState } from "react";
import { AlertTriangle } from "lucide-react";
import { getMetrics } from "@/lib/api";
import type { MetricsResponse } from "@/lib/types";

export function ModelsMetrics() {
  const [data, setData] = useState<MetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedCm, setSelectedCm] = useState<string>("");
  const [selectedReport, setSelectedReport] = useState<string>("");

  useEffect(() => {
    getMetrics()
      .then((res) => {
        setData(res);
        const cmKeys = Object.keys(res.confusion_matrices);
        const repKeys = Object.keys(res.reports);
        setSelectedCm(
          cmKeys.find((k) => k.includes("finetune_test_inrepo")) ??
            cmKeys[0] ??
            ""
        );
        setSelectedReport(
          repKeys.find((k) => k.includes("test_inrepo_finetune")) ??
            repKeys[0] ??
            ""
        );
      })
      .catch((e) =>
        setError(e instanceof Error ? e.message : "Failed to load metrics")
      )
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="space-y-3">
        <div className="gh-box h-48 animate-pulse" />
        <div className="gh-box h-56 animate-pulse" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="flex items-center gap-2 rounded-md border border-[#FF8182]/50 bg-[#FFEBE9] p-3 text-xs text-[#CF222E] dark:border-[#F85149]/40 dark:bg-[#3B1719] dark:text-[#FF7B72]">
        <AlertTriangle className="h-4 w-4" />
        <span>{error ?? "Metrics unavailable"}</span>
      </div>
    );
  }

  const cm = selectedCm ? data.confusion_matrices[selectedCm] : null;
  const cmMax = cm
    ? Math.max(1, ...cm.rows.flatMap((r) => r.values))
    : 1;

  return (
    <div className="space-y-4">
      <section className="gh-box overflow-hidden">
        <div className="gh-header flex flex-wrap items-center justify-between gap-2 px-4 py-2 text-xs">
          <span className="font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
            Model Benchmarks
          </span>
          {data.dup_recall && (
            <span className="font-mono text-[11px] text-[#656D76] dark:text-[#8B949E]">
              Duplicate Recall@{data.dup_recall.k}:{" "}
              <strong className="text-[#0969DA] dark:text-[#58A6FF]">
                {data.dup_recall.recall_at_k.toFixed(3)}
              </strong>{" "}
              ({data.dup_recall.backend}, n={data.dup_recall.n_duplicate_marked})
            </span>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#D8DEE4] bg-[#F6F8FA] text-[11px] text-[#656D76] dark:border-[#21262D] dark:bg-[#161B22] dark:text-[#8B949E]">
                <th className="px-4 py-2 font-medium">Model</th>
                <th className="px-4 py-2 font-medium">Split</th>
                <th className="px-4 py-2 font-medium">Macro-F1</th>
                <th className="px-4 py-2 font-medium">Accuracy</th>
                <th className="px-4 py-2 font-medium">N</th>
                <th className="px-4 py-2 font-medium">p95 ms/issue</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#D8DEE4] dark:divide-[#21262D]">
              {data.results.map((r, idx) => {
                const isWinner = r.model.toLowerCase().includes("fine-tuned");
                return (
                  <tr
                    key={`${r.model}-${r.test_set}-${idx}`}
                    className={
                      isWinner
                        ? "bg-[#DAFBE1]/35 dark:bg-[#238636]/15"
                        : ""
                    }
                  >
                    <td className="px-4 py-2 font-medium text-[#1F2328] dark:text-[#E6EDF3]">
                      <div className="flex items-center gap-2">
                        <span>{r.model}</span>
                        {isWinner && (
                          <span className="rounded-full border border-[#1A7F37]/30 bg-[#DAFBE1] px-2 py-0.5 text-[10px] font-semibold text-[#1A7F37] dark:border-[#3FB950]/35 dark:bg-[#238636]/25 dark:text-[#56D364]">
                            active
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-2 font-mono text-[11px] text-[#656D76] dark:text-[#8B949E]">
                      {r.test_set}
                    </td>
                    <td className="px-4 py-2 font-mono font-semibold tabular-nums text-[#1F2328] dark:text-[#E6EDF3]">
                      {r.macro_f1.toFixed(3)}
                    </td>
                    <td className="px-4 py-2 font-mono tabular-nums text-[#1F2328] dark:text-[#E6EDF3]">
                      {r.accuracy.toFixed(3)}
                    </td>
                    <td className="px-4 py-2 font-mono tabular-nums text-[#656D76] dark:text-[#8B949E]">
                      {r.n}
                    </td>
                    <td className="px-4 py-2 font-mono tabular-nums text-[#1F2328] dark:text-[#E6EDF3]">
                      {r.p95_ms.toFixed(1)} ms
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <section className="gh-box overflow-hidden lg:col-span-6">
          <div className="gh-header flex items-center justify-between gap-2 px-4 py-2">
            <h3 className="text-xs font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
              Confusion Matrix
            </h3>
            <select
              value={selectedCm}
              onChange={(e) => setSelectedCm(e.target.value)}
              aria-label="Select confusion matrix"
              className="gh-btn px-2 py-0.5 font-mono text-[11px]"
            >
              {Object.keys(data.confusion_matrices).map((k) => (
                <option key={k} value={k}>
                  {k.replace("confusion_matrix_", "").replace(".txt", "")}
                </option>
              ))}
            </select>
          </div>

          {cm && (
            <div className="p-3">
              <table className="w-full border-separate border-spacing-1 text-center text-xs">
                <thead>
                  <tr>
                    <th className="p-1 text-left text-[10px] font-medium uppercase text-[#656D76] dark:text-[#8B949E]">
                      True / Pred
                    </th>
                    {cm.labels.map((lab) => (
                      <th
                        key={lab}
                        className="p-1 text-[11px] font-medium capitalize text-[#656D76] dark:text-[#8B949E]"
                      >
                        {lab.slice(0, 4)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {cm.rows.map((row) => (
                    <tr key={row.true_label}>
                      <td className="p-1 text-left text-[11px] font-semibold capitalize text-[#1F2328] dark:text-[#E6EDF3]">
                        {row.true_label}
                      </td>
                      {row.values.map((val, cIdx) => {
                        const isDiag =
                          cm.labels[cIdx]?.toLowerCase() ===
                          row.true_label.toLowerCase();
                        const intensity = val / cmMax;
                        const bg = isDiag
                          ? `rgba(46, 160, 67, ${0.18 + intensity * 0.65})`
                          : val > 0
                            ? `rgba(248, 81, 73, ${0.12 + intensity * 0.35})`
                            : "rgba(128, 128, 128, 0.08)";
                        return (
                          <td
                            key={cIdx}
                            style={{ backgroundColor: bg }}
                            className="rounded py-2 font-mono text-xs font-semibold tabular-nums text-[#1F2328] dark:text-[#E6EDF3]"
                          >
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="gh-box overflow-hidden lg:col-span-6">
          <div className="gh-header flex items-center justify-between gap-2 px-4 py-2">
            <h3 className="text-xs font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
              Classification Report
            </h3>
            <select
              value={selectedReport}
              onChange={(e) => setSelectedReport(e.target.value)}
              aria-label="Select classification report"
              className="gh-btn px-2 py-0.5 font-mono text-[11px]"
            >
              {Object.keys(data.reports).map((k) => (
                <option key={k} value={k}>
                  {k.replace("classification_report_", "").replace(".txt", "")}
                </option>
              ))}
            </select>
          </div>

          <pre className="overflow-x-auto bg-[#F6F8FA] p-3.5 font-mono text-[11.5px] leading-relaxed text-[#1F2328] dark:bg-[#0D1117] dark:text-[#E6EDF3]">
            {selectedReport ? data.reports[selectedReport] : "No report"}
          </pre>
        </section>
      </div>
    </div>
  );
}
