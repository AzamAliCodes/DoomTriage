"use client";

import { useState } from "react";
import { Check, Copy, Lock } from "lucide-react";
import type { DryRunPayload, PriorityTier } from "@/lib/types";

export const CATEGORY_META: Record<
  string,
  { badge: string; bar: string }
> = {
  bug: {
    badge:
      "bg-[#FFEBE9] text-[#CF222E] border-[#FF8182]/40 dark:bg-[#F85149]/15 dark:text-[#FF7B72] dark:border-[#F85149]/35",
    bar: "bg-[#CF222E] dark:bg-[#F85149]",
  },
  feature: {
    badge:
      "bg-[#FBEFFF] text-[#8250DF] border-[#D8B9FF]/60 dark:bg-[#A371F7]/15 dark:text-[#D2A8FF] dark:border-[#A371F7]/35",
    bar: "bg-[#8250DF] dark:bg-[#A371F7]",
  },
  documentation: {
    badge:
      "bg-[#DDF4FF] text-[#0969DA] border-[#80CCFF]/60 dark:bg-[#388BFD]/15 dark:text-[#79C0FF] dark:border-[#388BFD]/35",
    bar: "bg-[#0969DA] dark:bg-[#58A6FF]",
  },
  question: {
    badge:
      "bg-[#DAFBE1] text-[#1A7F37] border-[#82E596]/60 dark:bg-[#3FB950]/15 dark:text-[#56D364] dark:border-[#3FB950]/35",
    bar: "bg-[#1A7F37] dark:bg-[#3FB950]",
  },
};

const TIER_STYLES: Record<PriorityTier, string> = {
  HIGH: "bg-[#FFEBE9] text-[#CF222E] border-[#FF8182]/40 dark:bg-[#F85149]/15 dark:text-[#FF7B72] dark:border-[#F85149]/35",
  MEDIUM:
    "bg-[#FFF8C5] text-[#9A6700] border-[#D4A72C]/40 dark:bg-[#D29922]/15 dark:text-[#E3B341] dark:border-[#D29922]/35",
  LOW: "bg-[#F6F8FA] text-[#656D76] border-[#D0D7DE] dark:bg-[#21262D] dark:text-[#8B949E] dark:border-[#30363D]",
};

export function LabelBadge({ label }: { label: string | null }) {
  if (!label) {
    return (
      <span className="inline-flex items-center rounded-full border border-[#D0D7DE] bg-[#F6F8FA] px-2 py-0.5 text-[11px] font-medium text-[#656D76] dark:border-[#30363D] dark:bg-[#21262D] dark:text-[#8B949E]">
        unclassified
      </span>
    );
  }
  const style =
    CATEGORY_META[label]?.badge ??
    "bg-[#F6F8FA] text-[#1F2328] border-[#D0D7DE] dark:bg-[#21262D] dark:text-[#E6EDF3] dark:border-[#30363D]";
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize leading-none ${style}`}
    >
      {label}
    </span>
  );
}

export function TierBadge({
  tier,
  score,
}: {
  tier: PriorityTier;
  score: number;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10.5px] font-medium leading-none ${TIER_STYLES[tier]}`}
    >
      <span>P{score}</span>
      <span>{tier}</span>
    </span>
  );
}

export function DryRunCard({ payload }: { payload: DryRunPayload }) {
  const [copied, setCopied] = useState(false);
  const formatted = JSON.stringify(payload, null, 2);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(formatted);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className="overflow-hidden rounded-md border border-[#D0D7DE] bg-white text-[#1F2328] dark:border-[#30363D] dark:bg-[#0D1117] dark:text-[#E6EDF3]">
      <div className="flex items-center justify-between border-b border-[#D0D7DE] bg-[#F6F8FA] px-3 py-1.5 dark:border-[#30363D] dark:bg-[#161B22]">
        <div className="flex items-center gap-2 text-[11px] text-[#656D76] dark:text-[#8B949E]">
          <Lock className="h-3 w-3 text-[#1A7F37] dark:text-[#3FB950]" />
          <span className="font-semibold text-[#1F2328] dark:text-[#E6EDF3]">
            Dry-run REST payload
          </span>
          <span className="rounded-full border border-[#1A7F37]/30 bg-[#DAFBE1] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#1A7F37] dark:border-[#3FB950]/35 dark:bg-[#238636]/20 dark:text-[#56D364]">
            writes disabled
          </span>
        </div>
        <button
          type="button"
          onClick={handleCopy}
          className="gh-btn inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-[#1A7F37] dark:text-[#3FB950]" />
              Copied
            </>
          ) : (
            <>
              <Copy className="h-3 w-3 text-[#656D76] dark:text-[#8B949E]" />
              Copy
            </>
          )}
        </button>
      </div>
      <pre className="overflow-x-auto bg-[#F6F8FA] p-3 font-mono text-[11.5px] leading-relaxed text-[#1F2328] dark:bg-[#0D1117] dark:text-[#E6EDF3]">
        {formatted}
      </pre>
    </div>
  );
}
