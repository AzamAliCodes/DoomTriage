"use client";

import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  CheckSquare,
  CircleDot,
  Code2,
  Download,
  Moon,
  Sun,
} from "lucide-react";
import { getHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";
import { TriageInbox } from "@/components/TriageInbox";
import { DecisionsLog } from "@/components/DecisionsLog";
import { Playground } from "@/components/Playground";
import { ModelsMetrics } from "@/components/ModelsMetrics";

type TabId = "inbox" | "decisions" | "playground" | "metrics";

export default function HomePage() {
  const [tab, setTab] = useState<TabId>("inbox");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [dark, setDark] = useState(false);
  const [inboxStarted, setInboxStarted] = useState(false);

  const refreshHealth = useCallback(() => {
    getHealth()
      .then(setHealth)
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    try {
      const saved = localStorage.getItem("dt-theme");
      const isDark = saved === "dark";
      document.documentElement.classList.toggle("dark", isDark);
      setTimeout(() => setDark(isDark), 0);
    } catch {
      // ignore
    }
  }, []);

  const toggleTheme = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    try {
      localStorage.setItem("dt-theme", next ? "dark" : "light");
    } catch {
      // ignore
    }
  };

  const navItems: {
    id: TabId;
    label: string;
    icon: React.ReactNode;
    count?: number;
  }[] = [
    {
      id: "inbox",
      label: "Issues",
      icon: <CircleDot className="h-3.5 w-3.5" />,
      count: health?.total_issues,
    },
    {
      id: "decisions",
      label: "Decisions",
      icon: <CheckSquare className="h-3.5 w-3.5" />,
      count: health?.decisions_count,
    },
    {
      id: "playground",
      label: "Playground",
      icon: <Code2 className="h-3.5 w-3.5" />,
    },
    {
      id: "metrics",
      label: "Models & Metrics",
      icon: <BarChart3 className="h-3.5 w-3.5" />,
    },
  ];

  return (
    <div className="min-h-screen bg-[#FFFFFF] text-[#1F2328] dark:bg-[#0D1117] dark:text-[#E6EDF3]">
      {/* Header */}
      <header className="border-b border-[#D0D7DE] bg-[#F6F8FA] dark:border-[#30363D] dark:bg-[#161B22]">
        <div className="mx-auto max-w-[1360px] px-4 pt-3 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-2.5">
            <button
              type="button"
              onClick={() => {
                setTab("inbox");
                setInboxStarted(false);
              }}
              className="inline-flex cursor-pointer items-center rounded-full border border-[#D0D7DE] bg-[#FFFFFF] px-3 py-1 text-[15px] font-bold tracking-tight text-[#1F2328] shadow-xs transition hover:border-[#0969DA] hover:bg-[#F6F8FA] dark:border-[#30363D] dark:bg-[#21262D] dark:text-[#E6EDF3] dark:hover:border-[#58A6FF] dark:hover:bg-[#30363D]"
              title="Back to repository selector"
            >
              DoomTriage
            </button>

            <div className="flex items-center gap-2 text-xs">
              {inboxStarted && (
                <a
                  href="/api/decisions/csv"
                  download="triage_decisions.csv"
                  className="gh-btn inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium"
                >
                  <Download className="h-3.5 w-3.5 text-[#656D76] dark:text-[#8B949E]" />
                  CSV ({health?.decisions_count ?? 0})
                </a>
              )}

              {/* Proper Light / Dark Toggle Switch */}
              <button
                type="button"
                role="switch"
                aria-checked={dark}
                onClick={toggleTheme}
                aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
                title={dark ? "Switch to light mode" : "Switch to dark mode"}
                className="relative inline-flex h-7 w-13 shrink-0 cursor-pointer items-center rounded-full border border-[#D0D7DE] bg-[#EAEEF2] p-0.5 transition-colors dark:border-[#30363D] dark:bg-[#21262D]"
              >
                <Sun className="pointer-events-none ml-1 h-3.5 w-3.5 text-[#9A6700] dark:text-[#6E7681]" />
                <Moon className="pointer-events-none ml-auto mr-1 h-3.5 w-3.5 text-[#656D76] dark:text-[#8B949E]" />
                <span
                  className={`absolute left-0.5 flex h-5.5 w-5.5 items-center justify-center rounded-full border border-[#D0D7DE] bg-white shadow-xs transition-transform duration-150 dark:border-[#484F58] dark:bg-[#0D1117] ${
                    dark ? "translate-x-6" : "translate-x-0"
                  }`}
                >
                  {dark ? (
                    <Moon className="h-3 w-3 text-[#E6EDF3]" />
                  ) : (
                    <Sun className="h-3 w-3 text-[#9A6700]" />
                  )}
                </span>
              </button>
            </div>
          </div>

          {inboxStarted && (
            <nav className="flex items-center gap-1">
              {navItems.map((item) => {
                const active = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setTab(item.id)}
                    className={`relative inline-flex items-center gap-1.5 px-3 py-2 text-xs transition ${
                      active
                        ? "font-semibold text-[#1F2328] dark:text-[#E6EDF3]"
                        : "font-medium text-[#656D76] hover:text-[#1F2328] dark:text-[#8B949E] dark:hover:text-[#E6EDF3]"
                    }`}
                  >
                    {item.icon}
                    <span>{item.label}</span>
                    {item.count !== undefined && (
                      <span className="rounded-full bg-[#AFB8C1]/25 px-1.5 py-0.5 font-mono text-[10.5px] font-medium text-[#1F2328] dark:bg-[#6E7681]/40 dark:text-[#E6EDF3]">
                        {item.count}
                      </span>
                    )}
                    {active && (
                      <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[#FD8C73] dark:bg-[#F78166]" />
                    )}
                  </button>
                );
              })}
            </nav>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-[1360px] px-4 py-4 sm:px-6">
        {tab === "inbox" && (
          <TriageInbox
            health={health}
            onDecisionsChanged={refreshHealth}
            started={inboxStarted}
            onStartedChange={setInboxStarted}
          />
        )}
        {tab === "decisions" && (
          <DecisionsLog onDecisionsChanged={refreshHealth} />
        )}
        {tab === "playground" && <Playground />}
        {tab === "metrics" && <ModelsMetrics />}
      </main>
    </div>
  );
}
