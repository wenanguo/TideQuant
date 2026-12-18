"use client";

import { useCallback, useEffect, useState } from "react";
import { HealthPanel } from "@/components/HealthPanel";
import { JobList } from "@/components/JobList";
import { NewJobForm } from "@/components/NewJobForm";
import { getJobs } from "@/lib/api";
import type { Job } from "@/lib/types";

type Tab = "console" | "dashboard";

export default function Page() {
  const [tab, setTab] = useState<Tab>("console");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [tick, setTick] = useState(0);

  const refresh = useCallback(() => setTick((value) => value + 1), []);

  // 任务列表每 2 秒刷新一次
  useEffect(() => {
    let cancelled = false;
    const load = () => {
      getJobs()
        .then((list) => {
          if (!cancelled) setJobs(list);
        })
        .catch(() => {
          // 后端不可用：下一轮再试
        });
    };
    load();
    const timer = window.setInterval(load, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [tick]);

  return (
    <main className="mx-auto max-w-6xl p-6">
      <header className="mb-5 flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold">TideQuant</h1>
          <p className="mt-1 text-xs text-slate-500">操作台与看板 —— 基于 qlib 的量化研究框架</p>
        </div>
        <nav className="flex gap-1 rounded-lg border border-slate-200 p-1 dark:border-slate-800">
          {(
            [
              ["console", "操作台"],
              ["dashboard", "看板"],
            ] as Array<[Tab, string]>
          ).map(([value, label]) => (
            <button
              key={value}
              onClick={() => setTab(value)}
              className={`rounded-md px-3 py-1 text-xs ${
                tab === value
                  ? "bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900"
                  : "text-slate-600 dark:text-slate-300"
              }`}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>

      {tab === "console" ? (
        <div className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <HealthPanel onRefresh={refresh} />
            <NewJobForm onSubmitted={refresh} />
          </div>
          <JobList jobs={jobs} onChanged={refresh} />
        </div>
      ) : (
        <section className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">
          看板（下一个阶段装配）
        </section>
      )}
    </main>
  );
}
