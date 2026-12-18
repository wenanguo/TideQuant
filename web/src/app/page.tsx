"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { ComparePanel } from "@/components/ComparePanel";
import { CostChart } from "@/components/CostChart";
import { EMPTY_FILTERS, Filters, type FilterState } from "@/components/Filters";
import { HealthPanel } from "@/components/HealthPanel";
import { JobList } from "@/components/JobList";
import { MetricCards } from "@/components/MetricCards";
import { NewJobForm } from "@/components/NewJobForm";
import { EquityChart } from "@/components/EquityChart";
import { WindowChart } from "@/components/WindowChart";
import { ExperimentTable } from "@/components/ExperimentTable";
import { getExperiments, getJobs } from "@/lib/api";
import type { ExperimentEntry, Job } from "@/lib/types";

type Tab = "console" | "dashboard";

export default function Page() {
  const [tab, setTab] = useState<Tab>("console");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [tick, setTick] = useState(0);

  const [filters, setFilters] = useState<FilterState>(EMPTY_FILTERS);
  const [entries, setEntries] = useState<ExperimentEntry[]>([]);
  const [facets, setFacets] = useState<{ providers: string[]; universes: string[] }>({
    providers: [],
    universes: [],
  });
  const [selected, setSelected] = useState<string[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);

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

  // 筛选选项的来源：未筛选的全量数据（否则选中一项后其他项就从下拉里消失了）
  useEffect(() => {
    let cancelled = false;
    getExperiments()
      .then((all) => {
        if (cancelled) return;
        setFacets({
          providers: Array.from(new Set(all.map((item) => item.provider_uri ?? "（未标注）"))).sort(),
          universes: Array.from(new Set(all.map((item) => item.universe ?? "（未标注）"))).sort(),
        });
      })
      .catch(() => {
        // 忽略：选项为空也能用
      });
    return () => {
      cancelled = true;
    };
  }, [tick]);

  // 看板数据
  useEffect(() => {
    let cancelled = false;
    getExperiments({
      kind: filters.kind,
      provider_uri: filters.provider_uri,
      universe: filters.universe,
      sort_by: filters.sort_by,
    })
      .then((list) => {
        if (cancelled) return;
        setEntries(list);
        setLoadError(null);
      })
      .catch((exc: unknown) => {
        if (cancelled) return;
        setLoadError(exc instanceof Error ? exc.message : String(exc));
      });
    return () => {
      cancelled = true;
    };
  }, [filters, tick]);

  const toggle = useCallback((id: string) => {
    setSelected((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : prev.length >= 4 ? prev : [...prev, id],
    );
  }, []);

  const selectedEntries = useMemo(
    () => entries.filter((entry) => selected.includes(entry.id)),
    [entries, selected],
  );

  return (
    <main className="mx-auto max-w-7xl p-6">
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
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
            <Filters value={filters} facets={facets} count={entries.length} onChange={setFilters} />
          </div>

          {loadError && (
            <p className="rounded-md bg-red-50 px-3 py-2 text-xs text-red-700 dark:bg-red-950 dark:text-red-300">
              {loadError}
            </p>
          )}

          <ExperimentTable entries={entries} selected={selected} onToggle={toggle} />

          {selected.length > 0 && (
            <div className="space-y-4">
              <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-200">
                关键指标（已选 {selected.length} 个）
              </h2>
              <MetricCards entries={selectedEntries} />
              <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-200">并排对比</h2>
              <ComparePanel entries={selectedEntries} />
              <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-200">图表</h2>
              <div className="grid gap-4 lg:grid-cols-2">
                <EquityChart entries={selectedEntries} />
                <WindowChart entries={selectedEntries} />
              </div>
              <CostChart entries={selectedEntries} />
            </div>
          )}
        </div>
      )}
    </main>
  );
}
