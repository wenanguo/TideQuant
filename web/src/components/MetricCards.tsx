"use client";

import type { ExperimentEntry, MetricValue } from "@/lib/types";

function fmt(value: MetricValue, digits = 2, percent = true): string {
  if (value === null || value === undefined) return "—";
  if (percent) return `${(value * 100).toFixed(digits)}%`;
  return value.toFixed(digits);
}

function Card({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
      <div className="text-[10px] text-slate-500">{label}</div>
      <div className="mt-1 text-lg font-semibold">{value}</div>
      {hint && <div className="mt-0.5 text-[10px] text-slate-400">{hint}</div>}
    </div>
  );
}

export function MetricCards({ entries }: { entries: ExperimentEntry[] }) {
  if (entries.length === 0) {
    return (
      <p className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        勾选左侧表格里的实验，这里会显示关键指标。
      </p>
    );
  }

  return (
    <div className="space-y-3">
      {entries.map((entry) => {
        const single = entry.scope === "single";
        return (
          <div key={`${entry.kind}:${entry.id}`}>
            {single && (
              <p className="mb-1.5 rounded-md bg-amber-50 px-2 py-1 text-[10px] text-amber-800 dark:bg-amber-950 dark:text-amber-300">
                ⚠ <strong>{entry.name}</strong> 是<strong>单窗口</strong>结果 —— 不能当稳健性结论。
              </p>
            )}
            <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-baseline gap-2">
                <span className="text-sm font-medium">{entry.name}</span>
                <span className="font-mono text-[10px] text-slate-400">{entry.id}</span>
                <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                  {entry.kind}
                </span>
              </div>
              <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
                <Card label="年化收益" value={fmt(entry.metrics.annualized_return)} />
                <Card
                  label="最差年化"
                  value={single ? "—" : fmt(entry.worst.annualized_return)}
                  hint={single ? "单窗口无此项" : undefined}
                />
                <Card label="IR" value={fmt(entry.metrics.information_ratio, 2, false)} />
                <Card label="最大回撤" value={fmt(entry.metrics.max_drawdown)} />
                <Card label="日均换手" value={fmt(entry.metrics.avg_turnover)} />
                <Card
                  label="胜率"
                  value={single ? "—" : fmt(entry.win_rate, 1)}
                  hint={single ? "单窗口无此项" : undefined}
                />
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}
