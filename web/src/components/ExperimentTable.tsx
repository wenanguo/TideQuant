"use client";

import type { ExperimentEntry, MetricValue } from "@/lib/types";

const MAX_SELECTED = 4;

/** 缺失值显示「—」—— 绝不当成 0 用。 */
function fmt(value: MetricValue, digits = 2, percent = true): string {
  if (value === null || value === undefined) return "—";
  if (percent) return `${(value * 100).toFixed(digits)}%`;
  return value.toFixed(digits);
}

function fmtNum(value: MetricValue, digits = 2): string {
  if (value === null || value === undefined) return "—";
  return value.toFixed(digits);
}

export function ExperimentTable({
  entries,
  selected,
  onToggle,
}: {
  entries: ExperimentEntry[];
  selected: string[];
  onToggle: (id: string) => void;
}) {
  if (entries.length === 0) {
    return (
      <p className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        没有符合条件的实验。
      </p>
    );
  }

  const atLimit = selected.length >= MAX_SELECTED;

  return (
    <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      <table className="w-full text-xs">
        <thead>
          <tr className="border-b border-slate-200 text-left text-slate-500 dark:border-slate-800">
            <th className="w-8 px-2 py-2" />
            <th className="px-2 py-2">实验</th>
            <th className="px-2 py-2">类型</th>
            <th className="px-2 py-2">范围</th>
            <th className="px-2 py-2">数据集</th>
            <th className="px-2 py-2 text-right">年化</th>
            <th className="px-2 py-2 text-right">最差年化</th>
            <th className="px-2 py-2 text-right">IR</th>
            <th className="px-2 py-2 text-right">回撤</th>
            <th className="px-2 py-2 text-right">换手</th>
            <th className="px-2 py-2 text-right">胜率</th>
          </tr>
        </thead>
        <tbody>
          {entries.map((entry) => {
            const checked = selected.includes(entry.id);
            const disabled = !checked && atLimit;
            return (
              <tr
                key={`${entry.kind}:${entry.id}`}
                className="border-b border-slate-100 last:border-0 hover:bg-slate-50 dark:border-slate-800/60 dark:hover:bg-slate-800/40"
              >
                <td className="px-2 py-1.5">
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={disabled}
                    onChange={() => onToggle(entry.id)}
                    title={disabled ? `最多同时对比 ${MAX_SELECTED} 个` : undefined}
                  />
                </td>
                <td className="px-2 py-1.5">
                  <div className="font-medium">{entry.name}</div>
                  <div className="text-[10px] text-slate-400">{entry.id}</div>
                </td>
                <td className="px-2 py-1.5 text-slate-600 dark:text-slate-300">{entry.kind}</td>
                <td className="px-2 py-1.5">
                  {entry.scope === "single" ? (
                    <span
                      title="单窗口结果，不能当稳健性结论"
                      className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] text-amber-800 dark:bg-amber-950 dark:text-amber-300"
                    >
                      单窗口
                    </span>
                  ) : (
                    <span className="rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300">
                      多窗口
                    </span>
                  )}
                </td>
                <td
                  className="max-w-[16rem] truncate px-2 py-1.5 font-mono text-[10px] text-slate-500"
                  title={entry.provider_uri ?? "未标注"}
                >
                  {entry.provider_uri ?? "—"}
                </td>
                <td className="px-2 py-1.5 text-right">{fmt(entry.metrics.annualized_return)}</td>
                <td className="px-2 py-1.5 text-right">
                  {entry.scope === "multi-window" ? fmt(entry.worst.annualized_return) : "—"}
                </td>
                <td className="px-2 py-1.5 text-right">{fmtNum(entry.metrics.information_ratio)}</td>
                <td className="px-2 py-1.5 text-right">{fmt(entry.metrics.max_drawdown)}</td>
                <td className="px-2 py-1.5 text-right">{fmt(entry.metrics.avg_turnover)}</td>
                <td className="px-2 py-1.5 text-right">
                  {entry.scope === "multi-window" ? fmt(entry.win_rate, 1) : "—"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
