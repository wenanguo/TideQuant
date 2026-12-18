"use client";

import type { ExperimentEntry } from "@/lib/types";

function fmt(value: number | null | undefined, digits = 2, percent = true): string {
  if (value === null || value === undefined) return "—";
  if (percent) return `${(value * 100).toFixed(digits)}%`;
  return value.toFixed(digits);
}

const MULTIPLIERS = [0, 0.5, 1, 2, 3];

/** 并排对比表：行=指标，列=勾选的实验；每列头部必须显示数据集与范围。 */
export function ComparePanel({ entries }: { entries: ExperimentEntry[] }) {
  if (entries.length === 0) {
    return (
      <p className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        勾选实验后这里出现并排对比。
      </p>
    );
  }

  const rows: Array<[string, (entry: ExperimentEntry) => string]> = [
    ["类型", (entry) => entry.kind],
    ["范围", (entry) => (entry.scope === "single" ? "单窗口" : "多窗口×多seed")],
    ["年化收益（净）", (entry) => fmt(entry.metrics.annualized_return)],
    ["年化收益（毛）", (entry) => fmt(entry.metrics.gross_annualized_return)],
    ["IR", (entry) => fmt(entry.metrics.information_ratio, 2, false)],
    ["最大回撤", (entry) => fmt(entry.metrics.max_drawdown)],
    ["超额年化", (entry) => fmt(entry.metrics.excess_annualized_return)],
    ["日均换手", (entry) => fmt(entry.metrics.avg_turnover)],
    ["最差年化", (entry) => fmt(entry.worst.annualized_return)],
    ["胜率", (entry) => fmt(entry.win_rate, 1)],
  ];

  return (
    <div className="space-y-4">
      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-left dark:border-slate-800">
              <th className="px-2 py-2 text-slate-500">指标</th>
              {entries.map((entry) => (
                <th key={`${entry.kind}:${entry.id}`} className="px-2 py-2 align-top">
                  <div className="font-medium">{entry.name}</div>
                  <div className="font-mono text-[10px] font-normal text-slate-400">{entry.id}</div>
                  {/* ⚠ 数据集与范围必须显式 —— 防止拿错数据集 / 把单窗口当结论 */}
                  <div className="mt-0.5 text-[10px] font-normal text-slate-500">
                    {entry.provider_uri ?? "未标注数据集"}
                  </div>
                  <div className="text-[10px] font-normal">
                    {entry.scope === "single" ? (
                      <span className="rounded bg-amber-100 px-1 py-0.5 text-amber-800 dark:bg-amber-950 dark:text-amber-300">
                        单窗口
                      </span>
                    ) : (
                      <span className="rounded bg-emerald-100 px-1 py-0.5 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300">
                        多窗口
                      </span>
                    )}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, getter]) => (
              <tr key={label} className="border-b border-slate-100 last:border-0 dark:border-slate-800/60">
                <td className="px-2 py-1.5 text-slate-500">{label}</td>
                {entries.map((entry) => (
                  <td key={`${entry.kind}:${entry.id}`} className="px-2 py-1.5 text-right">
                    {getter(entry)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* 成本敏感度：结论必须和它对成本假设的依赖一起读 */}
      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <table className="w-full text-xs">
          <caption className="px-2 py-2 text-left text-[11px] text-slate-500">
            成本敏感度（0× = 零成本，1× = 当前假设）—— 年化收益随成本假设的变化
          </caption>
          <thead>
            <tr className="border-b border-slate-200 text-left text-slate-500 dark:border-slate-800">
              <th className="px-2 py-2">成本假设</th>
              {entries.map((entry) => (
                <th key={`${entry.kind}:${entry.id}`} className="px-2 py-2 text-right font-normal">
                  {entry.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {MULTIPLIERS.map((multiplier) => (
              <tr key={multiplier} className="border-b border-slate-100 last:border-0 dark:border-slate-800/60">
                <td className="px-2 py-1.5 text-slate-500">{multiplier}×</td>
                {entries.map((entry) => {
                  const row = entry.cost_sensitivity?.find(
                    (item) => Math.abs(item.multiplier - multiplier) < 1e-9,
                  );
                  return (
                    <td key={`${entry.kind}:${entry.id}`} className="px-2 py-1.5 text-right">
                      {entry.cost_sensitivity === null
                        ? "无数据"
                        : fmt(row?.annualized_return ?? null)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        {entries.some((entry) => entry.cost_sensitivity === null) && (
          <p className="px-2 py-2 text-[10px] text-slate-400">
            「无数据」= 该实验没有成本敏感度字段（robust / sweep / nested 本身不产出；run 早于该功能的也没有）
            —— <strong>不是 0</strong>。
          </p>
        )}
      </div>
    </div>
  );
}
