"use client";

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ExperimentEntry } from "@/lib/types";

const COLORS = ["#0ea5e9", "#f97316", "#22c55e", "#a855f7"];

/** 成本敏感度折线：横轴是成本倍数，纵轴是年化收益。 */
export function CostChart({ entries }: { entries: ExperimentEntry[] }) {
  const withCost = entries.filter((entry) => entry.cost_sensitivity !== null);

  if (withCost.length === 0) {
    return (
      <p className="rounded-lg border border-slate-200 p-4 text-xs text-slate-500 dark:border-slate-800">
        这些实验没有成本敏感度数据（robust / sweep / nested 不产出；run 早于该功能的也没有）—— 不是 0。
      </p>
    );
  }

  const multipliers = Array.from(
    new Set(withCost.flatMap((entry) => (entry.cost_sensitivity ?? []).map((row) => row.multiplier))),
  ).sort((a, b) => a - b);

  const merged = multipliers.map((multiplier) => {
    const row: Record<string, number | string | null> = { multiplier };
    for (const entry of withCost) {
      const hit = (entry.cost_sensitivity ?? []).find(
        (item) => Math.abs(item.multiplier - multiplier) < 1e-9,
      );
      row[entry.id] = typeof hit?.annualized_return === "number" ? hit.annualized_return : null;
    }
    return row;
  });

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
      <h3 className="text-xs font-semibold text-slate-700 dark:text-slate-200">
        成本敏感度（0× = 零成本，1× = 当前假设）
      </h3>
      <div className="mt-2 h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={merged}>
            <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
            <XAxis
              dataKey="multiplier"
              tick={{ fontSize: 10 }}
              tickFormatter={(value: number) => `${value}×`}
            />
            <YAxis tick={{ fontSize: 10 }} tickFormatter={(value: number) => `${(value * 100).toFixed(0)}%`} />
            <Tooltip
              contentStyle={{ fontSize: 11 }}
              formatter={(value) => `${(Number(value) * 100).toFixed(2)}%`}
              labelFormatter={(label) => `成本 ${label}×`}
            />
            <Legend wrapperStyle={{ fontSize: 10 }} />
            {withCost.map((entry, index) => (
              <Line
                key={entry.id}
                type="monotone"
                dataKey={entry.id}
                name={entry.name}
                stroke={COLORS[index % COLORS.length]}
                strokeWidth={1.6}
                dot
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
