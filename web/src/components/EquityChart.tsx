"use client";

import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getSeries } from "@/lib/api";
import type { ExperimentEntry } from "@/lib/types";

const COLORS = ["#0ea5e9", "#f97316", "#22c55e", "#a855f7"];

function Empty({ text }: { text: string }) {
  return (
    <p className="rounded-lg border border-slate-200 p-4 text-xs text-slate-500 dark:border-slate-800">
      {text}
    </p>
  );
}

/** 净值曲线：只有 run 有日频序列。 */
export function EquityChart({ entries }: { entries: ExperimentEntry[] }) {
  const runs = entries.filter((entry) => entry.kind === "run");
  const [series, setSeries] = useState<Record<string, Array<{ date: string; value: number }>>>({});

  useEffect(() => {
    let cancelled = false;
    // 依赖 entries（稳定引用），在 effect 内部自己过滤
    const targets = entries.filter((entry) => entry.kind === "run");
    for (const entry of targets) {
      getSeries(entry.kind, entry.id)
        .then((payload) => {
          if (cancelled) return;
          setSeries((prev) => ({ ...prev, [entry.id]: payload.points as Array<{ date: string; value: number }> }));
        })
        .catch(() => {
          // 拿不到就不画这条线
        });
    }
    return () => {
      cancelled = true;
    };
  }, [entries]);

  if (runs.length === 0) {
    return <Empty text="净值曲线只有单次运行（run）有 —— 多窗口实验没有日频序列。" />;
  }

  // 把多个 run 的净值按日期合并到一张表
  const dates = Array.from(
    new Set(Object.values(series).flatMap((points) => points.map((point) => point.date))),
  ).sort();
  const merged = dates.map((date) => {
    const row: Record<string, string | number> = { date };
    for (const entry of runs) {
      const hit = (series[entry.id] ?? []).find((point) => point.date === date);
      if (hit) row[entry.id] = hit.value;
    }
    return row;
  });

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
      <h3 className="text-xs font-semibold text-slate-700 dark:text-slate-200">净值曲线（累计净值）</h3>
      <div className="mt-2 h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={merged}>
            <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
            <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={40} />
            <YAxis tick={{ fontSize: 10 }} domain={["auto", "auto"]} />
            <Tooltip
              contentStyle={{ fontSize: 11 }}
              formatter={(value) => Number(value).toFixed(3)}
            />
            {runs.map((entry, index) => (
              <Line
                key={entry.id}
                type="monotone"
                dataKey={entry.id}
                name={entry.name}
                stroke={COLORS[index % COLORS.length]}
                strokeWidth={1.6}
                dot={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
