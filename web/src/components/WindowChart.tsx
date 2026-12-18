"use client";

import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getSeries } from "@/lib/api";
import type { ExperimentEntry } from "@/lib/types";

interface WindowPoint {
  window_index: number;
  seed: number;
  annualized_return: number | null;
}

/** 各窗口年化柱状图：只有 robust 有。 */
export function WindowChart({ entries }: { entries: ExperimentEntry[] }) {
  const robusts = entries.filter((entry) => entry.kind === "robust");
  const [series, setSeries] = useState<Record<string, WindowPoint[]>>({});

  useEffect(() => {
    let cancelled = false;
    // 依赖 entries（稳定引用），在 effect 内部自己过滤
    const targets = entries.filter((entry) => entry.kind === "robust");
    for (const entry of targets) {
      getSeries(entry.kind, entry.id)
        .then((payload) => {
          if (cancelled) return;
          setSeries((prev) => ({ ...prev, [entry.id]: payload.points as unknown as WindowPoint[] }));
        })
        .catch(() => {
          // 拿不到就不画
        });
    }
    return () => {
      cancelled = true;
    };
  }, [entries]);

  if (robusts.length === 0) {
    return <Empty text="各窗口年化只有多窗口实验（robust）有。" />;
  }

  const windows = Array.from(
    new Set(Object.values(series).flatMap((points) => points.map((point) => point.window_index))),
  ).sort((a, b) => Number(a) - Number(b));

  const merged = windows.map((window) => {
    const row: Record<string, number | string | null> = { window: `W${window}` };
    for (const entry of robusts) {
      const hits = (series[entry.id] ?? []).filter((point) => point.window_index === window);
      const values = hits
        .map((point) => point.annualized_return)
        .filter((value): value is number => typeof value === "number");
      row[entry.id] = values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
    }
    return row;
  });

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
      <h3 className="text-xs font-semibold text-slate-700 dark:text-slate-200">
        各窗口年化收益（同窗口多 seed 取均值）
      </h3>
      <div className="mt-2 h-64">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={merged}>
            <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
            <XAxis dataKey="window" tick={{ fontSize: 10 }} />
            <YAxis tick={{ fontSize: 10 }} tickFormatter={(value: number) => `${(value * 100).toFixed(0)}%`} />
            <Tooltip
              contentStyle={{ fontSize: 11 }}
              formatter={(value) => `${(Number(value) * 100).toFixed(2)}%`}
            />
            {robusts.map((entry) => (
              <Bar key={entry.id} dataKey={entry.id} name={entry.name} fill="#0ea5e9" fillOpacity={0.75} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return (
    <p className="rounded-lg border border-slate-200 p-4 text-xs text-slate-500 dark:border-slate-800">
      {text}
    </p>
  );
}
