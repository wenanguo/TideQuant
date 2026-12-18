"use client";

import { useMemo } from "react";
import type { ExperimentEntry } from "@/lib/types";

export interface FilterState {
  kind: string;
  provider_uri: string;
  universe: string;
  sort_by: string;
}

export const EMPTY_FILTERS: FilterState = {
  kind: "",
  provider_uri: "",
  universe: "",
  sort_by: "created_at",
};

const KIND_LABEL: Record<string, string> = {
  run: "单次运行",
  robust: "多窗口×多seed",
  sweep: "参数扫描",
  nested: "嵌套选参",
};

export function Filters({
  value,
  entries,
  onChange,
}: {
  value: FilterState;
  entries: ExperimentEntry[];
  onChange: (next: FilterState) => void;
}) {
  // 数据集选项来自实际数据，但**必须显示完整路径** ——
  // 缩写会造成「拿错数据集」这个已经踩过的坑。
  const providers = useMemo(
    () => Array.from(new Set(entries.map((item) => item.provider_uri ?? "（未标注）"))).sort(),
    [entries],
  );
  const universes = useMemo(
    () => Array.from(new Set(entries.map((item) => item.universe ?? "（未标注）"))).sort(),
    [entries],
  );

  const select = (key: keyof FilterState) => (event: React.ChangeEvent<HTMLSelectElement>) =>
    onChange({ ...value, [key]: event.target.value });

  return (
    <div className="flex flex-wrap items-center gap-3 text-xs">
      <label className="flex items-center gap-1">
        <span className="text-slate-500">类型</span>
        <select
          value={value.kind}
          onChange={select("kind")}
          className="rounded-md border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-950"
        >
          <option value="">全部</option>
          {Object.entries(KIND_LABEL).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </select>
      </label>

      <label className="flex items-center gap-1">
        <span className="text-slate-500">数据集</span>
        <select
          value={value.provider_uri}
          onChange={select("provider_uri")}
          className="max-w-[22rem] rounded-md border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-950"
        >
          <option value="">全部</option>
          {providers.map((item) => (
            <option key={item} value={item}>
              {item}
            </option>
          ))}
        </select>
      </label>

      <label className="flex items-center gap-1">
        <span className="text-slate-500">股票池</span>
        <select
          value={value.universe}
          onChange={select("universe")}
          className="rounded-md border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-950"
        >
          <option value="">全部</option>
          {universes.map((item) => (
            <option key={item} value={item}>
              {item}
            </option>
          ))}
        </select>
      </label>

      <label className="flex items-center gap-1">
        <span className="text-slate-500">排序</span>
        <select
          value={value.sort_by}
          onChange={select("sort_by")}
          className="rounded-md border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-950"
        >
          <option value="created_at">创建时间</option>
          <option value="annualized_return">年化收益</option>
          <option value="information_ratio">IR</option>
          <option value="max_drawdown">最大回撤</option>
          <option value="avg_turnover">换手率</option>
        </select>
      </label>

      <span className="text-slate-400">{entries.length} 个实验</span>
    </div>
  );
}
