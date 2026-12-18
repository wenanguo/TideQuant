"use client";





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
  facets,
  count,
  onChange,
}: {
  value: FilterState;
  /** 下拉选项来自**未筛选**的全量数据 —— 否则选中一项后其他项就消失了，改不回去。 */
  facets: { providers: string[]; universes: string[] };
  count: number;
  onChange: (next: FilterState) => void;
}) {
  const providers = facets.providers;
  const universes = facets.universes;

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

      <span className="text-slate-400">{count} 个实验</span>
    </div>
  );
}
