"use client";

import { useCallback, useEffect, useState } from "react";
import { getConfigs, postJob } from "@/lib/api";
import type { ConfigInfo, JobKind } from "@/lib/types";

const KINDS: Array<{ value: JobKind; label: string }> = [
  { value: "run", label: "run（一次实验）" },
  { value: "robust", label: "robust（多窗口×多seed）" },
  { value: "sweep", label: "sweep（参数扫描）" },
  { value: "nested", label: "nested（嵌套选参）" },
  { value: "decay", label: "decay（IC 衰减）" },
];

export function NewJobForm({ onSubmitted }: { onSubmitted?: () => void }) {
  const [configs, setConfigs] = useState<ConfigInfo[]>([]);
  const [kind, setKind] = useState<JobKind>("run");
  const [config, setConfig] = useState("");
  const [overrides, setOverrides] = useState<string[]>([""]);
  const [tag, setTag] = useState("");
  const [seeds, setSeeds] = useState("");
  const [includeTest, setIncludeTest] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ok, setOk] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getConfigs()
      .then((list) => {
        if (cancelled) return;
        setConfigs(list);
        // 默认选推荐配置（存在的话）
        const preferred = list.find((item) => item.name === "baseline_lightgbm.yaml") ?? list[0];
        if (preferred) setConfig(preferred.path);
      })
      .catch((exc: unknown) => {
        if (cancelled) return;
        setError(exc instanceof Error ? exc.message : String(exc));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const submit = useCallback(async () => {
    setBusy(true);
    setError(null);
    setOk(null);
    const flags: Record<string, string | boolean> = {};
    if (kind === "run" && tag.trim()) flags.tag = tag.trim();
    if (kind === "robust" && seeds.trim()) flags.seeds = seeds.trim();
    if (kind === "sweep" && includeTest) flags.include_test = true;
    try {
      const job = await postJob({
        kind,
        config,
        overrides: overrides.map((item) => item.trim()).filter(Boolean),
        flags,
      });
      setOk(`已入队：${job.id}`);
      onSubmitted?.();
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setBusy(false);
    }
  }, [kind, config, overrides, tag, seeds, includeTest, onSubmitted]);

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-200">新建任务</h2>

      <div className="mt-3 space-y-3 text-xs">
        <label className="block">
          <span className="text-slate-500">类型</span>
          <div className="mt-1 flex flex-wrap gap-3">
            {KINDS.map((item) => (
              <label key={item.value} className="flex items-center gap-1">
                <input
                  type="radio"
                  name="kind"
                  checked={kind === item.value}
                  onChange={() => setKind(item.value)}
                />
                {item.label}
              </label>
            ))}
          </div>
        </label>

        <label className="block">
          <span className="text-slate-500">配置</span>
          <select
            value={config}
            onChange={(event) => setConfig(event.target.value)}
            className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-950"
          >
            {configs.map((item) => (
              <option key={item.path} value={item.path}>
                {item.path}
                {item.provider_uri ? ` — ${item.provider_uri}` : ""}
              </option>
            ))}
          </select>
        </label>

        <div>
          <span className="text-slate-500">覆盖参数（可留空）</span>
          {overrides.map((value, index) => (
            <div key={index} className="mt-1 flex gap-2">
              <input
                value={value}
                onChange={(event) =>
                  setOverrides((prev) => prev.map((item, i) => (i === index ? event.target.value : item)))
                }
                placeholder="strategy.kwargs.topk=30"
                className="flex-1 rounded-md border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-950"
              />
              {overrides.length > 1 && (
                <button
                  onClick={() => setOverrides((prev) => prev.filter((_, i) => i !== index))}
                  className="rounded-md border border-slate-300 px-2 dark:border-slate-700"
                >
                  −
                </button>
              )}
            </div>
          ))}
          <button
            onClick={() => setOverrides((prev) => [...prev, ""])}
            className="mt-1 rounded-md border border-slate-300 px-2 py-1 dark:border-slate-700"
          >
            + 添加一条
          </button>
        </div>

        {kind === "run" && (
          <label className="block">
            <span className="text-slate-500">标签（可选）</span>
            <input
              value={tag}
              onChange={(event) => setTag(event.target.value)}
              placeholder="mytag"
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-950"
            />
          </label>
        )}

        {kind === "robust" && (
          <label className="block">
            <span className="text-slate-500">seeds（可选，逗号分隔）</span>
            <input
              value={seeds}
              onChange={(event) => setSeeds(event.target.value)}
              placeholder="42,7,2024"
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1 dark:border-slate-700 dark:bg-slate-950"
            />
          </label>
        )}

        {kind === "sweep" && (
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={includeTest}
              onChange={(event) => setIncludeTest(event.target.checked)}
            />
            <span className="text-slate-500">
              包含 test 段（⚠ 结果不可作为样本外结论）
            </span>
          </label>
        )}

        <button
          onClick={() => void submit()}
          disabled={busy || !config}
          className="rounded-md bg-slate-900 px-3 py-1.5 font-medium text-white disabled:opacity-40 dark:bg-slate-100 dark:text-slate-900"
        >
          {busy ? "提交中…" : "▶ 启动"}
        </button>

        {error && (
          <p className="rounded-md bg-red-50 px-3 py-2 text-red-700 dark:bg-red-950 dark:text-red-300">
            {error}
          </p>
        )}
        {ok && (
          <p className="rounded-md bg-emerald-50 px-3 py-2 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300">
            {ok}
          </p>
        )}
        <p className="text-slate-400">
          ⚠ 任务是<strong className="text-slate-600 dark:text-slate-300">串行</strong>执行的（同一时刻只跑一个）
          —— 本机只有约 3 GB 可用内存。
        </p>
      </div>
    </section>
  );
}
