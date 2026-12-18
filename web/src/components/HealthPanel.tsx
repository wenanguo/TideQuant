"use client";

import { useCallback, useEffect, useState } from "react";
import { getHealth } from "@/lib/api";
import type { HealthCheck, HealthResponse } from "@/lib/types";

/** 从体检 detail 里抠出可用内存的 GB 数（形如「4.11 GB 可用」）。 */
function parseMemoryGb(detail: string): number | null {
  const match = detail.match(/([\d.]+)\s*GB/);
  return match ? Number(match[1]) : null;
}

export function HealthPanel({ onRefresh }: { onRefresh?: () => void }) {
  const [data, setData] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setData(await getHealth());
      setError(null);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    }
  }, []);

  useEffect(() => {
    // setState 放在 promise 回调里（而不是 effect 体内同步调用）——
    // 否则会触发级联渲染
    let cancelled = false;
    getHealth()
      .then((response) => {
        if (cancelled) return;
        setData(response);
        setError(null);
      })
      .catch((exc: unknown) => {
        if (cancelled) return;
        setError(exc instanceof Error ? exc.message : String(exc));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const memory = data?.checks.find((item) => item.name.includes("内存"));
  const memoryGb = memory ? parseMemoryGb(memory.detail) : null;
  const memoryLow = memoryGb !== null && memoryGb < 2;

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-200">环境体检</h2>
        <button
          onClick={() => {
            void load();
            onRefresh?.();
          }}
          className="rounded-md border border-slate-300 px-2 py-1 text-xs hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
        >
          刷新
        </button>
      </div>

      {error && (
        <p className="mt-3 rounded-md bg-red-50 px-3 py-2 text-xs text-red-700 dark:bg-red-950 dark:text-red-300">
          连不上后端：{error}
        </p>
      )}

      {data && !data.ok && (
        <p className="mt-3 rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:bg-amber-950 dark:text-amber-300">
          有检查项未通过 —— 先修好再跑实验，否则后面所有数字都会是错的。
        </p>
      )}

      {memoryLow && (
        <p className="mt-3 rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:bg-amber-950 dark:text-amber-300">
          ⚠ 可用内存只有 {memoryGb} GB —— qlib 算特征时会 OOM，把 <code>data.kernels</code> 调小。
        </p>
      )}

      <ul className="mt-3 space-y-1">
        {(data?.checks ?? []).map((check: HealthCheck) => (
          <li key={check.name} className="flex items-start gap-2 text-xs">
            <span className={check.ok ? "text-emerald-600" : "text-red-600"}>{check.ok ? "✓" : "✗"}</span>
            <span className="font-medium">{check.name}</span>
            <span className="truncate text-slate-500">{check.detail}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
