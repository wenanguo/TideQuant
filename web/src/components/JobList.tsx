"use client";

import { useState } from "react";
import { cancelJob } from "@/lib/api";
import type { Job } from "@/lib/types";
import { JobLog, jobStatusClass, jobStatusLabel } from "./JobLog";

/** 报告的可访问路径：后端把 runs/ 挂在 /reports 下。 */
function reportHref(job: Job): string | null {
  const id = job.artifact_id;
  if (!id) return null;
  switch (job.kind) {
    case "run":
      return `/reports/${id}/report.html`;
    case "robust":
      return `/reports/robust/${id}/robust.html`;
    case "sweep":
      return `/reports/sweeps/${id}/sweep.html`;
    case "nested":
      return `/reports/nested/${id}/nested.html`;
    default:
      return null;
  }
}

export function JobList({ jobs, onChanged }: { jobs: Job[]; onChanged?: () => void }) {
  const [expanded, setExpanded] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const cancel = async (id: string) => {
    setBusy(id);
    try {
      await cancelJob(id);
      onChanged?.();
    } finally {
      setBusy(null);
    }
  };

  if (jobs.length === 0) {
    return (
      <section className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        还没有任务。在上面新建一个。
      </section>
    );
  }

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-200">
        任务队列
        <span className="ml-2 font-normal text-slate-400">（串行 · 同一时刻只跑一个）</span>
      </h2>

      <ul className="mt-3 space-y-2">
        {jobs.map((job) => {
          const href = reportHref(job);
          const active = expanded === job.id;
          return (
            <li
              key={job.id}
              className="rounded-lg border border-slate-200 p-2 text-xs dark:border-slate-800"
            >
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] ${jobStatusClass(job.status)}`}
                >
                  {jobStatusLabel(job.status)}
                </span>
                <span className="font-medium">{job.kind}</span>
                <span className="truncate text-slate-500">{job.config}</span>
                {job.artifact_id && (
                  <span className="truncate font-mono text-[10px] text-slate-400">
                    {job.artifact_id}
                  </span>
                )}
                {job.exit_code !== null && job.exit_code !== 0 && (
                  <span className="text-red-600">exit={job.exit_code}</span>
                )}

                <span className="ml-auto flex gap-2">
                  {(job.status === "queued" || job.status === "running") && (
                    <button
                      onClick={() => void cancel(job.id)}
                      disabled={busy === job.id}
                      className="rounded border border-slate-300 px-1.5 py-0.5 hover:bg-slate-100 disabled:opacity-40 dark:border-slate-700 dark:hover:bg-slate-800"
                    >
                      取消
                    </button>
                  )}
                  {href && (
                    <a
                      href={href}
                      target="_blank"
                      rel="noreferrer"
                      className="rounded border border-slate-300 px-1.5 py-0.5 hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                    >
                      看报告
                    </a>
                  )}
                  <button
                    onClick={() => setExpanded(active ? null : job.id)}
                    className="rounded border border-slate-300 px-1.5 py-0.5 hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    {active ? "收起日志" : "日志"}
                  </button>
                </span>
              </div>

              {job.note && (
                <p className="mt-1 text-[10px] text-orange-600 dark:text-orange-400">{job.note}</p>
              )}

              {active && <JobLog key={job.id} jobId={job.id} />}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
