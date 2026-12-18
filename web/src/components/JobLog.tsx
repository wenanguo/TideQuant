"use client";

import { useEffect, useRef, useState } from "react";
import { getJobLog } from "@/lib/api";
import type { Job } from "@/lib/types";

/** 日志轮询：每 1.5 秒拉一次增量；eof 后停止。 */
export function JobLog({ jobId }: { jobId: string }) {
  const [text, setText] = useState("");
  const [eof, setEof] = useState(false);
  const offset = useRef(0);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const stick = useRef(true);

  useEffect(() => {
    // ⚠ 重置状态（text/offset/eof）**不在 effect 体内**做 —— 改由父组件用
    //   ``key={job.id}`` 重新挂载组件来实现（React 惯用法，也避免级联渲染）。
    let cancelled = false;
    const timerRef = { id: 0 };

    const tick = async () => {
      try {
        const chunk = await getJobLog(jobId, offset.current);
        if (cancelled) return;
        if (chunk.text) {
          offset.current = chunk.next_offset;
          setText((prev) => prev + chunk.text);
        }
        if (chunk.eof) {
          setEof(true);
          return;
        }
      } catch {
        // 后端不可用时下一轮再试
      }
      timerRef.id = window.setTimeout(() => void tick(), 1500);
    };

    timerRef.id = window.setTimeout(() => void tick(), 300);
    return () => {
      cancelled = true;
      window.clearTimeout(timerRef.id);
    };
  }, [jobId]);

  // 自动滚到底（仅当用户没有手动往上滚）
  useEffect(() => {
    const box = boxRef.current;
    if (box && stick.current) box.scrollTop = box.scrollHeight;
  }, [text]);

  return (
    <div className="mt-2">
      <div
        ref={boxRef}
        onScroll={(event) => {
          const box = event.currentTarget;
          stick.current = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
        }}
        className="max-h-64 overflow-auto rounded-md bg-slate-950 p-2 font-mono text-[11px] leading-5 text-slate-200"
      >
        {text ? text : <span className="text-slate-500">（还没有输出）</span>}
      </div>
      <p className="mt-1 text-[10px] text-slate-400">
        {eof ? "任务已结束" : "实时输出中…"}（后端已按 UTF-8 落盘，乱码字符会被替换）
      </p>
    </div>
  );
}

export function jobStatusLabel(status: Job["status"]): string {
  switch (status) {
    case "queued":
      return "排队中";
    case "running":
      return "运行中";
    case "succeeded":
      return "完成";
    case "failed":
      return "失败";
    case "cancelled":
      return "已取消";
    case "interrupted":
      return "已中断";
    default:
      return status;
  }
}

export function jobStatusClass(status: Job["status"]): string {
  switch (status) {
    case "succeeded":
      return "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300";
    case "running":
      return "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300";
    case "failed":
      return "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300";
    case "cancelled":
      return "bg-orange-100 text-orange-800 dark:bg-orange-950 dark:text-orange-300";
    case "interrupted":
      return "bg-purple-100 text-purple-800 dark:bg-purple-950 dark:text-purple-300";
    default:
      return "bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300";
  }
}
