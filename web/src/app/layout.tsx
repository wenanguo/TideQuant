import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TideQuant",
  description: "基于 qlib 的量化研究框架 —— 操作台与看板",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body className="min-h-screen">{children}</body>
    </html>
  );
}
