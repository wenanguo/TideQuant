import type { NextConfig } from "next";

const BACKEND = process.env.TIDEQUANT_BACKEND ?? "http://127.0.0.1:8000";

// ⚠ `output: "export"`（静态导出）会**禁用 rewrites** —— 连 dev 模式也一样，
//   于是前端的 /api 相对路径会打到 Next 自己身上、拿到 HTML 而不是 JSON。
//   ⇒ dev 下用 rewrites 把 /api 代理到后端；生产下前端由 FastAPI 同源托管，
//   /api 相对路径本来就命中后端，不需要代理。
const isDev = process.env.NODE_ENV !== "production";

const config: NextConfig = {
  // 开发时用 127.0.0.1 访问会被 Next 拦下跨源资源（/_next/hmr 等）
  allowedDevOrigins: ["127.0.0.1", "localhost"],
  output: isDev ? undefined : "export",
  ...(isDev
    ? {
        async rewrites() {
          return [{ source: "/api/:path*", destination: `${BACKEND}/api/:path*` }];
        },
      }
    : {}),
};

export default config;
