import type { NextConfig } from "next";

const BACKEND = process.env.TIDEQUANT_BACKEND ?? "http://127.0.0.1:8000";

const config: NextConfig = {
  // 静态导出：生产环境由 FastAPI 直接托管 web/out（一个命令起完整界面）
  output: "export",
  // 开发时把 /api 代理到后端，前端代码里一律用相对路径 /api/...
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${BACKEND}/api/:path*` }];
  },
};

export default config;
