# TideQuant Web 界面设计

> 日期：2026-12-16
> 状态：待批准

---

## 1. 意图与背景

**要解决的问题**：这套研究流程目前只能手敲命令 —— 跑一次实验、跑稳健性检验、再手动复制 `run_id` 去跑分层/归因/成本敏感度，看结果要翻 `runs/` 目录里的 HTML。流程是通的，但**每一步都要人当胶水**。

**已有资产**（这决定了工作量）：

- `runs/index.jsonl` —— 每次运行的完整 summary（指标 + 配置 + 数据集）
- `runs/robust/*/summary.json` —— 含 `rows`（每窗口×seed 指标）、`stats`、`win_rate_*`、`variation`
- 各类型产物目录：`runs/`（单次）、`runs/robust/`（22 个）、`runs/sweeps/`、`runs/nested/`
- 每个产物目录里已有**自包含的 HTML 报告**（`report.html` / `robust.html` / `sweep.html` / `nested.html`）

**环境事实**：

- Node v26.13 / npm 12.2，registry 是 npmmirror 镜像，连通正常
- FastAPI 0.165 / uvicorn 0.55 / starlette 1.10 / pydantic 2.14 **已装且能跑**（`TestClient` 冒烟通过）
- ⚠ **但 fastapi/uvicorn 是 mlflow 的可选 extra（`gateway`/`genai`），不是硬依赖** —— 一次干净的 `uv sync` 可能就没了 ⇒ **必须显式声明**
- 本机约 3 GB 可用内存 ⇒ 并发跑任务会崩

---

## 2. 目标 / 非目标 / 反目标

### 目标

1. **操作台**：不敲命令就能发起**单步**任务（run / robust / sweep / nested / decay），实时看进度与日志，跑完一键跳到分析结果
2. **看板**：把散在 `runs/` 里的实验聚合成一页，跨实验对比关键指标，**显式标注数据集与实验类型**
3. **复用**：后端直接调现有 CLI/函数，不重写研究逻辑；已有 HTML 报告直接内嵌或跳转
4. **内存安全**：任务串行排队，同一时刻只跑一个

### 非目标

- ❌ **流水线编排**（一键跑「体检→run→分析→robust」整条链）—— 本期只做单步任务
- ❌ 用户体系 / 登录 / 权限（本地工具，绑 `127.0.0.1`）
- ❌ 重做图表引擎（已有报告的图不重画；看板只画必要的对比图）
- ❌ 参数网格的可视化编辑器（只支持 `--override` 文本输入）
- ❌ 实盘 / 交易 / 组合管理
- ❌ 在界面里改配置 YAML（配置仍是唯一来源，界面只读 + 覆盖）

### 反目标（做了就算失败，即使技术上能跑）

- ⚠ **不能让人把单窗口数字当结论** ⇒ 看板每一行必须标注「单窗口」vs「多窗口×多seed」+ `provider_uri`
- ⚠ **不能隐藏成本假设** ⇒ 收益数字旁必须能直接看到成本敏感度（0×/1×/3×）
- ⚠ **不能让人拿错数据集** ⇒ 数据集必须是筛选维度且在表里显式可见（这是踩过的坑：曾把同一 run 挂在两个数据集标签下对比）

---

## 3. 方案选择

| 方案 | 做法 | 取舍 | 结论 |
|---|---|---|---|
| A | Flask + Jinja2 服务端渲染 | 零新依赖、代码量小；但页面有刷新感 | 未选 |
| **B** | **FastAPI + Next.js SPA** | 前后端分离、交互体验好；引入 Node 构建链 | **✅ 已选** |
| C | 纯静态生成器 | 最简单；但**无法发起任务**，只能算半个 | 未选 |

**选 B 的理由**：用户明确要求；API 契约清晰，前端可独立演进；Next.js 生态成熟（Recharts/Tailwind）。

**B 方案里我做的三个技术决定**：

1. **SPA 不使用 Next 动态路由** —— 全部用 query 参数 + 客户端状态驱动。
   理由：这样才能 `output: 'export'` 静态导出，最终由 FastAPI 用 `StaticFiles` 挂载 ⇒ **生产环境一个命令 `tq web` 就够**（开发时两个进程）。
2. **日志用轮询，不用 SSE** —— 任务跑 3–25 分钟，1–2 秒轮询成本可忽略；SSE 穿过 Next dev proxy 容易出问题，轮询更稳。
3. **任务用子进程跑 `tq` CLI，而不是在 Web 进程里直接调函数** ——
   日志天然可捕获；任务崩了不会拖死 Web 进程；内存隔离。

---

## 4. 架构

```
浏览器
  │  HTTP
  ▼
Next.js  (dev: :3000，rewrites /api/* → :8000；prod: 静态导出由 FastAPI 托管)
  │  /api/*
  ▼
FastAPI (uvicorn, 127.0.0.1:8000)
  ├── 环境体检        GET  /api/health
  ├── 配置            GET  /api/configs
  ├── 任务队列        GET/POST /api/jobs, GET /api/jobs/{id}, GET /api/jobs/{id}/log,
  │                   POST /api/jobs/{id}/cancel
  ├── 历史实验        GET  /api/experiments  （统一视图：run/robust/sweep/nested）
  │                   GET  /api/experiments/{kind}/{id}
  ├── 对比            GET  /api/compare?ids=...
  └── 静态挂载        /reports/*  → runs/          （已生成的 HTML 报告）
                      /*          → web/out/       （前端）
  │  subprocess（串行，最多 1 个）
  ▼
tq run / robust / sweep / nested / decay
  └─ 日志 → .tidequant/web/jobs/<job_id>/log
```

### API 契约（初版）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 环境体检（复用 `check_environment`），含可用内存 |
| GET | `/api/configs` | `configs/*.yaml` 列表 + 每个配置的 universe / provider_uri / 关键策略参数 |
| GET | `/api/jobs` | 任务列表（按创建时间倒序） |
| POST | `/api/jobs` | 入队：`{kind, config, overrides[], tag}` → 返回 job |
| GET | `/api/jobs/{id}` | 单个任务状态（含解析出的 `run_id`/`robust_id`/…） |
| GET | `/api/jobs/{id}/log?offset=N` | 日志增量（返回 `{text, next_offset, eof}`） |
| POST | `/api/jobs/{id}/cancel` | 取消（排队中直接移除；运行中 terminate 子进程） |
| GET | `/api/experiments` | 统一实验列表，支持 `kind`/`provider_uri`/`universe`/`config_path` 筛选与 `sort_by` |
| GET | `/api/experiments/{kind}/{id}` | 单个实验的完整 summary |
| GET | `/api/compare?ids=a,b,c` | 勾选项的并排对比数据（指标 + 曲线） |

**统一实验条目**（看板的行）：

```jsonc
{
  "kind": "run | robust | sweep | nested",
  "id": "20261216-132628-baseline_lightgbm-repro",
  "name": "baseline_lightgbm",
  "created_at": "2026-12-16T13:30:31",
  "provider_uri": "~/.qlib/qlib_data/cn_data_pit",   // ⚠ 必须显式
  "universe": "csi300",
  "config_path": "configs/baseline_lightgbm.yaml",
  "scope": "single | multi-window",                  // ⚠ 防止误引单窗口数字
  "metrics": { "annualized_return": ..., "information_ratio": ...,
               "max_drawdown": ..., "avg_turnover": ... },
  "worst": { "annualized_return": ... },             // 多窗口才有
  "win_rate": 0.861,                                 // 多窗口才有
  "cost_sensitivity": [ {"multiplier": 0, ...}, ... ] // 单窗口才有
}
```

### ⚠ 数据源的真实形态（实测，务必按此实现）

不同类型的 summary 字段位置**不一致**，且索引不能当唯一真相：

| 事实 | 实测 | 实现要求 |
|---|---|---|
| `run` 的数据集字段 | **不在顶层**，在 `summary.config.data.provider_uri` | 适配器里从 config 里取 |
| `robust` 的数据集字段 | **在顶层** `summary.provider_uri`（还有 `universe`/`config_path`） | 直接读 |
| `runs/index.jsonl` 可信度 | 20 条记录里有 **5 条指向已删除的目录**（早期 layer/style 分析 run） | **以扫描目录为真相**，索引只作补充；缺失目录的条目要跳过而不是报错 |
| `runs/` 目录构成 | 15 个真实 run 目录 + `robust/`（22）+ `sweeps/` + `nested/` 三个子目录 | 分类扫描，不要把子目录当成 run |
| 旧 run 缺 `cost_sensitivity` | 只有 PR #34 之后的 run 才有 | 缺失时显示「—」而不是 0 |

⇒ **实现一个 `experiments.py` 适配层**，把四种来源归一化成上面的统一条目，并**单测覆盖这些不一致**。

### 任务队列

- **串行**：`asyncio.Queue` + 单 worker，并发上限 1（内存约束的硬要求）
- **任务状态**：`queued → running → succeeded | failed | cancelled`
- **持久化**：`.tidequant/web/jobs/<job_id>/job.json` 存元数据 + `log` 存输出；
  重启时把 `running`/`queued` 标记为 `interrupted`（不自动重跑）
- **run_id 解析**：从日志里抓 `run_id:` / `robust_id:` / `sweep_id:` / `nested_id:` 行，
  抓到后前端就能直接给出「看报告」链接
- **取消**：排队中直接移除；运行中 `terminate` 子进程，标记 `cancelled`，
  并注明「产物可能不完整」

### 前端

- Next.js（App Router，TypeScript）+ Tailwind CSS + Recharts
- **不用状态管理库**（React 内置 hooks 够用，避免 Redux 之类的额外依赖）
- 两个标签页 + 任务抽屉：

```
┌────────────────────────────────────────────────────────────┐
│ TideQuant   [操作台] [看板]            数据 cn_data_pit ✓   │
├────────────────────────────────────────────────────────────┤
│ 【操作台】                                                   │
│  体检: python ✓ pyqlib ✓ 数据 ✓ 内存 4.1GB ✓      [刷新]     │
│  ┌ 新建任务 ───────────────────────────────────────────┐    │
│  │ 类型 (•)run ( )robust ( )sweep ( )nested ( )decay   │    │
│  │ 配置 [baseline_lightgbm.yaml ▾]                      │    │
│  │ 覆盖 [strategy.kwargs.topk=30      ] [+]             │    │
│  │ 标签 [mytag]                        [▶ 启动]         │    │
│  └──────────────────────────────────────────────────────┘    │
│  ┌ 任务队列（串行，同时只跑一个）───────────────────────┐    │
│  │ ▶ robust_pit_hold5_rd08  运行中  ▓▓▓▓▓░░░          │    │
│  │   [日志尾部实时滚动]                                  │    │
│  │ ✓ baseline-repro  完成  年化+32.3%  [报告] [归因]    │    │
│  └──────────────────────────────────────────────────────┘    │
├────────────────────────────────────────────────────────────┤
│ 【看板】                                                     │
│  筛选 kind[▾] 数据集[▾] universe[▾] 配置[▾]  排序[年化▾]     │
│  ┌ 关键指标卡（当前勾选项）────────────────────────────┐    │
│  │ 年化 +39.2% │ 最差 -12.9% │ IR 1.749 │ 胜率 86.1%  │    │
│  └──────────────────────────────────────────────────────┘    │
│  ┌ 对比表 ──────────────────────────────────────────────┐   │
│  │ 实验           类型   数据集    年化  最差  IR  换手 │   │
│  │ ☑ hold5+rd0.8  多窗口 cn_data_pit +39.2% -12.9% 1.75 │   │
│  │ ☐ base         多窗口 cn_data_pit +38.1% -13.1% 1.73 │   │
│  └──────────────────────────────────────────────────────┘    │
│  [净值曲线并排] [成本敏感度对照] [各窗口年化柱状图]          │
└────────────────────────────────────────────────────────────┘
```

**看板的图（按数据可得性区分，不硬凑）**：

| 图 | 数据来源 | 适用范围 |
|---|---|---|
| 净值曲线并排 | `report_normal.csv` 算累计净值 | 仅 `run` |
| 各窗口年化柱状图 | `robust.summary.rows` | 仅 `robust` |
| 成本敏感度对照 | `summary.cost_sensitivity` | 仅 `run`（robust 用 gross−net 线性推算并标注为推算） |

---

## 5. 约束

1. **fastapi/uvicorn 必须显式声明** —— 它们是 mlflow 的可选 extra，不是硬依赖。
   → 加成 `web` extra：`uv sync --extra web`（不给纯研究用户强加）
2. **前端构建产物不进 git**（`.gitignore` 加 `web/out`、`web/node_modules`、`web/.next`）
3. **绑 `127.0.0.1`**，不对外暴露
4. **任务串行** —— 不可配置成并发（会 OOM）
5. **前端代码放 repo 内 `web/`**（monorepo），与后端同一个 PR 序列
6. **Windows 优先**（用户环境），但不要写死平台路径

---

## 6. 交付拆分（4 个 PR）

| # | 内容 | 验收 |
|---|---|---|
| 1 | **后端骨架 + 任务队列**：FastAPI 应用、全部 API、串行队列、日志持久化、`web` extra、测试 | `pytest` 覆盖 API 契约 + **队列串行性** + 日志增量 + run_id 解析 |
| 2 | **前端骨架 + 操作台**：Next.js 工程、体检、新建任务、任务列表、日志实时刷新、报告跳转 | `tsc --noEmit` + eslint 通过；能真的发起一次 run 并看到日志 |
| 3 | **看板**：统一实验列表、筛选排序、关键指标卡、对比表、三类图 | 能筛选出 `cn_data_pit` 的 robust 实验并对比 |
| 4 | **打磨 + 部署**：静态导出、`tq web` 单命令启动、README/OPERATIONS 文档、取消任务 | `tq web` 一条命令起完整界面 |

---

## 7. 留给实现者的决定（我的判断，可改）

- **前端测试**：只做 `tsc --noEmit` + eslint，**不加** vitest/playwright。
  理由：前端逻辑薄（取数 + 渲染），核心逻辑都在后端并已被 pytest 覆盖；引入 e2e 框架的维护成本超过收益。
- **配置覆盖项的校验**：前端只做文本输入，后端复用现有 `--override` 校验（不存在就报错，日志里能看到）。
- **日志体积**：单个任务日志可能几 MB，只保留尾部 N 行给前端，全量落盘。
- **对比上限**：看板勾选上限 4 个实验（多了图会糊）。
- **报告内嵌方式**：`/reports/*` 静态挂载 `runs/`，前端用 iframe 内嵌或新标签打开。

---

## 8. 已确认的决定

1. ✅ **依赖放 `web` extra**（`uv sync --extra web`）—— 不给纯研究用户强加 fastapi/uvicorn。
2. ✅ **支持取消运行中任务** —— 排队中直接移除；运行中 `terminate` 子进程，
   状态标为 `cancelled` 并注明「产物可能不完整」。

---

## 9. 批准记录

- 2026-12-16：用户确认方案 B（FastAPI + Next.js SPA）、只做单步任务、
  其余按建议；并批准上述两个决定。
