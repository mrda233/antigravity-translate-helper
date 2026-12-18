[简体中文](#简体中文) | [English](#english)

# 简体中文

## antigravity-translate-helper（翻译助手）

面向 **Google Antigravity 2.0** 的长文、Galgame 剧本与连载作品工业级本地翻译引擎，内置原生 MCP App（**翻译助手**）可视化工作台。纯 Python 3 标准库实现、零第三方依赖，提供 **「API 直翻」** 与 **「Agent 精翻」** 双引擎隔离架构，兼顾旗舰级文学自然度、云端 KV Cache 极致成本压缩、多作品词库严格隔离与无损断点续翻闭环。

### 核心特性

#### 1. 双引擎独立架构（按需分工，互不干扰）

| 维度 | **API 直翻**（外部 OpenAI 兼容 API） | **Agent 精翻**（宿主内置模型协作） |
| ----- | ----- | ----- |
| **适用场景** | 大体量日常/支线走量、免审 H 场景直翻、异常/拒翻片无感补洞 | 核心主线、高文学度精翻、追求极低翻译腔与细腻人设口吻 |
| **额度消耗** | **零宿主模型额度消耗**，全后台异步执行 | 卷级子代理接力吃满上下文缓存，28 万字精翻仅消耗极低周额度 |
| **核心机制** | 字节级静态根前缀缓存 + 全自动标杆定调 + 多飞轮 Epoch 状态卡 + 大空洞补洞 | 三步工作流（开局定调 → 试翻验收 → 确认批翻）+ 3 秒静默轮询 + 末片自动导出 |
| **并发与安全** | 按 `job_mode` 软隔离存档；**同任务双向硬互斥**（300s TTL 自动防死锁），**不同任务可自由并行** | 同左；遇到宿主拒翻块时可直接一键调用外部 API 补翻（不改变任务归属） |

#### 2. API 直翻：确定性缓存精翻引擎（Epoch + 多飞轮）

* **字节级静态根前缀缓存**：将 `[System Prompt + 预筛词库 + 标杆对 (Exemplar)]` 锁定为全篇字节级不变前缀，稳定压榨 80%–95%+ 的云端 KV Cache 命中率。
* **全自动标杆定调（领航 / 主力自适应）**：
  * 配置领航节点时，由领航节点完成全篇代表性选样（Stage 1）与标杆试翻（Stage 2）；
  * 未选领航节点时，自动路由至**主力节点**完成选样并打样（`main_exemplar`），无需手动繁琐配置；内置思考预算与 `max_tokens=1024` 护栏（兼容 DeepInfra 思考模型与标准 `reasoning_effort`）。
* **多飞轮并行与共享前缀预热**：支持 1–4 路飞轮并行推进长篇；多路启动前先由首路完成 1 片「首片预热」打热服务端缓存，再并发拉起其余飞轮；冷接缝自动注入前片末尾 600 字原文维持衔接。
* **热缓存滚动状态卡（`<story_state>`）与 Fail-Open 护栏**：单路触达 `8 片` 或 `30,000 字` 阈值时，趁热在当前历史末尾抽取 4 行结构化剧情状态卡（时空氛围 / 关系称呼 / 临时专词与梗 / 关键事件）再软重置历史；若总结请求超时或失败自动 Fail-Open 降级沿用上一轮状态卡，绝不阻断主翻。
* **全篇新词与梗沉淀（`discovered_terms`）**：自动正则解析每轮状态卡提取的新词与梗，过滤已有词库并去重累加，支持一键复制或导出 `discovered_terms.txt` 反哺作品词库。
* **无损断点续翻与大空洞智能补洞**：
  * 暂停或 API 掉线恢复时，严格沿用原飞轮分区不洗白历史总结块；API 报错挂起的切片在矩阵中以红框精确标出（不误判为拒翻）；
  * 针对已完成区段中间出现的大片空洞，自动激活独立 `补洞 (backfill)` 进度条，按时间线继承空洞前最后有效状态卡、避免跳洞污染上下文，并自动排除标杆块干扰。

#### 3. Agent 精翻：三步闭环与极低开销协议

* **软件引导式 1-2-3 流程**：面板内置左侧竖排步进指引卡，随任务阶段自动高亮推进：
  1. **开局定调**：在面板选好文件与规范后发送「开始翻译」，模型自动加载预设并给出三档额度预估（若需提炼新规则可切换高阶模型处理）；**支持快捷直达**——已选好文件与规范时，可直接发送「开始试翻 x 片」自动加载规则并直入试翻。
  2. **试翻验收**：完成 2–3 片试翻并生成预览文件，支持针对口吻/称谓提出修改意见或原地重翻。
  3. **确认批翻**：回复「确认，开始批翻」进入批翻（短尾直接留在主对话复用热缓存，长篇按卷派发单轨子代理接力），末片自动导出译文并顺口询问是否汇总本轮口头修正术语（`sync_glossary_diff`）。
* **紧凑协议与实时同步**：LLM 侧 `translate_job_run` 省略重复 `structuredContent` 并采用紧凑 JSON 与短字符串词表（`原文=>译名`），避免子代理单步返回体溢出落盘造成的额外读文件轮次；侧边栏内置 3 秒静默轮询，自动同步「Agent 翻译中」状态、切片矩阵与互斥锁定提示。

#### 4. 三层解耦数据模型与防粘连门禁

* **三层资产彻底解耦**：
  1. **全局翻译规范库**（多选按序叠加，跨作品复用译风、标点与通用词库）；
  2. **作品档案与专属词库**（单选按作品拆目录存储，多章剧本共享同一套人设与词库，支持 LinguaGacha 五字段 JSON、简写字典 JSON 与 GalTransl TSV 自动识别合并，UI 编辑实时双向同步）；
  3. **翻译任务（Job）**（单文件独立切片、状态快照、飞轮记录与导出产物）。
* **15s 内存心跳 / 25s 失活门禁**：面板可见且存在有效预设时每 15 秒发送零磁盘 IO 内存心跳 `app_ping`；新对话开局时若超过 25 秒无心跳则拒绝静默注入，返回 `preset_stale` 由用户确认沿用或忽略，彻底杜绝跨对话旧作品串台。

### 原生 MCP App 四页签工作台

面板同时注册在 Antigravity 侧边栏（`aux_pane`）与全局导航栏（`global`），采用顶部四页签设计，宽窄屏自适应不折行：

| 页签 | 定位 | 核心能力 |
| ----- | ----- | ----- |
| **`API 直翻`**（默认） | 外部 API 后台直翻工作台 | 共享开局配置、主力/领航节点与策略选择（缓存精翻 Epoch / 并发速翻）、总控启停条、标杆预览微调、响应式双栏监控（左切片矩阵 + 右飞轮与补洞进度）、新词导出、异常补翻与手改回导 |
| **`Agent 精翻`** | 宿主模型协作工作台 | 共享开局配置、自动提炼开关、一键复制规范、左侧竖排 1-2-3 流程指引、100% 全宽切片矩阵（3 秒静默自动刷新）、异常片标记重翻 / 外部 API 兜底补翻、导出与回导 |
| **`规范与词库`** | 规则与词库资产管理 | 宽屏（`>= 860px`）左右双栏浅灰容器并排展示（左全局规范、右作品与词库），窄侧边栏自动上下堆叠；新增/编辑使用弹窗或窄屏全屏二级页，支持 `Esc` 返回 |
| **`API 设置`** | 外部节点私有管理 | OpenAI 兼容节点增删改查、思考强度/推理参数配置、连通性测试与默认主力节点设定；API 密钥仅存本地 `config.json`，绝不暴露给模型 |

### 安装与快速上手

#### 1. 安装插件

将本仓库放置于 Antigravity 插件目录（例如 `~/.gemini/config/plugins/antigravity-translate-helper`），在 Antigravity 插件管理中启用即可。全程依赖 Python 3 标准库，**无需 `pip install` 任何第三方包**。

#### 2. 路径 A：使用「API 直翻」（零宿主额度）

1. 打开右侧 **翻译助手** 面板，切到 **`API 设置`**，新增你的 OpenAI 兼容节点（如 DeepSeek / DeepInfra / OpenRouter 等），测通并设为默认主力节点。
2. 切到 **`规范与词库`**，按需创建全局翻译规范与作品词库（支持直接导入现有 JSON/TSV 词表）。
3. 切回 **`API 直翻`**，选择待翻本地文件、勾选规范与作品档案，策略保持默认的 **`缓存精翻 (Epoch)`**，点击 **「一键全篇直翻」**（或先点 **「仅先打样试译 1 片」** 检查标杆效果），后台自动推进并在完成后导出译文。

#### 3. 路径 B：使用「Agent 精翻」（宿主模型精翻）

1. 切到 **`Agent 精翻`**，选好待翻文件、全局规范与作品档案。
2. 在 Antigravity 对话中直接发送：
   * **标准三步**：先说「开始翻译」确认规范与额度预估 → 回复「开始试翻 3 片」审阅试翻预览 → 回复「确认，开始批翻」启动自动接力批翻。
   * **快捷直达**：已选好文件与规范时，直接说「开始试翻 2 片」，模型会自动加载面板预设并直接产出试翻结果。
3. 翻完后自动导出译文；若遇少量拒翻或异常切片，可直接在矩阵下方点击 **「标记重翻」** 或调用 **「外部 API 补翻」** 完成闭环。

### MCP 通信协议与工程红线

严格控制上下文占用与宿主稳定性，服务仅暴露 **7 个顶层工具**（`serverKey = "tr"`，所有注册工具全名 `<= 53` 字符，远低于 64 字符上限；JSON Schema 零 `default` / `additionalProperties`；进程零 `stdout` 日志杂音）：

| 可见性 | 工具名 | 职责说明 |
| ----- | ----- | ----- |
| **LLM 可见（唯一）** | `translate_job_run` | 承载 `init_sample`、`save_rules`、`pilot_step`、`approve_pilot`、`translate_step`、`get_status`、`export_text`、`sync_glossary_diff`、`open_panel` 等全部模型侧动作（省略重复 `structuredContent` 压缩体积） |
| **App 私有** (`visibility: ["app"]`) | `app_ping` | 纯内存心跳，刷新面板存活时间戳 |
| **App 私有** (`visibility: ["app"]`) | `app_guides` | 全局翻译规范库 CRUD |
| **App 私有** (`visibility: ["app"]`) | `app_projects` | 作品档案元数据列表、按需详情读写与多格式词库导入 |
| **App 私有** (`visibility: ["app"]`) | `app_launch` | 读写 `launch_preset.json`、清空预设与拼装规范复制文本 |
| **App 私有** (`visibility: ["app"]`) | `app_jobs` | 任务列表与详情（含 `job_mode` 与双向互斥锁状态）、切片分页（`<= 32 KB`）、外部直翻/补翻启停与状态查询（`<= 2 KB`）、新词导出与手改回导 |
| **App 私有** (`visibility: ["app"]`) | `app_apis` | 本地外部 OpenAI 兼容节点配置管理与连通性测试 |

### 项目目录与本地存储

#### 仓库结构

```text
antigravity-translate-helper/
├── plugin.json                  # 插件清单（"翻译助手", v1.5.0）
├── mcp_config.json              # 本地 stdio MCP App 注册配置（serverKey: tr）
├── mcp_server.py                # 纯标准库 JSON-RPC 2.0 MCP 后端服务
├── translator_engine.py         # 切片、标杆定调、多飞轮 Epoch、补洞、词库与互斥锁核心引擎
├── ui/
│   └── translator_app.html      # 单文件原生 HTML/CSS/JS 四页签可视化工作台
├── skills/
│   └── translate-helper/
│       └── SKILL.md             # Agent 精翻三步走、快捷直达试翻与互斥提示协议
├── scripts/
│   └── run_python.cmd           # Windows 真实 Python 3 启动包装脚本（UTF-8）
├── assets/                      # 插件图标资源
└── tests/
    ├── test_engine.py           # 引擎核心、飞轮、补洞、job_mode 与双向互斥单元测试
    └── test_mcp_server.py       # MCP 协议、Schema 红线、前端完整性与 stdio 子进程测试
```

#### v1.5.0 更新摘要
- **双模式试翻抽样**：支持 `representative`（精选代表片：按对话密度、说话人数、词库命中打分并分散选片）与 `sequential`（从头顺序试翻），侧边栏新增「试翻策略」分段开关。
- **Agent 标杆块全生命周期**：支持手动指定/自动锁定标杆块、`pilot_step(reset=True)` 清理旧标杆、首轮 `translate_step` 按行截断注入标杆示例（≤1400 字）；矩阵中 `pilot_pending` 切片以翠绿底+蓝框独立高亮并计入已试翻进度。
- **子 Agent 混合审计**：实时记录卷级估算指标，并在本地 Antigravity 账本可用时自动对齐真实 Token、缓存命中率与成本（严禁透传敏感字段）。
- **额度预估与切分优化**：额度预估表拆分为「5H 窗口 / 7D 周额度」双列；Agent 模式默认切分微调为 `2400 / 3000`、`chunks_per_volume=18`。

#### 运行时本地数据（`PLUGIN_DATA/`，自动忽略不进 Git）

```text
PLUGIN_DATA/
├── config.json                  # 外部 API 节点与密钥（仅本地私有）
├── style_guides.json            # 全局翻译规范库
├── launch_preset.json           # 面板开局预设草稿
├── projects/<project_id>/       # 作品级档案（meta.json / style_guide.md / glossary.json）
└── jobs/<job_id>/               # 单文件任务（chunks.json / checkpoint.json / STYLE_GUIDE.MD / discovered_terms.txt / 导出译文）
```

### 测试与校验

项目内置 **69 组隔离单元测试与协议回归测试**，覆盖三层存储、四档开局门禁、自动主力打样、多飞轮 Epoch 状态卡与 Fail-Open 降级、大空洞补洞、新词沉淀导出、`job_mode` 隔离、同任务双向硬互斥/跨任务并行与 MCP stdio 握手：

```powershell
# Windows 推荐通过内置包装脚本运行全量单元测试
scripts\run_python.cmd -m unittest discover -s tests -v
```

### 适用范围与非目标边界

* **核心覆盖**：Galgame 剧本（纯文本 / 经解包转换的对话脚本）、轻小说与网文连载、长篇 Markdown 及技术文档的高一致性翻译、术语沉淀与异常段抢修。
* **非目标边界（保持轻量零依赖）**：不内置 PDF / EPUB / SRT 复杂版式解析或游戏引擎二进制封包拆装（建议配合 GalTransl 等提取/注入工具链以明文文本或 JSON 衔接）。

---

# English

## antigravity-translate-helper (Translate Helper)

An industrial-grade local translation engine for long-form texts, visual novel (Galgame) scripts, and serialized fiction built for **Google Antigravity 2.0**, paired with a native MCP App (**翻译助手**) visual workbench. Implemented purely with the Python 3 standard library (zero third-party dependencies), it features an isolated dual-engine architecture (**API Direct** vs. **Agent Craft**), combining natural literary prose, aggressive cloud KV Cache optimization, strict per-work glossary isolation, and lossless resume/backfill workflows.

### Core Features

#### 1. Isolated Dual-Engine Architecture

| Dimension | **API Direct** (`API 直翻`, External OpenAI-Compatible API) | **Agent Craft** (`Agent 精翻`, Host-Model Collaboration) |
| ----- | ----- | ----- |
| **Best For** | High-volume routes, uncensored/mature scenes, seamless repair of refused or abnormal chunks | Flagship main routes, high-literary translation requiring natural dialogue and nuanced character voices |
| **Host Quota** | **Zero host model quota usage**; runs asynchronously in the background | Volume-by-volume subagent relay maximizing context cache hits (minimal weekly quota even for 280k+ chars) |
| **Core Pipeline** | Byte-exact static root prefix caching + auto exemplar pilot + multi-lane Epoch state cards + smart hole backfill | Guided 3-step workflow (Setup → Pilot Review → Batch Relay) + 3s silent UI polling + auto-export |
| **Concurrency & Safety** | Soft job archive isolation via `job_mode`; **bidirectional per-project hard write mutex** (300s TTL deadlock protection), while **different projects run in parallel** | Same mutex guarantees; one-click External API fallback for host-refused chunks without changing job ownership |

#### 2. API Direct: Deterministic Cache-Optimized Engine (Epoch + Multi-Flywheel)

* **Byte-Exact Static Root Prefix Caching**: Locks `[System Prompt + Pre-filtered Glossary + Exemplar Pair]` as an immutable prefix across the entire job, consistently achieving 80%–95%+ server-side KV Cache hit rates.
* **Adaptive Auto-Pilot Exemplar (Lead / Main Fallback)**:
  * When a Lead API node is configured, it runs Stage 1 (representative chunk selection) and Stage 2 (exemplar translation) so a lighter Main node can match its tone via 1-shot demonstration.
  * When no Lead node is selected, Stage 1/2 automatically routes to the **Main node** (`main_exemplar`) with built-in reasoning budget guards (`max_tokens=1024`, DeepInfra thinking budget / standard `reasoning_effort` compatibility).
* **Multi-Flywheel Parallelism & Shared-Prefix Warmup**: Runs 1–4 parallel Epoch lanes across long scripts. Before fanning out `>= 2` lanes, the first lane translates 1 warmup chunk (`首片预热`) to prime the shared KV Cache; cold lane boundaries automatically inject the trailing 600 source characters of the preceding chunk.
* **Rolling Story State Cards (`<story_state>`) & Fail-Open Guard**: Whenever a lane reaches its reset threshold (`8 chunks` or `30,000 chars`), it appends a summary prompt to the hot message history to extract a 4-line structured state card (setting/mood, relationships/honorifics, newly coined terms/gags, key plot turns) before soft-resetting history. Any summary timeout or failure degrades gracefully (Fail-Open) by carrying forward the previous state card without stalling translation.
* **Automatic Term & Gag Discovery (`discovered_terms`)**: Regex-parses line 3 of each state card, deduplicates against existing job/work/global glossaries, and aggregates new terms for one-click copy or export to `discovered_terms.txt`.
* **Lossless Resume & Smart Hole Backfill**:
  * Resuming after a pause or API outage preserves original flywheel lane partitions and historical summary rounds; API-error chunks are highlighted with red inner borders rather than misclassified as refusals.
  * Mid-file contiguous gaps automatically activate a dedicated `backfill` progress track that inherits the last valid pre-gap state card, prevents cross-gap context pollution, and excludes exemplar chunks from backfill heuristics.

#### 3. Agent Craft: 3-Step Workflow & Low-Overhead Protocol

* **Guided Vertical 1-2-3 Stepper**: Built-in onboarding card in the `Agent 精翻` tab dynamically highlights progress across stages:
  1. **Setup & Tone**: Select source file and rules, then send `"开始翻译"` to load presets and view a 3-tier quota estimate (switch to a high-tier model if auto-extracting new rules). **Fast-track**: when file and rules are already selected, send `"开始试翻 x 片"` to auto-load rules and jump straight into pilot translation.
  2. **Pilot Review**: Translates 2–3 pilot chunks and outputs a preview file for tone/honorific inspection and optional in-place re-runs.
  3. **Batch Relay**: Reply `"确认，开始批翻"` to run full batch translation (short tails stay in the main chat to reuse warm cache; long texts dispatch sequential volume subagents), auto-exporting upon completion and optionally syncing verbal glossary fixes via `sync_glossary_diff`.
* **Compact Wire Format & Live Sync**: `translate_job_run` omits duplicate `structuredContent`, uses compact JSON serialization, and compresses `matched_glossary` to `"src=>dst"` strings—eliminating extra file-read turns caused by oversized tool outputs. The UI polls silently every 3 seconds while visible to update chunk matrices, stage progress, and mutex lock banners.

#### 4. Three-Tier Decoupled Data Model & Anti-Bleed Gate

* **Clean Asset Separation**:
  1. **Global Style Guides** (multi-select, stacked in order across projects);
  2. **Work Projects & Glossaries** (single-select per-work directories shared across all chapters/scripts of a title; supports LinguaGacha 5-field JSON, compact dict JSON, and GalTransl TSV import with live two-way UI sync);
  3. **Translation Jobs** (per-file chunks, checkpoints, flywheel state, and exports).
* **15s Memory Heartbeat / 25s Staleness Gate**: When the panel is visible with active presets, it sends a zero-disk-IO `app_ping` heartbeat every 15 seconds. If a new chat starts after `> 25s` of inactivity, the backend blocks silent injection (`preset_stale: true`) and asks the user to confirm or discard stale presets.

### Native MCP App 4-Tab Workbench

Registered in both the Antigravity side pane (`aux_pane`) and global navigation (`global`) with four compact tabs:

| Tab | Role | Key Capabilities |
| --- | --- | --- |
| **`API 直翻`** (Default) | External API direct workbench | Shared launch presets, Main/Lead node & strategy controls (Epoch / Concurrent), master start/pause bar, exemplar preview/tweak, responsive split monitor (chunk matrix + flywheel/backfill pane), term export, and re-import |
| **`Agent 精翻`** | Host-model workbench | Shared launch presets, auto-extract toggle, one-click guide copy, vertical 1-2-3 stepper guide, full-width chunk matrix (3s auto-refresh), abnormal chunk retry / External API backfill, and export/re-import |
| **`规范与词库`** | Rules & glossary manager | Responsive 2-column surface layout (`>= 860px` side-by-side: Global Guides left, Work Projects right; stacked vertically in narrow sidebars) with modal / full-screen subpage editing (`Esc` to return) |
| **`API 设置`** | Local API node manager | OpenAI-compatible endpoint CRUD, reasoning/thinking parameters, connectivity test, and default Main node selection (API keys stay strictly local in `config.json`) |

### Installation & Quick Start

#### 1. Install
Place this repository in your Antigravity plugins directory (e.g., `~/.gemini/config/plugins/antigravity-translate-helper`) and enable it in the Antigravity Plugin Manager. Powered entirely by the Python 3 standard library—**no `pip install` required**.

#### 2. Path A: API Direct (Zero Host Quota)
1. Open the **翻译助手** panel, switch to **`API 设置`**, add an OpenAI-compatible endpoint (DeepSeek, DeepInfra, OpenRouter, etc.), test connectivity, and set it as default.
2. Open **`规范与词库`** to create global style guides and work glossaries (or import JSON/TSV glossaries).
3. Switch to **`API 直翻`**, pick a local source file, select your guides/work profile, keep the default **`缓存精翻 (Epoch)`** strategy, and click **「一键全篇直翻」** (or **「仅先打样试译 1 片」** first to verify tone).

#### 3. Path B: Agent Craft (Host-Model Literary Translation)
1. Switch to **`Agent 精翻`** and select your source file, global guides, and work profile.
2. In the Antigravity chat:
   * **Standard 3-step**: Send `"开始翻译"` → review quota & rules → send `"开始试翻 3 片"` → review preview → reply `"确认，开始批翻"`.
   * **Fast-track**: With file & rules already selected, send `"开始试翻 2 片"` to auto-load presets and start pilot translation immediately.
3. Upon completion, translated output is exported automatically. Any host-refused chunks can be repaired inline via **「标记重翻」** or **「外部 API 补翻」**.

### MCP Protocol & Engineering Guardrails

The server exposes strictly **7 top-level tools** (`serverKey = "tr"`, max registered tool name `<= 53` chars vs. 64-char limit; zero `default` or `additionalProperties` in JSON schemas; zero `stdout` noise):

| Visibility | Tool | Responsibility |
| --- | --- | --- |
| **LLM-Visible (Sole)** | `translate_job_run` | Unified entrypoint for `init_sample`, `save_rules`, `pilot_step`, `approve_pilot`, `translate_step`, `get_status`, `export_text`, `sync_glossary_diff`, and `open_panel` (omits duplicate `structuredContent` to keep payloads compact) |
| **App-Only** (`visibility: ["app"]`) | `app_ping` | In-memory UI liveness heartbeat |
| **App-Only** (`visibility: ["app"]`) | `app_guides` | Global style guide CRUD |
| **App-Only** (`visibility: ["app"]`) | `app_projects` | Work project metadata listing, on-demand detail read/write, and multi-format glossary import |
| **App-Only** (`visibility: ["app"]`) | `app_launch` | `launch_preset.json` persistence, reset, and formatted guide copy |
| **App-Only** (`visibility: ["app"]`) | `app_jobs` | Job listing/details (with `job_mode` & mutex state), chunk pagination (`<= 32 KB`), external job control/status (`<= 2 KB`), term export, and manual edit re-import |
| **App-Only** (`visibility: ["app"]`) | `app_apis` | Local OpenAI-compatible API profile management and connectivity checks |

### Project Layout & Local Storage

#### Repository Structure

```text
antigravity-translate-helper/
├── plugin.json                  # Plugin manifest ("翻译助手", v1.5.0)
├── mcp_config.json              # Local stdio MCP App registration (serverKey: tr)
├── mcp_server.py                # Stdlib-only JSON-RPC 2.0 MCP server
├── translator_engine.py         # Chunking, exemplar pilot, Epoch flywheel, backfill, glossary & mutex engine
├── ui/
│   └── translator_app.html      # Single-file HTML/CSS/JS 4-tab visual workbench
├── skills/
│   └── translate-helper/
│       └── SKILL.md             # Agent 3-step workflow, fast-track pilot & mutex protocol
├── scripts/
│   └── run_python.cmd           # Windows real Python 3 wrapper (UTF-8)
├── assets/                      # Plugin icon assets
└── tests/
    ├── test_engine.py           # Engine, flywheel, backfill, job_mode & bidirectional mutex tests
    └── test_mcp_server.py       # MCP protocol, schema guardrails, UI integrity & stdio smoke tests
```

#### Local Runtime Data (`PLUGIN_DATA/`, Git-ignored)

```text
PLUGIN_DATA/
├── config.json                  # Local-only external API nodes & keys
├── style_guides.json            # Global style guides
├── launch_preset.json           # Active launch preset draft
├── projects/<project_id>/       # Per-work profiles (meta.json / style_guide.md / glossary.json)
└── jobs/<job_id>/               # Per-file jobs (chunks.json / checkpoint.json / STYLE_GUIDE.MD / discovered_terms.txt / exports)
```

### Testing & Verification

Includes **69 isolated unit and protocol regression tests** covering 3-tier storage, 4-tier staleness gating, auto main-node piloting, multi-flywheel Epoch state cards & Fail-Open fallback, hole backfill, term discovery/export, `job_mode` isolation, per-project bidirectional write mutex / cross-project parallelism, and live stdio MCP handshakes:

```powershell
# Run full test suite on Windows via the bundled wrapper
scripts\run_python.cmd -m unittest discover -s tests -v
```

### Scope & Non-Goals

* **In Scope**: High-consistency translation, glossary/term accumulation, and abnormal chunk recovery for visual novel (Galgame) scripts, light novels, serialized fiction, long Markdown files, and technical docs.
* **Non-Goals (Keeping Zero Dependencies)**: Complex layout parsing (PDF / EPUB / SRT) or binary game-engine archive unpacking/repacking (pair with dedicated extract/inject toolchains such as GalTransl via plain text or JSON).

### Changelog

#### v1.5.0
* **Dual-Mode Pilot Sampling**: Added `representative` (scored by dialogue density, speaker count, and glossary hits, distributed across sections) and `sequential` pilot modes, with a segmented toggle in the sidebar.
* **Agent Exemplar Lifecycle**: Added manual/auto exemplar locking, clean `pilot_step(reset=True)` reset, and first-turn `translate_step` compact exemplar injection (≤1,400 chars); `pilot_pending` chunks now highlight in emerald-green with a blue border in the matrix.
* **Hybrid Subagent Audit**: Records real-time volume estimates and upgrades to actual Antigravity ledger tokens, cache hit rates, and cost when available (without exposing sensitive fields).
* **Quota & Chunking Refinements**: Split Gemini 4 quota estimates into **5H Window / 7D Weekly** columns; tuned Agent default chunking to `2400 / 3000` chars with `chunks_per_volume=18`.