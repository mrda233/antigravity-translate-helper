---
name: antigravity-translate-helper
description: >-
  Long-text Galgame script and light-novel translation workflow powered by
  Antigravity Gemini 4 (maximizing 95% KV cache discount) and a local zero-dep
  Python engine. Enforces the single-conversation 3-step protocol, authoritative
  style-guide priority, single-track volume subagent relay, and zero double-output.
---

# `antigravity-translate-helper` 执行协议

本技能固化面向 Galgame 剧本与轻小说的**单对话三步走全自动接力翻译协议**。
后端仅向模型暴露 1 个统一工具：`translate_job_run`。所有开局预设、全局/作品规范库、词库管理、重翻标记与外部 API 密钥配置均在右侧边栏 MCP App 完成，**严禁在对话中索要或输出任何外部 API Key**。

---

## 核心铁律（全局生效）

1. **权威规范优先原则 & 开局安全门禁**：
   - 若项目存在用户预确认规范（`guide_source == "user_provided"`，来自侧边栏开局预设、全局规范库、作品档案或对话提供的 `guide_path`/`guide_text`），**严禁篡改、覆盖或削弱其中的人称代词、角色人设定位、敬语落差与称谓矩阵**。
   - **防粘连门禁（`preset_stale: true`）**：当 `init_sample` 返回 `preset_stale: true`（侧边栏未开启或失活超过 25 秒但残余旧预设）时，**必须立即停住**，向用户展示返回的 `stale_preset_summary` 并询问沿用（`use_stale_preset: true`）还是忽略（`ignore_stale_preset: true`），**绝不盲目开翻或静默注入**。
   - **缺省规范门禁（`awaiting_style_guide: true`）**：当 `init_sample` 返回 `awaiting_style_guide: true`（未选任何规范且「允许模型自动提炼规范」处于关闭状态）时，**必须立即停住**，请用户在右侧边栏勾选/填写规范、在对话中直接提供规范，或明确确认开启自动提炼（`auto_extract: true`），**绝不擅自开翻**。
   - **外部任务互斥提示（`rejected: true` & `reason: "external_task_active"`）**：若 `translate_job_run` 返回 `rejected: true` 且 `reason == "external_task_active"`，直接告知用户该任务正在外部 API 直翻中，请先在面板暂停后再由 Agent 接手（不同任务可正常并行），**不要强行重试或覆盖**。
2. **主对话零污染原则**：
   - 第 3 步批翻期间，主对话仅作纯调度器：**严禁读取原文切片、严禁在主对话打印译文正文**。
3. **禁双倍输出铁律（最严格）**：
   - 试翻与批翻过程中，译文**只能**通过 `translate_job_run(action="pilot_step" | "translate_step", translated_text=...)` 参数提交。
   - 聊天区回复严格限定单行确认（例如 `✓ #14`），**严禁在聊天正文重复输出译文**（避免双倍输出 Token 浪费）。
4. **单轨子代理接力（吃满 95% Prompt Cache）**：
   - 每次**严格串行拉起 1 个子代理**负责 1 卷（最多 15 片，约 4.5 万字）。
   - 子代理开局将精炼后的 `style_guide` 核心铁律 + 角色人设/人称/称谓矩阵固定在开局提示前缀中，卷内全程不变，吃满 95% KV Cache 折扣。
   - 1 卷结束收到 `next_action: "volume_done"` 后子代理汇报极简统计并退出，主对话再拉起下一个子代理接力下一卷。

---

## 单对话三步走流程

### 第 1 步：定调与规范对齐（已配侧边栏预设直接用 `Gemini 4 Hydrogen` 开局；仅 `auto_extract` 从零提炼建议 `Neon` / `Carbon`）

1. 获取用户指定的 `source_path`（可选：`guide_path`、`guide_text`、`style_guide_ids`、`work_project_id`、`glossary_path`、`project_id`）。
   - **侧边栏选文件免追问**：当用户在对话中直接发起翻译（例如说“开始翻译”）而未贴出文件路径时，**无需追问路径**，直接调用 `translate_job_run(action="init_sample")`（省略 `source_path`），由后端自动读取右侧边栏已选好的本地路径（同样受 25 秒侧边栏存活门禁保护，且成功建单后自动单次清空）。
   - **快捷直达试翻**：若用户已在面板选好待翻文件与规范并直接要求「开始试翻 x 片」，先调用 `init_sample` 自动加载面板预设规则；若规则已就绪（如返回 `skip_save_rules: true` 或已有规则）则直接衔接 `pilot_step(count=x)`，无需中途停顿再问。
2. 直接调用 `init_sample`（后端会自动检测右侧边栏存活心跳与 `launch_preset.json` 的四档优先级）：
   ```json
   translate_job_run({
     "action": "init_sample",
     "source_path": "<可选：用户对话给出时传入；未给出则省略，由后端读取侧边栏已选路径>"
   })
   ```
   - 若返回 **`missing_source_path: true`**：说明入参与侧边栏均无有效路径，直接提示用户在对话中贴出本地文件路径，或在右侧边栏「开局与补翻」中选择待翻文件。
   - 若返回 **`preset_stale: true`**：展示 `stale_preset_summary` 给用户，确认后按用户选择传 `use_stale_preset: true` 或 `ignore_stale_preset: true` 重调 `init_sample`。
   - 若返回 **`awaiting_style_guide: true`**：可按需辅以 `list_style_guides` / `list_projects` 展示可用目录，请用户选择预设、直接提供规范文本，或确认开启 `auto_extract: true` 后再重调 `init_sample`。
   - **内联零多余读取**：当 `init_sample` 返回体已正常内联时，**严禁额外读取任何临时输出文件或展开 `style_guide_path`**（该限制仅针对 `init_sample` 正常内联场景，不影响超长规范在首片下发时触发溢出文件指针的正常兜底读取）。
3. 根据返回结果分两路处理：
   - **快路径（`skip_save_rules: true`，即 `guide_source == "user_provided"`）**：
     - 后端已完成规范拼接落盘与作品词库绑定；**严禁调用 `save_rules`**，**严禁要求模型重新提炼或展开角色设定清单**。
     - 直接基于返回的极简摘要（`project_id`、`file_name`、`total_chars`、`total_chunks`、`total_volumes`、`loaded_guides`、`work_project_name`、`glossary_count`、`top_speakers`）+ `quota_estimate.markdown_table`，向用户输出紧凑的初始化回执，**停住等待用户确认**并提示回复「试翻 3 片」进入第 2 步（若当前已是目标主力模型则无需切换）。
   - **自动提炼路径（`skip_save_rules: false`，即 `guide_source == "auto_generated"`，仅用户显式开启 `auto_extract` 时进入）**：
     - 基于返回的 `samples` 与 `speaker_counts`，从零提炼 `style_guide_md`、`style_summary`、`characters`（含 `first_person`、`second_person_rules`、`persona`）及五字段 `glossary`。
     - 调用 `translate_job_run(action="save_rules", project_id=..., style_summary=..., characters=..., glossary=..., style_guide_md=...)` 落盘。
     - 向用户展示精简设定摘要 + **Gemini 4 三档消耗预估表**，**强制停住等待用户确认**，并提示切换至目标主力模型（默认推荐 `Hydrogen Low/Med`，高文学精翻可选 `Neon Low/Med`）后回复「试翻 3 片」。

---

### 第 2 步：2–3 片试翻验收（同一对话直接切换模型）

1. 用户确认后回复「试翻 3 片」（若用户未指定策略，**省略 `mode` 参数**，默认遵循面板 `pilot_mode`：`representative` 精选代表片 / `sequential` 顺序试翻；若用户口头明确要求「顺序试翻」或「精选试翻」，则显式传入 `mode="sequential"` 或 `mode="representative"`）后开始试翻：
   - 首次调用：`translate_job_run(action="pilot_step", project_id=..., count=3)`（或按用户指定传 `mode`）获取第 1 个试翻片（**首次领片会自动捎带一次完整 `style_guide_md`**，直接锁定遵守即可，后续片不再重复下发）。
   - 翻完后在下一步 `pilot_step` 中同回合提交 `chunk_id` 与 `translated_text`，捎带取回下一片。
   - 每步聊天区仅输出单行确认（如 `✓ pilot #1`，**展示序号一律使用 1-based 的 `display_index` / `pilot_display_indices`**，与右侧矩阵 `#1` 起始一致；调用工具传 `chunk_id` / `exemplar_chunk_id` 时仍使用内部原始 `chunk_id`），直至返回 `next_action: "pilot_ready_for_review"`。
2. 将 `pilot_preview_path` 与 1-based 试翻切片序号（`pilot_display_indices`）展示给用户审校，并提示用户三种后续操作：
   - 直接回复「确认，开始批翻」：自动锁定最优标杆块并进入批翻；
   - 回复「把 #X 设为标杆并开始批翻」：将 1-based `#X` 映射回对应的内部 `chunk_id` 后调用 `approve_pilot(..., exemplar_chunk_id=...)` 锁定指定标杆；
   - 回复「推翻当前试翻，重新试翻」（或微调规范后重翻）：调用 `pilot_step(..., reset=true)` 原地清理旧试翻与旧标杆并重新抽样试翻。
3. 确认批翻时的调用分支：
   - **短尾直翻 / 试翻即全篇判断**：主对话可直接根据已知 `total_chunks - 已试翻片数 <= 3`（或整篇 `total_chunks <= 5`），**无需额外调用 `get_status`**，直接调用 `translate_job_run(action="approve_pilot", project_id=..., fetch_next=true, exemplar_chunk_id=<可选>)`：
     - 若返回中已含 `auto_exported: true` 与 `export_path`（试翻即全篇），直接跳至第 3 步第 5 节输出结案汇报，**严禁再调 `get_status` 或 `export_text`**；
     - 若返回中直接带回 `next_action: "translate"` 与下一个待翻切片（短尾直翻模式），**禁止拉起子代理**，直接在当前主对话复用热缓存连续调用 `translate_step` 完成剩余切片（严禁在聊天区重复输出译文，仅输出单行确认如 `✓ #3`）。
   - **长篇多卷模式（剩余待翻 > 3 片且总片数 > 5）**：调用 `translate_job_run(action="approve_pilot", project_id=..., exemplar_chunk_id=<可选>)`（`fetch_next=false`），直接依据返回的 `next_volume_index` 进入第 3 步单轨子代理接力。

---

### 第 3 步：批翻执行与自动收尾（短尾直翻 vs 单轨子代理接力）

1. **短尾直翻阈值（免拉子代理）**：
   - 当剩余待翻切片数 `<= 3`（或整篇 `total_chunks <= 5`）时，**禁止拉起子代理**，直接在当前主对话复用已有热缓存连续调用 `translate_step` 完成剩余切片。
   - 若主对话刚完成 `pilot_step` 且未通过 `approve_pilot(fetch_next=true)` 领片，首次调用 `translate_step` 时显式传入 `include_style_guide: false`，避免重复下发上下文中已有的 `style_guide_md`。

2. **长篇主对话调度循环（剩余待翻 > 3 片）**：
   - 优先直接使用 `approve_pilot` 返回的 `next_volume_index`；仅在跨卷接力或异常恢复时调用 `translate_job_run(action="get_status", project_id=..., heal_stalled=true)` 获取各卷进度。
   - 找出第一个 `pending > 0` 的 `volume_index`（包含 `pending` 与 `retry_pending` 切片）。
   - 调用 `invoke_subagent`（`TypeName="self"`，`Model="inherit"`，每次**仅 1 个**，严禁并发多卷）派发该卷任务；**`Role` 统一命名为 `Volume {volume_index} Translator [{project_id[:12]}]`**（以便与本地审计账本精确对齐）。
   - 在子代理的 `Prompt` 中提供：
     - `project_id` 与目标 `volume_index`；
     - 锁定的精炼 `style_guide` 核心铁律 + 角色人设/称谓矩阵（卷内不可变前缀）；
     - 严格模仿首轮 `translate_step` 下发的 `<exemplar>` 标杆译风与口吻（并将其固定在首轮上下文前缀中不再复述）；
     - 严格执行单步捎带循环与**禁双倍输出铁律**的指令。
   - 等待该子代理完成后，若子代理汇报中已带出 `auto_exported: true` 与 `export_path`，直接进入结案汇报；否则主对话调用 `get_status(heal_stalled=true)`（若子代理曾触发宿主 Safety Filter 硬截断，残留 `in_progress` 块将自动转标为 `blocked`），继续拉起下一卷，直至全部卷均无 `pending` 块。

3. **单卷子代理内部执行协议**：
   - 首次调用：`translate_job_run(action="translate_step", project_id=..., volume_index=...)`（**首次领片时引擎会自动捎带一次完整 `style_guide_md` 与紧凑 `<exemplar>` 标杆对照**，包括新会话中直接重翻单个 `retry_pending` 切片的场景，确保永不盲翻；第 2 片起不再重复下发；若因规范超长触发 32 KB 溢出指针，按指针读取即可）。
   - 收到 `next_action == "translate"` 后：
     - 严格遵守开局锁定的翻译规范、`<exemplar>` 标杆的句式节奏与角色口吻、当前片返回的 `matched_glossary` 子集，并衔接 `prev_context` 末尾 3–5 行保持语境连贯；
     - 保留原文本的说话人标签、引号与换行结构；
     - 若 `harmless_hint == true`，采用更克制中性、符合文学语境的含蓄表达完成忠实翻译；
     - 立即调用下一次 `translate_step`，传入 `chunk_id` 与 `translated_text`（同回合提交并领取下一片）；
     - 聊天区仅回复单行确认（如 `✓ #14`，使用 1-based `display_index` 与右侧矩阵一致），**严禁重复输出译文**。
   - 收到 `next_action == "volume_done"` 后，向主对话汇报一行极简统计（如 `卷 0 完成：done=14, refused=1`；若返回包含 `auto_exported: true` 与 `export_path`，务必把 `export_path`、`done_count`、`abnormal_count` / `abnormal_chunk_ids` 一并带回）并立即结束。

4. **异常重翻口令响应**：
   - 当用户从右侧边栏点击「标记重翻 / 全部标记重翻」并在对话中发送精简口令（如 `重翻切片 #04` 或 `重翻全部已标记切片`）时：
     - 调用 `translate_job_run(action="get_status", project_id=...)` 确认 `retry_pending_ids` 所属卷，按单轨流程重翻这些切片（末片提交将自动重新导出译文）。

5. **末片自动导出与结案汇报（消除收尾碎调用）**：
   - 当 `approve_pilot` 或 `translate_step` 返回体（或末卷子代理汇报）已包含 `auto_exported: true` 与 `export_path` 时，主对话**严禁**再额外调用 `get_status` 或 `export_text`，直接向用户输出结案汇报：
     - 若 `abnormal_count == 0`：直接给出 `export_path`、`done_count`、`exported_chars`；
     - 若 `abnormal_count > 0`：直接列出 `abnormal_chunk_ids` 并说明已自动导出含未翻锚点的半成品文件（`export_path`），引导用户在右侧边栏「开局与补翻」中一键选择「标记重翻」、「外部 API 补翻」或「手改后回导修正」。
   - 仅在未触发自动导出的特殊场景下，才手动调用 `translate_job_run(action="export_text", project_id=..., include_anchors=false)`。
   - **结案顺口询问词库回写**：在全部切片翻译完成后的最终总结回复里，若项目绑定了作品档案（`work_project_id` 非空）且本轮对话中有过口头术语/称谓修正，**仅在结案文本末尾顺口询问一句**是否需要将本轮口头修正的术语汇总核对写入作品词库（**不增加额外工具调用轮次**）。
   - **仅当用户明确同意后**，再单次调用：
     ```json
     translate_job_run({
       "action": "sync_glossary_diff",
       "project_id": "<project_id>",
       "glossary_diff": [
         {"src": "原文术语", "dst": "定稿译名", "info": "备注"}
       ]
     })
     ```
     由 Python 后端自动与作品 `glossary.json` 比对去重、原子写入新增项并返回冲突对比报告（**严禁拉取全量旧词库到上下文中人工去重**）。
