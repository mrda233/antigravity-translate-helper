# -*- coding: utf-8 -*-
"""Zero-dependency stdio MCP Server for antigravity-translate-helper (SEP-1865 MCP App).

Engineering red lines:
- Pure Python standard library only.
- Expose ONLY 1 model-visible tool (`translate_job_run`) to minimize standing token cost.
- All dashboard, style-guide, work-project, launch-preset, ping, retry, export, and
  external API tools are app-only (`_meta.ui.visibility = ["app"]`), invisible to the model.
- Every tool name is strictly <= 20 chars so registered full name
  `mcp_antigravity-translate-helper_tr_<name>` stays <= 60 chars (hard limit <= 64).
- Pure in-memory `LAST_UI_PING_TS` heartbeat (never written to disk) prevents stale sidebar
  presets from being silently injected when the sidebar is closed/inactive (> 25s).
- Strict <= 32 KB payload guard on `translate_job_run` responses.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PLUGIN_ROOT_DEFAULT = Path(__file__).resolve().parent
if str(PLUGIN_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT_DEFAULT))

from translator_engine import (  # noqa: E402
    MAX_PAYLOAD_BYTES,
    TranslatorEngine,
    enforce_payload_limit,
    merge_glossary,
    parse_glossary,
)

APP_URI = "ui://translate-helper/app.html"
SERVER_INFO = {"name": "antigravity-translate-helper", "version": "0.2.0"}
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

# Pure in-memory UI heartbeat timestamp (never persisted to disk)
LAST_UI_PING_TS: float = 0.0
UI_PING_TTL_SEC: float = 25.0

LLM_TOOL_META: Dict[str, Any] = {
    "ui": {
        "resourceUri": APP_URI,
    },
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "翻译助手"},
            {"type": "global", "title": "翻译助手"},
        ]
    },
}

APP_ONLY_META: Dict[str, Any] = {
    "ui": {
        "visibility": ["app"],
    }
}


def _configure_stdio_utf8() -> None:
    """Ensure UTF-8 stdio on Windows so CJK payloads never fail with GBK encoding errors."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _tool_result(
    payload: Dict[str, Any],
    *,
    apply_32kb_guard: bool = False,
    overflow_dir: Optional[Path] = None,
    is_error: bool = False,
    include_structured: bool = True,
) -> Dict[str, Any]:
    data = payload
    if apply_32kb_guard:
        data = enforce_payload_limit(
            payload,
            limit_bytes=MAX_PAYLOAD_BYTES,
            overflow_dir=overflow_dir,
        )
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    res: Dict[str, Any] = {
        "content": [{"type": "text", "text": text}],
    }
    if include_structured:
        res["structuredContent"] = data
    if is_error:
        res["isError"] = True
    return res


class TranslateMCPServer:
    """JSON-RPC 2.0 stdio MCP server wrapping TranslatorEngine."""

    def __init__(
        self,
        plugin_root: Optional[Path | str] = None,
        data_dir: Optional[Path | str] = None,
    ) -> None:
        self.plugin_root = Path(plugin_root).resolve() if plugin_root else PLUGIN_ROOT_DEFAULT
        resolved_data = Path(data_dir).resolve() if data_dir else (self.plugin_root / "PLUGIN_DATA")
        self.engine = TranslatorEngine(data_dir=resolved_data)
        self._stdout_lock = threading.Lock()
        self._last_ui_ping_ts: float = 0.0

    def is_ui_alive(self, now: Optional[float] = None) -> bool:
        """Check whether the sidebar UI has sent a ping within UI_PING_TTL_SEC (25s)."""
        if self._last_ui_ping_ts <= 0.0:
            return False
        cur = time.time() if now is None else float(now)
        return (cur - self._last_ui_ping_ts) <= UI_PING_TTL_SEC

    def _get_html_path(self) -> Path:
        env_override = os.environ.get("TRANSLATE_HELPER_APP_HTML", "").strip()
        if env_override:
            return Path(env_override).resolve()
        return self.plugin_root / "ui" / "translator_app.html"

    # --- Tool Schemas (every name <= 20 chars, full registered name <= 60 chars) ---

    def list_tools_payload(self) -> List[Dict[str, Any]]:
        return [
            # ---------------------------------------------------------------
            # The ONLY model-visible tool
            # ---------------------------------------------------------------
            {
                "name": "translate_job_run",
                "title": "翻译助手 (Translate Job Runner)",
                "description": (
                    "Unified entry point for long-text Galgame/light-novel translation workflows. "
                    "Actions: list_style_guides, list_projects, init_sample, apply_style_guides, "
                    "save_rules, pilot_step, approve_pilot, translate_step, get_status, export_text, "
                    "sync_glossary_diff. Omit action to open the dashboard panel."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "list_style_guides",
                                "list_projects",
                                "init_sample",
                                "apply_style_guides",
                                "save_rules",
                                "pilot_step",
                                "approve_pilot",
                                "translate_step",
                                "get_status",
                                "export_text",
                                "sync_glossary_diff",
                                "open_panel",
                            ],
                            "description": "Workflow action to execute. Defaults to open_panel when omitted.",
                        },
                        "project_id": {"type": "string", "description": "Translation job ID."},
                        "work_project_id": {"type": "string", "description": "Work-level project archive ID."},
                        "source_path": {
                            "type": "string",
                            "description": "Optional source text file path for init_sample (auto-reads sidebar launch preset if omitted).",
                        },
                        "guide_path": {"type": "string", "description": "Optional authoritative style guide file path."},
                        "guide_text": {"type": "string", "description": "Optional authoritative style guide markdown text."},
                        "style_guide_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional global style guide preset IDs to inject.",
                        },
                        "glossary_path": {"type": "string", "description": "Optional glossary file path (JSON/TSV)."},
                        "ignore_stale_preset": {
                            "type": "boolean",
                            "description": "Set true to ignore a stale sidebar preset after user confirmation.",
                        },
                        "use_stale_preset": {
                            "type": "boolean",
                            "description": "Set true to reuse a stale sidebar preset after user confirmation.",
                        },
                        "auto_extract": {
                            "type": "boolean",
                            "description": "Set true to allow model auto-extraction when no style guide is provided.",
                        },
                        "target_chars": {"type": "integer", "description": "Target characters per chunk (default 2400 for agent, 3000 for external)."},
                        "max_chars": {"type": "integer", "description": "Max characters per chunk (default 3000 for agent, 4200 for external)."},
                        "chunks_per_volume": {"type": "integer", "description": "Chunks per volume (default 18)."},
                        "source_lang": {"type": "string", "description": "Source language code (default ja)."},
                        "target_lang": {"type": "string", "description": "Target language code (default zh-CN)."},
                        "style_summary": {"type": "string", "description": "Short style summary for save_rules."},
                        "style_guide_md": {"type": "string", "description": "Markdown style guide for save_rules."},
                        "characters": {
                            "type": "string",
                            "description": "Optional JSON array string of character objects for save_rules.",
                        },
                        "glossary": {
                            "type": "string",
                            "description": "Optional JSON array string of glossary objects for save_rules.",
                        },
                        "glossary_diff": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Newly extracted/revised glossary entries for sync_glossary_diff.",
                        },
                        "overwrite_conflicts": {
                            "type": "boolean",
                            "description": "Overwrite conflicting dst terms during sync_glossary_diff (default false).",
                        },
                        "chunk_id": {"type": "string", "description": "Chunk ID for pilot_step or translate_step."},
                        "translated_text": {"type": "string", "description": "Translated text to save for chunk_id."},
                        "mode": {"type": "string", "enum": ["representative", "sequential", "high_dialogue"], "description": "Pilot chunk selection mode."},
                        "count": {"type": "integer", "description": "Number of pilot chunks."},
                        "reset": {"type": "boolean", "description": "Reset pilot selection if true."},
                        "volume_index": {"type": "integer", "description": "Volume index for translate_step."},
                        "fetch_next": {
                            "type": "boolean",
                            "description": "For approve_pilot: set true to immediately fetch the next pending chunk in short-tail direct mode.",
                        },
                        "exemplar_chunk_id": {
                            "type": "string",
                            "description": "Optional chunk_id to lock as exemplar during approve_pilot.",
                        },
                        "include_style_guide": {
                            "type": "boolean",
                            "description": "For translate_step first call (chunk_id omitted): set false to skip repeating style_guide_md when already in context.",
                        },
                        "heal_stalled": {"type": "boolean", "description": "Heal stalled in_progress chunks on get_status."},
                        "output_path": {"type": "string", "description": "Output file path for export_text."},
                        "include_anchors": {"type": "boolean", "description": "Include unfinished chunk anchors on export_text."},
                    },
                },
                "_meta": LLM_TOOL_META,
            },
            # ---------------------------------------------------------------
            # App-only private tools (visibility: ["app"], 0 model tokens)
            # ---------------------------------------------------------------
            {
                "name": "app_ping",
                "description": "Refresh pure in-memory UI heartbeat timestamp (never writes disk).",
                "inputSchema": {"type": "object", "properties": {}},
                "_meta": APP_ONLY_META,
            },
            {
                "name": "app_guides",
                "description": "Manage global style guide library (list/get/save/delete).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "get", "save", "delete"]},
                        "guide_id": {"type": "string"},
                        "include_content": {"type": "boolean"},
                        "guide": {"type": "object"},
                    },
                    "required": ["action"],
                },
                "_meta": APP_ONLY_META,
            },
            {
                "name": "app_projects",
                "description": "Manage work-level project archives and glossaries (list/get/save/delete/import_glossary/parse_glossary/save_glossary).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["list", "get", "save", "delete", "import_glossary", "parse_glossary", "save_glossary"],
                        },
                        "project_id": {"type": "string"},
                        "project": {"type": "object"},
                        "raw_content": {"type": "string"},
                        "format_hint": {"type": "string"},
                        "glossary": {"type": "array", "items": {"type": "object"}},
                    },
                    "required": ["action"],
                },
                "_meta": APP_ONLY_META,
            },
            {
                "name": "app_launch",
                "description": "Manage launch preset draft, native source file picker, clear selection, and compose copyable guide text.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["get", "save", "clear", "compose", "pick_file"]},
                        "preset": {"type": "object"},
                        "include_glossary": {"type": "boolean"},
                    },
                    "required": ["action"],
                },
                "_meta": APP_ONLY_META,
            },
            {
                "name": "app_jobs",
                "description": "Manage active translation jobs, abnormal retry marking, external auto-translation flywheel, export/import, and job glossary sync.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "list",
                                "list_jobs",
                                "detail",
                                "get_rules",
                                "save_guide",
                                "import_glossary",
                                "save_glossary",
                                "mark_retry",
                                "queue_retry",
                                "ext_start_new",
                                "ext_translate",
                                "ext_cancel",
                                "ext_task",
                                "get_exemplar",
                                "save_exemplar",
                                "set_exemplar",
                                "chunk_page",
                                "chunk_detail",
                                "save_chunk",
                                "export",
                                "export_terms",
                                "import_fixes",
                                "open_job_dir",
                                "delete_job",
                            ],
                        },
                        "project_id": {"type": "string"},
                        "open_root": {"type": "boolean"},
                        "delete_all": {"type": "boolean"},
                        "chunk_ids": {"type": "array", "items": {"type": "string"}},
                        "mark_all_abnormal": {"type": "boolean"},
                        "split_half": {"type": "boolean"},
                        "harmless_hint": {"type": "boolean"},
                        "api_id": {"type": "string"},
                        "api_profile_id": {"type": "string"},
                        "lead_api_id": {"type": "string"},
                        "execution_mode": {"type": "string", "enum": ["concurrent", "epoch"]},
                        "concurrency": {"type": "integer"},
                        "scope": {"type": "string", "enum": ["pending", "abnormal", "pilot_only", "custom"]},
                        "use_exemplar": {"type": "boolean"},
                        "epoch_max_chunks": {"type": "integer"},
                        "epoch_max_chars": {"type": "integer"},
                        "epoch_max_lanes": {"type": "integer"},
                        "source_path": {"type": "string"},
                        "guide_path": {"type": "string"},
                        "guide_text": {"type": "string"},
                        "style_guide_ids": {"type": "array", "items": {"type": "string"}},
                        "work_project_id": {"type": "string"},
                        "supplementary_guide": {"type": "string"},
                        "glossary_path": {"type": "string"},
                        "target_chars": {"type": "integer"},
                        "max_chars": {"type": "integer"},
                        "chunks_per_volume": {"type": "integer"},
                        "source_lang": {"type": "string"},
                        "target_lang": {"type": "string"},
                        "chunk_id": {"type": "string"},
                        "translated_text": {"type": "string"},
                        "page": {"type": "integer"},
                        "page_size": {"type": "integer"},
                        "filter_mode": {"type": "string", "enum": ["all", "abnormal"]},
                        "task_id": {"type": "string"},
                        "output_path": {"type": "string"},
                        "include_anchors": {"type": "boolean"},
                        "file_path": {"type": "string"},
                        "markdown_text": {"type": "string"},
                        "raw_content": {"type": "string"},
                        "format_hint": {"type": "string"},
                        "glossary": {"type": "array", "items": {"type": "object"}},
                        "sync_to_project": {"type": "boolean"},
                    },
                    "required": ["action"],
                },
                "_meta": APP_ONLY_META,
            },
            {
                "name": "app_apis",
                "description": "Manage external OpenAI-compatible API profiles and run 15s connectivity tests.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "save", "delete", "test"]},
                        "profile": {"type": "object"},
                        "profile_id": {"type": "string"},
                        "profile_payload": {"type": "object"},
                        "timeout_sec": {"type": "number"},
                    },
                    "required": ["action"],
                },
                "_meta": APP_ONLY_META,
            },
        ]

    # --- LLM Tool Router ---

    def tool_translate_job_run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action") or "open_panel").strip()
        overflow_dir = self.engine.data_dir / "overflow"

        if action == "open_panel":
            payload = {
                "action": "open_panel",
                "ready": True,
                "job_count": len(self.engine.list_jobs()),
            }
            return _tool_result(payload, include_structured=False)

        if action == "list_style_guides":
            guides = self.engine.list_style_guides(include_content=False)
            payload = {
                "action": "list_style_guides",
                "count": len(guides),
                "style_guides": [
                    {
                        "id": g["id"],
                        "name": g["name"],
                        "summary": g["summary"],
                        "chars": g["chars"],
                    }
                    for g in guides
                ],
            }
            return _tool_result(payload, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "list_projects":
            projects = self.engine.list_work_projects()
            payload = {
                "action": "list_projects",
                "count": len(projects),
                "projects": projects,
            }
            return _tool_result(payload, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "apply_style_guides":
            project_id = args.get("project_id")
            if not project_id:
                raise ValueError("apply_style_guides requires project_id.")
            raw_ids = args.get("style_guide_ids")
            if isinstance(raw_ids, str):
                raw_ids = (
                    json.loads(raw_ids)
                    if raw_ids.strip().startswith("[")
                    else [s.strip() for s in raw_ids.split(",") if s.strip()]
                )
            res = self.engine.apply_style_guides(
                project_id=str(project_id),
                style_guide_ids=list(raw_ids or []),
            )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action in ("init_sample", "init"):
            source_path = args.get("source_path")
            raw_ids = args.get("style_guide_ids")
            if isinstance(raw_ids, str) and raw_ids.strip():
                raw_ids = (
                    json.loads(raw_ids)
                    if raw_ids.strip().startswith("[")
                    else [s.strip() for s in raw_ids.split(",") if s.strip()]
                )
            auto_extract_arg = args.get("auto_extract")
            if auto_extract_arg is not None:
                auto_extract_arg = bool(auto_extract_arg)
            res = self.engine.init_sample(
                source_path=str(source_path) if source_path is not None else None,
                project_id=args.get("project_id"),
                guide_path=args.get("guide_path"),
                guide_text=args.get("guide_text"),
                style_guide_ids=list(raw_ids) if raw_ids else None,
                work_project_id=args.get("work_project_id"),
                glossary_path=args.get("glossary_path"),
                target_chars=int(args["target_chars"]) if args.get("target_chars") is not None else None,
                max_chars=int(args["max_chars"]) if args.get("max_chars") is not None else None,
                chunks_per_volume=int(args["chunks_per_volume"]) if args.get("chunks_per_volume") is not None else None,
                source_lang=str(args.get("source_lang", "ja")),
                target_lang=str(args.get("target_lang", "zh-CN")),
                ui_alive=self.is_ui_alive(),
                ignore_stale_preset=bool(args.get("ignore_stale_preset", False)),
                use_stale_preset=bool(args.get("use_stale_preset", False)),
                auto_extract=auto_extract_arg,
            )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "save_rules":
            project_id = args.get("project_id")
            if not project_id:
                raise ValueError("save_rules requires project_id.")
            raw_chars = args.get("characters")
            if isinstance(raw_chars, str) and raw_chars.strip():
                raw_chars = json.loads(raw_chars)
            raw_gloss = args.get("glossary")
            if isinstance(raw_gloss, str) and raw_gloss.strip():
                raw_gloss = json.loads(raw_gloss)
            res = self.engine.save_rules(
                project_id=str(project_id),
                style_summary=str(args.get("style_summary") or ""),
                characters=raw_chars,
                glossary=raw_gloss,
                style_guide_md=args.get("style_guide_md"),
                source_lang=args.get("source_lang"),
                target_lang=args.get("target_lang"),
            )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "pilot_step":
            project_id = args.get("project_id")
            if not project_id:
                raise ValueError("pilot_step requires project_id.")
            res = self.engine.pilot_step(
                project_id=str(project_id),
                chunk_id=args.get("chunk_id"),
                translated_text=args.get("translated_text"),
                mode=args.get("mode"),
                count=int(args.get("count", 3)),
                reset=bool(args.get("reset", False)),
            )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "approve_pilot":
            project_id = args.get("project_id")
            if not project_id:
                raise ValueError("approve_pilot requires project_id.")
            res = self.engine.approve_pilot(
                str(project_id),
                fetch_next=bool(args.get("fetch_next", False)),
                exemplar_chunk_id=args.get("exemplar_chunk_id"),
            )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "translate_step":
            project_id = args.get("project_id")
            if not project_id:
                raise ValueError("translate_step requires project_id.")
            res = self.engine.translate_step(
                project_id=str(project_id),
                volume_index=int(args.get("volume_index", 0)),
                chunk_id=args.get("chunk_id"),
                translated_text=args.get("translated_text"),
                include_style_guide=bool(args.get("include_style_guide", True)),
            )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "get_status":
            project_id = args.get("project_id")
            if not project_id:
                res = {"jobs": self.engine.list_jobs()}
            else:
                res = self.engine.get_status(
                    project_id=str(project_id),
                    heal_stalled=bool(args.get("heal_stalled", True)),
                )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "export_text":
            project_id = args.get("project_id")
            if not project_id:
                raise ValueError("export_text requires project_id.")
            out_path = args.get("output_path")
            if not out_path:
                out_path = str(self.engine.jobs_dir / str(project_id) / f"{project_id}_translated.txt")
            res = self.engine.export_text(
                project_id=str(project_id),
                output_path=out_path,
                include_anchors=bool(args.get("include_anchors", True)),
            )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        if action == "sync_glossary_diff":
            raw_diff = args.get("glossary_diff")
            if raw_diff is None:
                raw_diff = args.get("glossary")
            if isinstance(raw_diff, str) and raw_diff.strip():
                raw_diff = json.loads(raw_diff)
            if not isinstance(raw_diff, list):
                raise ValueError("sync_glossary_diff requires glossary_diff (JSON array of term objects).")
            res = self.engine.sync_glossary_diff(
                entries=raw_diff,
                project_id=args.get("project_id"),
                work_project_id=args.get("work_project_id"),
                overwrite_conflicts=bool(args.get("overwrite_conflicts", False)),
            )
            return _tool_result(res, apply_32kb_guard=True, overflow_dir=overflow_dir, include_structured=False)

        raise ValueError(f"Unsupported translate_job_run action: {action}")

    # --- Consolidated App-Only Private Tool Handlers ---

    def tool_app_ping(self, args: Dict[str, Any]) -> Dict[str, Any]:
        global LAST_UI_PING_TS
        now = time.time()
        self._last_ui_ping_ts = now
        LAST_UI_PING_TS = now
        return _tool_result({"ok": True, "ts": now, "ttl_sec": UI_PING_TTL_SEC})

    def tool_app_guides(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action") or "list").strip()
        if action == "list":
            include_content = bool(args.get("include_content", False))
            return _tool_result({"style_guides": self.engine.list_style_guides(include_content=include_content)})
        if action == "get":
            guide = self.engine.get_style_guide(str(args["guide_id"]))
            return _tool_result({"guide": guide})
        if action == "save":
            saved = self.engine.save_global_style_guide(dict(args["guide"]))
            return _tool_result(
                {
                    "guide": saved,
                    "style_guides": self.engine.list_style_guides(include_content=False),
                }
            )
        if action == "delete":
            res = self.engine.delete_global_style_guide(str(args["guide_id"]))
            return _tool_result(
                {
                    **res,
                    "style_guides": self.engine.list_style_guides(include_content=False),
                }
            )
        raise ValueError(f"Unsupported app_guides action: {action}")

    def tool_app_projects(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action") or "list").strip()
        if action == "list":
            return _tool_result({"projects": self.engine.list_work_projects()})
        if action == "get":
            proj = self.engine.get_work_project(str(args["project_id"]))
            return _tool_result({"project": proj})
        if action == "save":
            saved = self.engine.save_work_project(dict(args["project"]))
            return _tool_result({"project": saved, "projects": self.engine.list_work_projects()})
        if action == "delete":
            res = self.engine.delete_work_project(str(args["project_id"]))
            return _tool_result({**res, "projects": self.engine.list_work_projects()})
        if action == "import_glossary":
            res = self.engine.import_work_glossary(
                work_id=str(args["project_id"]),
                raw_content=str(args["raw_content"]),
                format_hint=str(args.get("format_hint") or "auto"),
            )
            return _tool_result({**res, "projects": self.engine.list_work_projects()})
        if action == "parse_glossary":
            incoming = parse_glossary(
                str(args.get("raw_content") or ""),
                format_hint=str(args.get("format_hint") or "auto"),
            )
            base_glossary = list(args.get("glossary") or [])
            merged, added, updated = merge_glossary(base_glossary, incoming)
            return _tool_result({
                "parsed": len(incoming),
                "added": added,
                "updated": updated,
                "total": len(merged),
                "glossary": merged,
            })
        if action == "save_glossary":
            res = self.engine.save_work_glossary(
                work_id=str(args["project_id"]),
                glossary=list(args.get("glossary") or []),
            )
            return _tool_result({**res, "projects": self.engine.list_work_projects()})
        raise ValueError(f"Unsupported app_projects action: {action}")

    def tool_app_launch(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action") or "get").strip()
        if action == "get":
            preset = self.engine.get_launch_preset()
            meta = self.engine.inspect_source_path(preset.get("source_path", ""))
            return _tool_result(
                {
                    "preset": preset,
                    "has_preset": self.engine.has_active_launch_preset(preset),
                    "exists": meta["exists"],
                    "file_name": meta["file_name"],
                    "size_bytes": meta["size_bytes"],
                }
            )
        if action == "save":
            saved = self.engine.save_launch_preset(dict(args.get("preset") or {}))
            preset = self.engine.get_launch_preset()
            return _tool_result(
                {
                    "preset": preset,
                    "has_preset": self.engine.has_active_launch_preset(preset),
                    "exists": saved["exists"],
                    "file_name": saved["file_name"],
                    "size_bytes": saved["size_bytes"],
                }
            )
        if action == "clear":
            self.engine.clear_launch_preset()
            preset = self.engine.get_launch_preset()
            return _tool_result(
                {
                    "preset": preset,
                    "has_preset": False,
                    "exists": False,
                    "file_name": "",
                    "size_bytes": 0,
                }
            )
        if action == "pick_file":
            return _tool_result(self.engine.pick_source_file())
        if action == "compose":
            include_glossary = bool(args.get("include_glossary", False))
            preset_override = args.get("preset")
            res = self.engine.compose_launch_guide(
                preset=dict(preset_override) if isinstance(preset_override, dict) else None,
                include_glossary=include_glossary,
            )
            return _tool_result(res)
        raise ValueError(f"Unsupported app_launch action: {action}")

    def tool_app_jobs(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action") or "list").strip()
        if action in ("list", "list_jobs"):
            return _tool_result({"jobs": self.engine.list_jobs()})
        if action == "open_job_dir":
            res = self.engine.open_job_dir(
                project_id=args.get("project_id"),
                open_root=bool(args.get("open_root", False)),
            )
            return _tool_result(res)
        if action == "delete_job":
            res = self.engine.delete_job(
                project_id=args.get("project_id"),
                delete_all=bool(args.get("delete_all", False)),
            )
            return _tool_result({**res, "jobs": self.engine.list_jobs()})
        if action == "detail":
            return _tool_result(self.engine.get_job_detail(str(args["project_id"])))
        if action == "get_rules":
            return _tool_result(self.engine.get_rules(str(args["project_id"])))
        if action == "save_guide":
            res = self.engine.save_style_guide(
                project_id=str(args["project_id"]),
                markdown_text=str(args["markdown_text"]),
                source="user_provided",
            )
            return _tool_result(res)
        if action == "import_glossary":
            res = self.engine.import_glossary(
                project_id=str(args["project_id"]),
                raw_content=str(args["raw_content"]),
                format_hint=str(args.get("format_hint") or "auto"),
                sync_to_project=bool(args.get("sync_to_project", True)),
            )
            return _tool_result(res)
        if action == "save_glossary":
            res = self.engine.save_job_glossary(
                project_id=str(args["project_id"]),
                glossary=list(args.get("glossary") or []),
                sync_to_project=bool(args.get("sync_to_project", True)),
            )
            return _tool_result(res)
        if action == "mark_retry":
            res = self.engine.mark_retry(
                project_id=str(args["project_id"]),
                chunk_ids=args.get("chunk_ids"),
                mark_all_abnormal=bool(args.get("mark_all_abnormal", False)),
            )
            return _tool_result(res)
        if action == "queue_retry":
            res = self.engine.queue_retry(
                project_id=str(args["project_id"]),
                chunk_ids=args.get("chunk_ids") or [],
                split_half=bool(args.get("split_half", False)),
                harmless_hint=bool(args.get("harmless_hint", False)),
            )
            return _tool_result(res)
        if action == "ext_start_new":
            res = self.engine.start_new_external_job(
                source_path=args.get("source_path"),
                project_id=args.get("project_id"),
                guide_path=args.get("guide_path"),
                guide_text=args.get("guide_text"),
                style_guide_ids=args.get("style_guide_ids"),
                work_project_id=args.get("work_project_id"),
                supplementary_guide=args.get("supplementary_guide"),
                glossary_path=args.get("glossary_path"),
                target_chars=int(args.get("target_chars", 3000)),
                max_chars=int(args.get("max_chars", 4200)),
                chunks_per_volume=int(args.get("chunks_per_volume", 18)),
                source_lang=str(args.get("source_lang") or "ja"),
                target_lang=str(args.get("target_lang") or "zh-CN"),
                api_id=args.get("api_id"),
                api_profile_id=args.get("api_profile_id"),
                lead_api_id=args.get("lead_api_id"),
                execution_mode=str(args.get("execution_mode") or "concurrent"),
                concurrency=int(args.get("concurrency", 3)),
                scope=str(args.get("scope") or "pending"),
                use_exemplar=args.get("use_exemplar"),
                epoch_max_chunks=int(args.get("epoch_max_chunks", 8)),
                epoch_max_chars=int(args.get("epoch_max_chars", 30000)),
                epoch_max_lanes=int(args.get("epoch_max_lanes") or 1),
            )
            return _tool_result(res)
        if action == "ext_translate":
            eff_api = args.get("api_id") or args.get("api_profile_id")
            res = self.engine.start_external_translate(
                project_id=str(args["project_id"]),
                chunk_ids=args.get("chunk_ids"),
                api_profile_id=eff_api,
                execution_mode=str(args.get("execution_mode") or "concurrent"),
                concurrency=int(args.get("concurrency", 3)),
                scope=args.get("scope"),
                lead_api_id=args.get("lead_api_id"),
                use_exemplar=args.get("use_exemplar"),
                epoch_max_chunks=int(args.get("epoch_max_chunks", 8)),
                epoch_max_chars=int(args.get("epoch_max_chars", 30000)),
                epoch_max_lanes=int(args.get("epoch_max_lanes") or 1),
            )
            return _tool_result(res)
        if action == "ext_cancel":
            res = self.engine.cancel_external_task(
                task_id=args.get("task_id"),
                project_id=args.get("project_id"),
            )
            return _tool_result(res)
        if action == "ext_task":
            return _tool_result(self.engine.get_external_task_status(str(args["task_id"])))
        if action == "get_exemplar":
            res = self.engine.get_exemplar_preview(str(args["project_id"]))
            return _tool_result(res)
        if action == "save_exemplar":
            res = self.engine.save_exemplar_translation(
                project_id=str(args["project_id"]),
                translated_text=str(args.get("translated_text") or ""),
                chunk_id=args.get("chunk_id"),
            )
            return _tool_result(res)
        if action == "set_exemplar":
            res = self.engine.set_exemplar_chunk(
                project_id=str(args["project_id"]),
                chunk_id=str(args["chunk_id"]),
            )
            return _tool_result(res)
        if action == "chunk_page":
            res = self.engine.get_chunk_page(
                project_id=str(args["project_id"]),
                page=int(args.get("page", 1)),
                page_size=int(args.get("page_size", 100)),
                filter_mode=str(args.get("filter_mode") or "all"),
            )
            return _tool_result(res)
        if action == "chunk_detail":
            res = self.engine.get_chunk_detail(
                project_id=str(args["project_id"]),
                chunk_id=str(args["chunk_id"]),
            )
            return _tool_result(res)
        if action == "save_chunk":
            res = self.engine.save_chunk_translation(
                project_id=str(args["project_id"]),
                chunk_id=str(args["chunk_id"]),
                translated_text=str(args.get("translated_text") or ""),
            )
            return _tool_result(res)
        if action == "export":
            project_id = str(args["project_id"])
            out_path = args.get("output_path")
            if not out_path:
                out_path = str(self.engine.jobs_dir / project_id / f"{project_id}_exported.txt")
            res = self.engine.export_text(
                project_id=project_id,
                output_path=out_path,
                include_anchors=bool(args.get("include_anchors", True)),
            )
            return _tool_result(res)
        if action == "export_terms":
            res = self.engine.export_discovered_terms(str(args["project_id"]))
            return _tool_result(res)
        if action == "import_fixes":
            res = self.engine.import_manual_fixes(
                project_id=str(args["project_id"]),
                file_path=str(args["file_path"]),
            )
            return _tool_result(res)
        raise ValueError(f"Unsupported app_jobs action: {action}")

    def tool_app_apis(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action") or "list").strip()
        if action == "list":
            return _tool_result({"external_apis": self.engine.get_api_configs()})
        if action == "save":
            saved = self.engine.save_api_config(dict(args["profile"]))
            return _tool_result({"profile": saved, "external_apis": self.engine.get_api_configs()})
        if action == "delete":
            res = self.engine.delete_api_config(str(args["profile_id"]))
            return _tool_result({**res, "external_apis": self.engine.get_api_configs()})
        if action == "test":
            timeout_sec = float(args.get("timeout_sec", 15.0))
            res = self.engine.test_external_api(
                dict(args["profile_payload"]),
                timeout_sec=min(15.0, timeout_sec),
            )
            return _tool_result(res)
        raise ValueError(f"Unsupported app_apis action: {action}")

    # --- JSON-RPC Message Dispatch ---

    def process_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no id and must not receive a response
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {
                        "tools": {},
                        "resources": {},
                    },
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": APP_URI,
                            "name": "Translate Helper App",
                            "description": "Sidebar UI for launch presets, dual-layer style guides, work glossaries, and fallback.",
                            "mimeType": "text/html;profile=mcp-app",
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }

        if method == "resources/read":
            uri = params.get("uri")
            if uri != APP_URI:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
                }
            html_path = self._get_html_path()
            if not html_path.is_file():
                html_text = (
                    "<!doctype html><html><body>"
                    "<h3>antigravity-translate-helper</h3>"
                    "<p>UI file not yet built: ui/translator_app.html</p>"
                    "</body></html>"
                )
            else:
                html_text = html_path.read_text(encoding="utf-8")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": APP_URI,
                            "mimeType": "text/html;profile=mcp-app",
                            "text": html_text,
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools_payload()}}

        if method == "tools/call":
            name = str(params.get("name") or "")
            args = params.get("arguments") or {}
            dispatch = {
                "translate_job_run": self.tool_translate_job_run,
                "app_ping": self.tool_app_ping,
                "app_guides": self.tool_app_guides,
                "app_projects": self.tool_app_projects,
                "app_launch": self.tool_app_launch,
                "app_jobs": self.tool_app_jobs,
                "app_apis": self.tool_app_apis,
            }
            handler = dispatch.get(name)
            if handler is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            try:
                res = handler(args)
                return {"jsonrpc": "2.0", "id": req_id, "result": res}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def send_message(self, msg: Dict[str, Any]) -> None:
        line = json.dumps(msg, ensure_ascii=False)
        with self._stdout_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def serve_forever(self) -> None:
        _configure_stdio_utf8()
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.process_message(msg)
            if resp is not None:
                self.send_message(resp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Antigravity Translate Helper MCP App Server")
    parser.add_argument("--plugin-root", default=str(PLUGIN_ROOT_DEFAULT))
    parser.add_argument("--data-dir", default=None)
    args, _ = parser.parse_known_args()

    server = TranslateMCPServer(plugin_root=args.plugin_root, data_dir=args.data_dir)
    server.serve_forever()


if __name__ == "__main__":
    main()
