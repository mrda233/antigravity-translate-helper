"""Unit & stdio integration tests for mcp_server.py (consolidated app_* + dual-layer presets)."""

from __future__ import annotations

import http.server
import json
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mcp_server  # noqa: E402
import translator_engine  # noqa: E402
from mcp_server import APP_URI, TranslateMCPServer  # noqa: E402


class _MockAPIHandler(http.server.BaseHTTPRequestHandler):
    delay_sec = 0.0

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.__class__.delay_sec > 0:
            time.sleep(self.__class__.delay_sec)
        resp = {
            "choices": [{"message": {"role": "assistant", "content": "OK_MOCK_TRANSLATION"}}],
        }
        body = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class TestMCPServerProtocolAndRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http_server = _ThreadingServer(("127.0.0.1", 0), _MockAPIHandler)
        cls.port = cls.http_server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"
        cls.thread = threading.Thread(target=cls.http_server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http_server.shutdown()
        cls.http_server.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.server = TranslateMCPServer(
            plugin_root=ROOT_DIR,
            data_dir=self.root / "PLUGIN_DATA",
        )
        self.src_file = self.root / "demo.txt"
        self.src_file.write_text(
            "【妃愛】\n「お兄ちゃん、おはよう！」\n\n【華乃】\n「こんにちは、先輩。」\n" * 20,
            encoding="utf-8",
        )
        _MockAPIHandler.delay_sec = 0.0

    def tearDown(self):
        self.tmp.cleanup()

    def _call(self, name: str, arguments: dict | None = None) -> dict:
        resp = self.server.process_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        )
        self.assertIsNotNone(resp)
        self.assertIn("result", resp)
        return resp["result"]

    def _payload(self, res: dict) -> dict:
        return json.loads(res["content"][0]["text"])

    def test_single_llm_tool_visibility_and_name_length_red_lines(self):
        resp = self.server.process_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tools = resp["result"]["tools"]

        model_visible = []
        app_only = []
        prefix = "mcp_antigravity-translate-helper_tr_"
        self.assertEqual(len(prefix), 36)

        for t in tools:
            name = t["name"]
            self.assertLessEqual(len(name), 20, f"Tool name exceeds 20 chars: {name}")
            full_name = prefix + name
            self.assertLessEqual(len(full_name), 60, f"Registered tool name exceeds 60 chars: {full_name}")
            self.assertLessEqual(len(full_name), 64, f"Registered tool name exceeds 64 chars: {full_name}")

            vis = t.get("_meta", {}).get("ui", {}).get("visibility")
            if vis == ["app"]:
                app_only.append(name)
            else:
                model_visible.append(name)

        self.assertEqual(model_visible, ["translate_job_run"])
        self.assertEqual(
            set(app_only),
            {"app_ping", "app_guides", "app_projects", "app_launch", "app_jobs", "app_apis"},
        )

        # Verify entrypoint metadata on translate_job_run
        llm_tool = next(t for t in tools if t["name"] == "translate_job_run")
        self.assertEqual(llm_tool["_meta"]["ui"]["resourceUri"], APP_URI)
        ep_types = {e["type"] for e in llm_tool["_meta"]["com.google.antigravity/ui"]["entrypoints"]}
        self.assertEqual(ep_types, {"aux_pane", "global"})

    def test_resources_list_and_read(self):
        rlist = self.server.process_message({"jsonrpc": "2.0", "id": 2, "method": "resources/list"})
        res_items = rlist["result"]["resources"]
        self.assertEqual(len(res_items), 1)
        self.assertEqual(res_items[0]["uri"], APP_URI)
        self.assertEqual(res_items[0]["mimeType"], "text/html;profile=mcp-app")

        rread = self.server.process_message(
            {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": APP_URI}}
        )
        content = rread["result"]["contents"][0]
        self.assertEqual(content["mimeType"], "text/html;profile=mcp-app")
        self.assertIn("<html", content["text"].lower())

    def test_translate_job_run_full_routing_and_32kb_guard(self):
        panel = self._call("translate_job_run", {})
        self.assertNotIn("structuredContent", panel)
        self.assertEqual(self._payload(panel)["action"], "open_panel")

        init_res = self._call(
            "translate_job_run",
            {
                "action": "init_sample",
                "source_path": str(self.src_file),
                "project_id": "mcp_demo",
                "guide_text": "# 规范\n妃愛→妃爱，称主角哥哥。\n",
                "target_chars": 400,
                "max_chars": 600,
            },
        )
        self.assertFalse(init_res.get("isError", False))
        self.assertNotIn("structuredContent", init_res)
        self.assertEqual(self._payload(init_res)["guide_source"], "user_provided")

        save_res = self._call(
            "translate_job_run",
            {
                "action": "save_rules",
                "project_id": "mcp_demo",
                "style_summary": "轻快口语风",
                "characters": [{"source_name": "妃愛", "target_name": "妃爱", "locked": True}],
                "glossary": [{"src": "妃愛", "dst": "妃爱", "info": "妹妹"}],
            },
        )
        self.assertEqual(self._payload(save_res)["next_action"], "wait_user_confirm_and_switch_model")

        p0 = self._call("translate_job_run", {"action": "pilot_step", "project_id": "mcp_demo", "count": 1})
        p0_data = self._payload(p0)
        cid0 = p0_data["chunk_id"]
        p1 = self._call(
            "translate_job_run",
            {
                "action": "pilot_step",
                "project_id": "mcp_demo",
                "chunk_id": cid0,
                "translated_text": p0_data["source_text"].replace("お兄ちゃん", "哥哥"),
            },
        )
        self.assertEqual(self._payload(p1)["next_action"], "pilot_ready_for_review")
        app_res = self._call("translate_job_run", {"action": "approve_pilot", "project_id": "mcp_demo"})
        self.assertIn(cid0, self._payload(app_res)["promoted_chunk_ids"])

        st0 = self._call("translate_job_run", {"action": "translate_step", "project_id": "mcp_demo", "volume_index": 0})
        self.assertEqual(self._payload(st0)["next_action"], "translate")
        status = self._call("translate_job_run", {"action": "get_status", "project_id": "mcp_demo"})
        self.assertIn("progress_pct", self._payload(status))

        exp = self._call("translate_job_run", {"action": "export_text", "project_id": "mcp_demo"})
        self.assertTrue(Path(self._payload(exp)["output_path"]).exists())

        # Fast-path keeps oversized user_provided init_sample <= 2 KB, while first pilot_step triggers 32 KB guard
        huge_guide = "# 巨型规范\n" + ("这是超长翻译规范内容。" * 2000)
        fast_init = self._call(
            "translate_job_run",
            {
                "action": "init_sample",
                "source_path": str(self.src_file),
                "project_id": "mcp_big",
                "guide_text": huge_guide,
            },
        )
        self.assertTrue(self._payload(fast_init).get("skip_save_rules"))
        self.assertLessEqual(len(fast_init["content"][0]["text"].encode("utf-8")), 2048)

        big_res = self._call(
            "translate_job_run",
            {"action": "pilot_step", "project_id": "mcp_big", "count": 1},
        )
        big_data = self._payload(big_res)
        self.assertTrue(big_data.get("truncated"))
        self.assertTrue(Path(big_data["payload_path"]).exists())
        self.assertLessEqual(len(big_res["content"][0]["text"].encode("utf-8")), 32 * 1024)

    def test_app_ping_liveness_gate_presets_and_sync_glossary_diff(self):
        # 1. Create global guide & work project via consolidated app_guides / app_projects
        self._call(
            "app_guides",
            {
                "action": "save",
                "guide": {
                    "id": "g_tone",
                    "name": "轻小说译风",
                    "summary": "自然流畅",
                    "content": "# 轻小说译风\n保持第一人称稳定。",
                },
            },
        )
        self._call(
            "app_projects",
            {
                "action": "save",
                "project": {
                    "id": "proj_alpha",
                    "name": "测试作品 Alpha",
                    "summary": "校园向",
                    "style_guide_md": "# 作品Alpha\n妃爱称主角为哥哥。",
                    "glossary": [{"src": "妃愛", "dst": "妃爱", "info": "妹妹"}],
                },
            },
        )

        # Lightweight project listing via app_projects and translate_job_run
        app_plist = self._call("app_projects", {"action": "list"})["structuredContent"]["projects"]
        self.assertEqual(len(app_plist), 1)
        self.assertNotIn("style_guide_md", app_plist[0])
        self.assertNotIn("glossary", app_plist[0])
        llm_plist = self._payload(self._call("translate_job_run", {"action": "list_projects"}))
        self.assertEqual(llm_plist["count"], 1)

        # 2. Save launch preset via app_launch
        self._call(
            "app_launch",
            {
                "action": "save",
                "preset": {
                    "global_guide_ids": ["g_tone"],
                    "project_id": "proj_alpha",
                    "supplementary_guide": "临时补充：保留尾音。",
                    "auto_extract": False,
                },
            },
        )

        # 3. Without app_ping -> preset_stale=True
        stale_res = self._payload(self._call(
            "translate_job_run",
            {"action": "init_sample", "source_path": str(self.src_file), "project_id": "job_stale_1"},
        ))
        self.assertTrue(stale_res.get("preset_stale"))
        self.assertEqual(stale_res["stale_preset_summary"]["project_id"], "proj_alpha")

        # 4. Call app_ping -> updates in-memory LAST_UI_PING_TS (no disk file created)
        ping_res = self._call("app_ping", {})["structuredContent"]
        self.assertTrue(ping_res["ok"])
        self.assertGreater(mcp_server.LAST_UI_PING_TS, 0.0)
        self.assertTrue(self.server.is_ui_alive())

        # 5. Simulate expired heartbeat (> 25s) -> preset_stale=True again
        self.server._last_ui_ping_ts = time.time() - 30.0
        self.assertFalse(self.server.is_ui_alive())
        stale_res2 = self._payload(self._call(
            "translate_job_run",
            {"action": "init_sample", "source_path": str(self.src_file), "project_id": "job_stale_2"},
        ))
        self.assertTrue(stale_res2.get("preset_stale"))

        # 6. Fresh ping -> init_sample succeeds, concatenates in order, binds glossary, clears supplementary
        self._call("app_ping", {})
        ok_init = self._payload(self._call(
            "translate_job_run",
            {"action": "init_sample", "source_path": str(self.src_file), "project_id": "job_live"},
        ))
        self.assertEqual(ok_init["guide_source"], "user_provided")
        self.assertTrue(ok_init["skip_save_rules"])
        self.assertEqual(ok_init["next_action"], "ready_for_trial")
        self.assertEqual(ok_init["work_project_id"], "proj_alpha")
        self.assertEqual(ok_init["work_glossary_bound"], 1)
        self.assertNotIn("samples", ok_init)
        self.assertNotIn("style_guide_md", ok_init)
        self.assertLessEqual(len(json.dumps(ok_init, ensure_ascii=False).encode("utf-8")), 2048)

        # First pilot_step (chunk_id=None) injects full concatenated style_guide_md once
        p1 = self._payload(self._call(
            "translate_job_run",
            {"action": "pilot_step", "project_id": "job_live", "count": 2},
        ))
        self.assertIn("保持第一人称稳定", p1["style_guide_md"])
        self.assertIn("妃爱称主角为哥哥", p1["style_guide_md"])
        self.assertIn("保留尾音", p1["style_guide_md"])

        # Supplementary cleared after one-shot consumption
        after_preset = self._call("app_launch", {"action": "get"})["structuredContent"]["preset"]
        self.assertEqual(after_preset["supplementary_guide"], "")

        # 7. sync_glossary_diff via translate_job_run
        diff = self._payload(self._call(
            "translate_job_run",
            {
                "action": "sync_glossary_diff",
                "project_id": "job_live",
                "glossary_diff": [
                    {"src": "妃愛", "dst": "妃爱", "info": "妹妹"},
                    {"src": "華乃", "dst": "华乃", "info": "学妹"},
                ],
            },
        ))
        self.assertEqual(diff["unchanged_count"], 1)
        self.assertEqual(diff["added_count"], 1)
        self.assertEqual(diff["conflict_count"], 0)
        self.assertEqual(diff["total_glossary"], 2)

        # 8. Clear preset -> awaiting_style_guide=True when auto_extract=False
        self._call("app_launch", {"action": "clear"})
        wait_res = self._payload(self._call(
            "translate_job_run",
            {"action": "init_sample", "source_path": str(self.src_file), "project_id": "job_empty"},
        ))
        self.assertTrue(wait_res.get("awaiting_style_guide"))

    def test_app_jobs_and_apis_non_blocking_external_translate(self):
        self._call(
            "translate_job_run",
            {
                "action": "init_sample",
                "source_path": str(self.src_file),
                "project_id": "app_demo",
                "auto_extract": True,
            },
        )

        sg = self._call(
            "app_jobs",
            {"action": "save_guide", "project_id": "app_demo", "markdown_text": "# App 权威规范\n严格保留口癖。\n"},
        )
        self.assertEqual(sg["structuredContent"]["guide_source"], "user_provided")

        gl = self._call(
            "app_jobs",
            {"action": "import_glossary", "project_id": "app_demo", "raw_content": "妃愛\t妃爱\t主角妹妹\n"},
        )
        self.assertEqual(gl["structuredContent"]["added"], 1)

        self._call(
            "app_apis",
            {
                "action": "save",
                "profile": {
                    "id": "mock_ep",
                    "name": "Mock EP",
                    "base_url": self.base_url,
                    "model": "mock-m",
                    "api_key": "SUPER_SECRET_KEY_12345",
                    "timeout_sec": 60,
                    "is_default": True,
                },
            },
        )

        llm_status = self._call("translate_job_run", {"action": "get_status", "project_id": "app_demo"})
        self.assertNotIn("SUPER_SECRET_KEY_12345", llm_status["content"][0]["text"])

        test_res = self._call(
            "app_apis",
            {
                "action": "test",
                "profile_payload": {
                    "base_url": self.base_url,
                    "model": "mock-m",
                    "api_key": "SUPER_SECRET_KEY_12345",
                },
            },
        )
        self.assertTrue(test_res["structuredContent"]["ok"])

        _MockAPIHandler.delay_sec = 0.35
        t0 = time.monotonic()
        bg = self._call(
            "app_jobs",
            {"action": "ext_translate", "project_id": "app_demo", "chunk_ids": ["0"], "api_profile_id": "mock_ep"},
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.2, "app_jobs ext_translate blocked the MCP server thread!")
        task_id = bg["structuredContent"]["task_id"]

        self.server.engine.wait_external_task(task_id, timeout=5.0)
        task_status = self._call("app_jobs", {"action": "ext_task", "task_id": task_id})
        self.assertEqual(task_status["structuredContent"]["status"], "done")
        self.assertEqual(task_status["structuredContent"]["completed"], ["0"])

    def test_stdio_subprocess_roundtrip(self):
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        ]
        stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT_DIR / "mcp_server.py"),
                "--plugin-root",
                str(ROOT_DIR),
                "--data-dir",
                str(self.root / "SUBPROC_DATA"),
            ],
            input=stdin_payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=True,
        )
        lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[2]["result"]["tools"][0]["name"], "translate_job_run")

    def test_ui_resource_single_file_integrity_and_wired_tools(self):
        resp = self.server.process_message(
            {"jsonrpc": "2.0", "id": 99, "method": "resources/read", "params": {"uri": APP_URI}}
        )
        html_text = resp["result"]["contents"][0]["text"]
        self.assertNotIn("UI file not yet built", html_text)
        self.assertIn("ui/initialize", html_text)
        self.assertIn("ui/notifications/initialized", html_text)
        self.assertNotIn("<script src=", html_text)
        self.assertNotIn("<link ", html_text)
        self.assertIn("--host-top-inset", html_text)
        self.assertIn("execCommand", html_text)
        self.assertIn("Escape", html_text)
        for tab_label in ("API 直翻", "Agent 精翻", "规范与词库", "API 设置"):
            self.assertIn(tab_label, html_text)
        for tool_name in ("app_ping", "app_guides", "app_projects", "app_launch", "app_jobs", "app_apis"):
            self.assertIn(tool_name, html_text, f"Missing tool reference in UI: {tool_name}")
        for ui_marker in (
            "launchSourcePath",
            "btnPickSourceFile",
            "pick_file",
            "launchSourceStatus",
            "chkShowAllJobs",
            "agentGuideCard",
            "tab-rules",
            "rules-split-grid",
            "agentLockBanner",
        ):
            self.assertIn(ui_marker, html_text, f"Missing UI marker: {ui_marker}")

    def test_app_launch_pick_file_and_optional_init_source_path(self):
        # 1. pick_file via app_launch saves source_path and returns metadata
        with mock.patch.object(translator_engine, "_pick_file_via_tkinter", return_value=f'"{self.src_file}"'):
            pick_res = self._call("app_launch", {"action": "pick_file"})["structuredContent"]
        self.assertFalse(pick_res["canceled"])
        self.assertEqual(pick_res["source_path"], str(self.src_file))
        self.assertTrue(pick_res["exists"])
        self.assertEqual(pick_res["file_name"], self.src_file.name)
        self.assertGreater(pick_res["size_bytes"], 0)
        self.assertTrue(pick_res["has_preset"])

        # 2. Without app_ping -> init_sample omitting source_path is blocked by stale gate
        stale = self._payload(self._call(
            "translate_job_run",
            {"action": "init_sample", "project_id": "mcp_stale_src", "auto_extract": True},
        ))
        self.assertTrue(stale.get("preset_stale"))
        self.assertEqual(stale["stale_preset_summary"]["source_path"], str(self.src_file))

        # 3. With fresh app_ping -> init_sample omitting source_path inherits preset and clears it after creation
        self._call("app_ping", {})
        ok_res = self._payload(self._call(
            "translate_job_run",
            {"action": "init_sample", "project_id": "mcp_live_src", "auto_extract": True},
        ))
        self.assertEqual(ok_res["source_path"], str(self.src_file.resolve()))
        self.assertTrue(ok_res["source_path_from_preset"])
        self.assertIn(str(self.src_file.resolve()), ok_res["source_echo"])

        # Preset source_path cleared after one-shot consumption
        after = self._call("app_launch", {"action": "get"})["structuredContent"]
        self.assertEqual(after["preset"]["source_path"], "")
        self.assertFalse(after["exists"])

        # 4. Calling init_sample again without source_path returns missing_source_path
        missing = self._payload(self._call(
            "translate_job_run",
            {"action": "init_sample", "project_id": "mcp_no_src", "auto_extract": True},
        ))
        self.assertTrue(missing.get("missing_source_path"))

        # 5. pick_file cancel returns canceled=True without error
        with mock.patch.object(translator_engine, "_pick_file_via_tkinter", return_value=""):
            cancel_res = self._call("app_launch", {"action": "pick_file"})["structuredContent"]
        self.assertTrue(cancel_res["canceled"])

    def test_app_projects_parse_glossary_draft_only(self):
        saved = self._call(
            "app_projects",
            {
                "action": "save",
                "project": {
                    "name": "Draft Gloss Test",
                    "glossary": [{"src": "旧词", "dst": "旧译", "info": "原有"}],
                },
            },
        )["structuredContent"]["project"]
        proj_id = saved["id"]

        # Simulate clearing draft glossary and importing new entries without persisting
        parsed = self._call(
            "app_projects",
            {
                "action": "parse_glossary",
                "raw_content": "新词\t新译\t新备注\n",
                "format_hint": "auto",
                "glossary": [],
            },
        )["structuredContent"]
        self.assertEqual(parsed["added"], 1)
        self.assertEqual(parsed["total"], 1)
        self.assertEqual([g["src"] for g in parsed["glossary"]], ["新词"])

        # Disk state must remain untouched until explicit save
        disk_proj = self._call("app_projects", {"action": "get", "project_id": proj_id})["structuredContent"]["project"]
        self.assertEqual([g["src"] for g in disk_proj["glossary"]], ["旧词"])

    def test_schema_has_no_default_or_additional_properties_and_app_jobs_ext_actions(self):
        # 1. Recursively verify NO tool schema contains 'default' or 'additionalProperties'
        tools = self.server.process_message({"jsonrpc": "2.0", "id": 99, "method": "tools/list"})["result"]["tools"]

        def _assert_clean_schema(node, path="root"):
            if isinstance(node, dict):
                self.assertNotIn("default", node, f"Forbidden 'default' in schema at {path}")
                self.assertNotIn("additionalProperties", node, f"Forbidden 'additionalProperties' at {path}")
                for k, v in node.items():
                    _assert_clean_schema(v, f"{path}.{k}")
            elif isinstance(node, list):
                for idx, item in enumerate(node):
                    _assert_clean_schema(item, f"{path}[{idx}]")

        for t in tools:
            _assert_clean_schema(t.get("inputSchema", {}), t["name"])

        # 2. Save API profile and test ext_start_new + ext_task + ext_cancel via app_jobs
        self._call(
            "app_apis",
            {
                "action": "save",
                "profile": {
                    "id": "ep_main",
                    "name": "EP Main",
                    "base_url": self.base_url + "/chat/completions",
                    "model": "mock-main",
                    "api_key": "KEY_1",
                    "timeout_sec": 120,
                    "is_default": True,
                },
            },
        )

        oneclick = self._call(
            "app_jobs",
            {
                "action": "ext_start_new",
                "source_path": str(self.src_file),
                "project_id": "mcp_ext_oneclick",
                "guide_text": "# 规范\n保持台词风格。\n",
                "api_id": "ep_main",
                "execution_mode": "epoch",
                "concurrency": 3,
                "scope": "pending",
            },
        )
        self.assertFalse(oneclick.get("isError", False))
        sc = oneclick["structuredContent"]
        self.assertTrue(sc["ok"])
        self.assertEqual(sc["project_id"], "mcp_ext_oneclick")
        self.assertEqual(sc["execution_mode"], "epoch")
        self.assertEqual(sc["concurrency"], 1)

        task_id = sc["task_id"]
        self.server.engine.wait_external_task(task_id, timeout=5.0)
        st = self._call("app_jobs", {"action": "ext_task", "task_id": task_id})["structuredContent"]
        self.assertEqual(st["status"], "done")
        self.assertLessEqual(len(json.dumps(st, ensure_ascii=False).encode("utf-8")), 2048)

        # 3. Verify get_exemplar and save_exemplar via app_jobs
        ex_get_empty = self._call(
            "app_jobs",
            {"action": "get_exemplar", "project_id": "mcp_ext_oneclick"},
        )
        self.assertFalse(ex_get_empty.get("isError", False))
        # Mock handler returns short "OK_MOCK_TRANSLATION" -> evaluated as suspect, so no done exemplar yet
        self.assertFalse(ex_get_empty["structuredContent"]["has_exemplar"])

        new_ex_text = "【妃爱】\n「这是通过 MCP app_jobs 微调保存的新标杆译文。」"
        ex_save = self._call(
            "app_jobs",
            {
                "action": "save_exemplar",
                "project_id": "mcp_ext_oneclick",
                "chunk_id": "0",
                "translated_text": new_ex_text,
            },
        )
        self.assertFalse(ex_save.get("isError", False))
        save_sc = ex_save["structuredContent"]
        self.assertTrue(save_sc["saved"])
        self.assertEqual(save_sc["exemplar_chunk_id"], "0")
        self.assertEqual(
            Path(save_sc["preview_path"]).read_text(encoding="utf-8"),
            new_ex_text,
        )
        ex_get2 = self._call(
            "app_jobs",
            {"action": "get_exemplar", "project_id": "mcp_ext_oneclick"},
        )["structuredContent"]
        self.assertTrue(ex_get2["has_exemplar"])
        self.assertEqual(ex_get2["exemplar_chunk_id"], "0")
        self.assertEqual(ex_get2["translated_text"], new_ex_text)

        # 4. Verify ext_cancel works cleanly via app_jobs
        _MockAPIHandler.delay_sec = 0.4
        self.server.engine.queue_retry("mcp_ext_oneclick", ["0"])
        bg2 = self._call(
            "app_jobs",
            {
                "action": "ext_translate",
                "project_id": "mcp_ext_oneclick",
                "scope": "pending",
                "api_id": "ep_main",
                "execution_mode": "concurrent",
                "concurrency": 2,
            },
        )["structuredContent"]
        cancel_res = self._call(
            "app_jobs",
            {"action": "ext_cancel", "task_id": bg2["task_id"]},
        )["structuredContent"]
        self.assertTrue(cancel_res["ok"])
        self.assertTrue(cancel_res["cancel_requested"])
        end_st = self.server.engine.wait_external_task(bg2["task_id"], timeout=5.0)
        self.assertEqual(end_st["status"], "paused")

        # 5. Verify chunk_page, chunk_detail, and save_chunk via app_jobs
        cp_res = self._call(
            "app_jobs",
            {"action": "chunk_page", "project_id": "mcp_ext_oneclick", "page": 1, "page_size": 50, "filter_mode": "all"},
        )
        self.assertFalse(cp_res.get("isError", False))
        cp_sc = cp_res["structuredContent"]
        self.assertEqual(cp_sc["total_chunks"], 1)
        self.assertNotIn("source_text", cp_sc["chunks"][0])
        self.assertNotIn("translated_text", cp_sc["chunks"][0])

        cd_res = self._call(
            "app_jobs",
            {"action": "chunk_detail", "project_id": "mcp_ext_oneclick", "chunk_id": "0"},
        )
        self.assertFalse(cd_res.get("isError", False))
        self.assertIn("お兄ちゃん", cd_res["structuredContent"]["source_text"])

        sc_res = self._call(
            "app_jobs",
            {
                "action": "save_chunk",
                "project_id": "mcp_ext_oneclick",
                "chunk_id": "0",
                "translated_text": "【妃爱】\n「通过 save_chunk 精修完成的译文！」",
            },
        )
        self.assertFalse(sc_res.get("isError", False))
        self.assertTrue(sc_res["structuredContent"]["saved"])
        self.assertTrue(sc_res["structuredContent"]["manually_edited"])
        self.assertTrue(sc_res["structuredContent"]["exported_path"])

    def test_app_guides_glossary_roundtrip_and_slim_list(self):
        save_res = self._call(
            "app_guides",
            {
                "action": "save",
                "guide": {
                    "id": "sg_mcp_gloss",
                    "name": "MCP 全局词库测试",
                    "content": "# 译风正文",
                    "glossary": [
                        {"src": "先輩", "dst": "学长", "info": "通用称谓"},
                        {"src": "学園", "dst": "学园", "note": "兼容旧字段"},
                    ],
                },
            },
        )
        self.assertFalse(save_res.get("isError", False))
        sc = save_res["structuredContent"]
        self.assertEqual(sc["guide"]["glossary_count"], 2)
        self.assertEqual(len(sc["guide"]["glossary"]), 2)

        # Slim list must omit full glossary and include glossary_count
        list_res = self._call("app_guides", {"action": "list", "include_content": False})
        self.assertFalse(list_res.get("isError", False))
        guides = {g["id"]: g for g in list_res["structuredContent"]["style_guides"]}
        self.assertIn("sg_mcp_gloss", guides)
        self.assertEqual(guides["sg_mcp_gloss"]["glossary_count"], 2)
        self.assertNotIn("glossary", guides["sg_mcp_gloss"])

        # get returns full normalized glossary
        get_res = self._call("app_guides", {"action": "get", "guide_id": "sg_mcp_gloss"})
        self.assertFalse(get_res.get("isError", False))
        g_full = get_res["structuredContent"]["guide"]
        self.assertEqual(len(g_full["glossary"]), 2)
        by_src = {e["src"]: e for e in g_full["glossary"]}
        self.assertEqual(by_src["学園"]["info"], "兼容旧字段")

    def test_app_jobs_export_terms_and_schema_guard(self):
        # Verify export_terms is exposed on app_jobs and zero forbidden schema keys exist
        tools = self.server.list_tools_payload()
        self.assertEqual(len(tools), 7)

        def _scan_forbidden(obj):
            if isinstance(obj, dict):
                self.assertNotIn("default", obj)
                self.assertNotIn("additionalProperties", obj)
                for v in obj.values():
                    _scan_forbidden(v)
            elif isinstance(obj, list):
                for item in obj:
                    _scan_forbidden(item)

        for t in tools:
            _scan_forbidden(t.get("inputSchema", {}))
            if t["name"] == "app_jobs":
                self.assertIn("export_terms", t["inputSchema"]["properties"]["action"]["enum"])

        self._call(
            "translate_job_run",
            {
                "action": "init_sample",
                "source_path": str(self.src_file),
                "project_id": "mcp_terms_job",
                "guide_text": "# 规范\n自然翻译。",
            },
        )
        paths = self.server.engine._paths("mcp_terms_job")
        cp = json.loads(paths["checkpoint"].read_text(encoding="utf-8"))
        cp["discovered_terms"] = [
            {"src": "ツンデレ", "dst": "傲娇", "info": "角色属性", "lane": 1, "round": 1},
            {"src": "お兄ちゃん", "dst": "哥哥", "info": "", "lane": 1, "round": 2},
        ]
        translator_engine.atomic_write_json(paths["checkpoint"], cp)

        exp_res = self._call("app_jobs", {"action": "export_terms", "project_id": "mcp_terms_job"})
        self.assertFalse(exp_res.get("isError", False))
        sc = exp_res["structuredContent"]
        self.assertTrue(sc["ok"])
        self.assertEqual(sc["count"], 2)
        self.assertTrue(Path(sc["path"]).exists())
        self.assertIn("ツンデレ -> 傲娇（角色属性）", sc["text"])
        self.assertIn("お兄ちゃん -> 哥哥", sc["text"])

    def test_mcp_job_mode_and_mutual_exclusion_passthrough(self):
        # 1. init_sample via translate_job_run -> job_mode == "agent"
        init_res = self._payload(self._call(
            "translate_job_run",
            {
                "action": "init_sample",
                "source_path": str(self.src_file),
                "project_id": "mcp_mutex_job",
                "guide_text": "# 规范\n自然翻译。",
                "target_chars": 200,
                "max_chars": 320,
            },
        ))
        self.assertEqual(init_res["job_mode"], "agent")

        # 2. pilot_step sets chunk in_progress -> app_jobs(detail) exposes has_active_agent_task=True & job_mode="agent"
        p0 = self._payload(self._call(
            "translate_job_run",
            {"action": "pilot_step", "project_id": "mcp_mutex_job", "count": 1},
        ))
        self.assertEqual(p0["next_action"], "translate_pilot")

        detail = self._call("app_jobs", {"action": "detail", "project_id": "mcp_mutex_job"})["structuredContent"]
        self.assertEqual(detail["job_mode"], "agent")
        self.assertTrue(detail["has_active_agent_task"])
        self.assertIn(p0["chunk_id"], detail["active_agent_task"]["chunk_ids"])

        jobs = self._call("app_jobs", {"action": "list_jobs"})["structuredContent"]["jobs"]
        self.assertEqual(jobs[0]["job_mode"], "agent")

        # 3. app_jobs(ext_translate) on active agent job is rejected with agent_task_active
        self._call(
            "app_apis",
            {
                "action": "save",
                "profile": {
                    "id": "ep_mutex",
                    "name": "Mutex API",
                    "base_url": self.base_url,
                    "model": "mock-model",
                    "api_key": "KEY",
                    "is_default": True,
                },
            },
        )
        rej = self._call(
            "app_jobs",
            {
                "action": "ext_translate",
                "project_id": "mcp_mutex_job",
                "scope": "pending",
                "api_id": "ep_mutex",
            },
        )["structuredContent"]
        self.assertTrue(rej["rejected"])
        self.assertEqual(rej["reason"], "agent_task_active")

    def test_mcp_v150_pilot_mode_set_exemplar_and_agent_audit_passthrough(self):
        # 1. app_launch persists pilot_mode
        saved_launch = self._call(
            "app_launch",
            {"action": "save", "preset": {"pilot_mode": "sequential"}},
        )["structuredContent"]
        self.assertEqual(saved_launch["preset"]["pilot_mode"], "sequential")

        # 2. init_sample + pilot_step + app_jobs(set_exemplar) + approve_pilot
        self._call(
            "translate_job_run",
            {
                "action": "init_sample",
                "source_path": str(self.src_file),
                "project_id": "mcp_v150_job",
                "guide_text": "# 规范\n妃愛称主角哥哥。",
                "target_chars": 220,
                "max_chars": 340,
            },
        )
        p0 = self._payload(self._call(
            "translate_job_run",
            {"action": "pilot_step", "project_id": "mcp_v150_job", "mode": "representative", "count": 2},
        ))
        self.assertEqual(p0["next_action"], "translate_pilot")
        p1 = self._payload(self._call(
            "translate_job_run",
            {
                "action": "pilot_step",
                "project_id": "mcp_v150_job",
                "chunk_id": p0["chunk_id"],
                "translated_text": p0["source_text"].replace("お兄ちゃん", "哥哥"),
            },
        ))
        if p1.get("next_action") == "translate_pilot":
            p2 = self._payload(self._call(
                "translate_job_run",
                {
                    "action": "pilot_step",
                    "project_id": "mcp_v150_job",
                    "chunk_id": p1["chunk_id"],
                    "translated_text": p1["source_text"].replace("お兄ちゃん", "哥哥"),
                },
            ))
            self.assertEqual(p2["next_action"], "pilot_ready_for_review")
            chosen_cid = p1["chunk_id"]
        else:
            chosen_cid = p0["chunk_id"]

        set_ex = self._call(
            "app_jobs",
            {"action": "set_exemplar", "project_id": "mcp_v150_job", "chunk_id": chosen_cid},
        )["structuredContent"]
        self.assertTrue(set_ex["saved"])
        self.assertEqual(set_ex["exemplar_chunk_id"], chosen_cid)

        app = self._payload(self._call(
            "translate_job_run",
            {"action": "approve_pilot", "project_id": "mcp_v150_job"},
        ))
        self.assertEqual(app["exemplar_chunk_id"], chosen_cid)
        self.assertEqual(app["exemplar_selection_source"], "manual")

        # 3. translate_step first call includes exemplar; 2nd call omits exemplar; detail exposes agent_audit
        st0 = self._payload(self._call(
            "translate_job_run",
            {"action": "translate_step", "project_id": "mcp_v150_job", "volume_index": 0},
        ))
        self.assertEqual(st0["next_action"], "translate")
        self.assertIn("exemplar", st0)
        self.assertEqual(st0["exemplar"]["chunk_id"], chosen_cid)

        st1 = self._payload(self._call(
            "translate_job_run",
            {
                "action": "translate_step",
                "project_id": "mcp_v150_job",
                "volume_index": 0,
                "chunk_id": st0["chunk_id"],
                "translated_text": st0["source_text"].replace("お兄ちゃん", "哥哥"),
            },
        ))
        if st1.get("next_action") == "translate":
            self.assertNotIn("exemplar", st1)

        detail = self._call("app_jobs", {"action": "detail", "project_id": "mcp_v150_job"})["structuredContent"]
        self.assertIn("agent_audit", detail)
        self.assertEqual(detail["exemplar_chunk_id"], chosen_cid)
        self.assertGreater(len(detail["agent_audit"]["volumes"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
