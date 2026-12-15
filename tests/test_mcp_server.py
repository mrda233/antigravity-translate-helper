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
        self.assertEqual(panel["structuredContent"]["action"], "open_panel")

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
        self.assertEqual(init_res["structuredContent"]["guide_source"], "user_provided")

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
        self.assertEqual(save_res["structuredContent"]["next_action"], "wait_user_confirm_and_switch_model")

        p0 = self._call("translate_job_run", {"action": "pilot_step", "project_id": "mcp_demo", "count": 1})
        cid0 = p0["structuredContent"]["chunk_id"]
        p1 = self._call(
            "translate_job_run",
            {
                "action": "pilot_step",
                "project_id": "mcp_demo",
                "chunk_id": cid0,
                "translated_text": p0["structuredContent"]["source_text"].replace("お兄ちゃん", "哥哥"),
            },
        )
        self.assertEqual(p1["structuredContent"]["next_action"], "pilot_ready_for_review")
        app_res = self._call("translate_job_run", {"action": "approve_pilot", "project_id": "mcp_demo"})
        self.assertIn(cid0, app_res["structuredContent"]["promoted_chunk_ids"])

        st0 = self._call("translate_job_run", {"action": "translate_step", "project_id": "mcp_demo", "volume_index": 0})
        self.assertEqual(st0["structuredContent"]["next_action"], "translate")
        status = self._call("translate_job_run", {"action": "get_status", "project_id": "mcp_demo"})
        self.assertIn("progress_pct", status["structuredContent"])

        exp = self._call("translate_job_run", {"action": "export_text", "project_id": "mcp_demo"})
        self.assertTrue(Path(exp["structuredContent"]["output_path"]).exists())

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
        self.assertTrue(fast_init["structuredContent"].get("skip_save_rules"))
        self.assertLessEqual(len(fast_init["content"][0]["text"].encode("utf-8")), 2048)

        big_res = self._call(
            "translate_job_run",
            {"action": "pilot_step", "project_id": "mcp_big", "count": 1},
        )
        self.assertTrue(big_res["structuredContent"].get("truncated"))
        self.assertTrue(Path(big_res["structuredContent"]["payload_path"]).exists())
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
        llm_plist = self._call("translate_job_run", {"action": "list_projects"})["structuredContent"]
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
        stale_res = self._call(
            "translate_job_run",
            {"action": "init_sample", "source_path": str(self.src_file), "project_id": "job_stale_1"},
        )["structuredContent"]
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
        stale_res2 = self._call(
            "translate_job_run",
            {"action": "init_sample", "source_path": str(self.src_file), "project_id": "job_stale_2"},
        )["structuredContent"]
        self.assertTrue(stale_res2.get("preset_stale"))

        # 6. Fresh ping -> init_sample succeeds, concatenates in order, binds glossary, clears supplementary
        self._call("app_ping", {})
        ok_init = self._call(
            "translate_job_run",
            {"action": "init_sample", "source_path": str(self.src_file), "project_id": "job_live"},
        )["structuredContent"]
        self.assertEqual(ok_init["guide_source"], "user_provided")
        self.assertTrue(ok_init["skip_save_rules"])
        self.assertEqual(ok_init["next_action"], "ready_for_trial")
        self.assertEqual(ok_init["work_project_id"], "proj_alpha")
        self.assertEqual(ok_init["work_glossary_bound"], 1)
        self.assertNotIn("samples", ok_init)
        self.assertNotIn("style_guide_md", ok_init)
        self.assertLessEqual(len(json.dumps(ok_init, ensure_ascii=False).encode("utf-8")), 2048)

        # First pilot_step (chunk_id=None) injects full concatenated style_guide_md once
        p1 = self._call(
            "translate_job_run",
            {"action": "pilot_step", "project_id": "job_live", "count": 2},
        )["structuredContent"]
        self.assertIn("保持第一人称稳定", p1["style_guide_md"])
        self.assertIn("妃爱称主角为哥哥", p1["style_guide_md"])
        self.assertIn("保留尾音", p1["style_guide_md"])

        # Supplementary cleared after one-shot consumption
        after_preset = self._call("app_launch", {"action": "get"})["structuredContent"]["preset"]
        self.assertEqual(after_preset["supplementary_guide"], "")

        # 7. sync_glossary_diff via translate_job_run
        diff = self._call(
            "translate_job_run",
            {
                "action": "sync_glossary_diff",
                "project_id": "job_live",
                "glossary_diff": [
                    {"src": "妃愛", "dst": "妃爱", "info": "妹妹"},
                    {"src": "華乃", "dst": "华乃", "info": "学妹"},
                ],
            },
        )["structuredContent"]
        self.assertEqual(diff["unchanged_count"], 1)
        self.assertEqual(diff["added_count"], 1)
        self.assertEqual(diff["conflict_count"], 0)
        self.assertEqual(diff["total_glossary"], 2)

        # 8. Clear preset -> awaiting_style_guide=True when auto_extract=False
        self._call("app_launch", {"action": "clear"})
        wait_res = self._call(
            "translate_job_run",
            {"action": "init_sample", "source_path": str(self.src_file), "project_id": "job_empty"},
        )["structuredContent"]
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
        for tab_label in ("开局与补翻", "全局规范库", "作品与词库", "外部 API"):
            self.assertIn(tab_label, html_text)
        for tool_name in ("app_ping", "app_guides", "app_projects", "app_launch", "app_jobs", "app_apis"):
            self.assertIn(tool_name, html_text, f"Missing tool reference in UI: {tool_name}")
        for ui_marker in ("launchSourcePath", "btnPickSourceFile", "pick_file", "launchSourceStatus"):
            self.assertIn(ui_marker, html_text, f"Missing source picker UI marker: {ui_marker}")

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
        stale = self._call(
            "translate_job_run",
            {"action": "init_sample", "project_id": "mcp_stale_src", "auto_extract": True},
        )["structuredContent"]
        self.assertTrue(stale.get("preset_stale"))
        self.assertEqual(stale["stale_preset_summary"]["source_path"], str(self.src_file))

        # 3. With fresh app_ping -> init_sample omitting source_path inherits preset and clears it after creation
        self._call("app_ping", {})
        ok_res = self._call(
            "translate_job_run",
            {"action": "init_sample", "project_id": "mcp_live_src", "auto_extract": True},
        )["structuredContent"]
        self.assertEqual(ok_res["source_path"], str(self.src_file.resolve()))
        self.assertTrue(ok_res["source_path_from_preset"])
        self.assertIn(str(self.src_file.resolve()), ok_res["source_echo"])

        # Preset source_path cleared after one-shot consumption
        after = self._call("app_launch", {"action": "get"})["structuredContent"]
        self.assertEqual(after["preset"]["source_path"], "")
        self.assertFalse(after["exists"])

        # 4. Calling init_sample again without source_path returns missing_source_path
        missing = self._call(
            "translate_job_run",
            {"action": "init_sample", "project_id": "mcp_no_src", "auto_extract": True},
        )["structuredContent"]
        self.assertTrue(missing.get("missing_source_path"))

        # 5. pick_file cancel returns canceled=True without error
        with mock.patch.object(translator_engine, "_pick_file_via_tkinter", return_value=""):
            cancel_res = self._call("app_launch", {"action": "pick_file"})["structuredContent"]
        self.assertTrue(cancel_res["canceled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
