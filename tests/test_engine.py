"""Unit tests for translator_engine.py (Stage A acceptance suite)."""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

# Ensure parent directory is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import translator_engine  # noqa: E402
from translator_engine import (  # noqa: E402
    DEFAULT_MAX_CHARS,
    DEFAULT_TARGET_CHARS,
    MAX_UNCLOSED_QUOTE_LINES,
    TranslatorEngine,
    atomic_write_json,
    chunk_text,
    enforce_payload_limit,
    evaluate_translation,
    inspect_source_path,
    match_glossary_for_chunk,
    normalize_source_path,
    parse_atomic_units,
    parse_glossary,
    split_text_in_half,
)


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    """Configurable local mock server for OpenAI-compatible /chat/completions."""

    mode = "ok"
    delay_sec = 0.0
    captured_requests = []

    def log_message(self, format, *args):  # noqa: A002
        return  # Silence server logs during unittest

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError:
            body = {}

        auth = self.headers.get("Authorization", "")
        self.__class__.captured_requests.append({"path": self.path, "auth": auth, "body": body})

        if self.__class__.delay_sec > 0:
            time.sleep(self.__class__.delay_sec)

        if self.__class__.mode == "401" or auth == "Bearer BAD_KEY":
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "Invalid API Key"}}).encode("utf-8"))
            return

        if self.__class__.mode == "translate":
            reply = "【妃爱】\n「这是外部 API 补翻的完整译文，保留了人设和语气。」"
        else:
            reply = "OK"

        resp = {
            "id": "chatcmpl-mock",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
        }
        payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class TestChunker(unittest.TestCase):
    def test_multiline_speech_never_split_across_boundary(self):
        """Multi-line speech crossing the 3000-char boundary must stay intact in one chunk."""
        filler_line = "这是一段用于填充上下文长度的日常叙述文本，用来精确逼近三千字的切片目标边界。\n"
        # Build ~2960 chars before the target multi-line speech
        prefix = filler_line * (2960 // len(filler_line))
        speech = "【妃爱】\n「第一句台词跨越了三千字边界。\n第二句继续说话，绝不能被切断。\n第三句才正式闭合引号。」\n"
        suffix = filler_line * 40
        full_text = prefix + speech + suffix

        chunks = chunk_text(full_text, target_chars=DEFAULT_TARGET_CHARS, max_chars=DEFAULT_MAX_CHARS)
        self.assertGreaterEqual(len(chunks), 2)

        # Verify lossless reconstruction
        reconstructed = "".join(c["source_text"] for c in chunks)
        self.assertEqual(reconstructed, full_text)

        # Verify the entire speaker+speech block resides wholly inside a single chunk
        containing = [c for c in chunks if speech in c["source_text"]]
        self.assertEqual(len(containing), 1, "Speaker + multi-line speech was split across chunks!")

        # Verify no chunk has unbalanced 「/」
        for c in chunks:
            self.assertEqual(
                c["source_text"].count("「"),
                c["source_text"].count("」"),
                f"Unclosed quote found in chunk {c['chunk_id']}",
            )

    def test_bare_speaker_line_bound_to_dialogue(self):
        text = "妃爱\n「早上好，哥哥！」\n\n旁白继续推进剧情。\n"
        units = parse_atomic_units(text)
        self.assertEqual(len(units), 2)
        self.assertIn("妃爱\n「早上好，哥哥！」", units[0])

    def test_dirty_unclosed_quote_respects_safety_cap(self):
        """Missing closing quote must not hang or swallow the entire file."""
        lines = ["【路人】\n", "「这句话故意忘记写右引号\n"]
        lines.extend([f"后续第 {i} 行普通叙述内容。\n" for i in range(1, 80)])
        dirty_text = "".join(lines)

        units = parse_atomic_units(dirty_text, max_unclosed_lines=MAX_UNCLOSED_QUOTE_LINES)
        self.assertGreater(len(units), 1)
        # First unit should contain speaker + opener + at most MAX_UNCLOSED_QUOTE_LINES continuation lines
        first_unit_lines = units[0].splitlines()
        self.assertLessEqual(len(first_unit_lines), MAX_UNCLOSED_QUOTE_LINES + 2)
        self.assertEqual("".join(units), dirty_text)

    def test_oversized_single_paragraph_fallback_split(self):
        mega = ("这是一句很长的无换行叙述内容，用于测试超大段落的句末标点降级切分。" * 150)
        chunks = chunk_text(mega, target_chars=1000, max_chars=1400)
        self.assertGreater(len(chunks), 2)
        for c in chunks:
            self.assertLessEqual(len(c["source_text"]), 1400)
        self.assertEqual("".join(c["source_text"] for c in chunks), mega)


class TestStyleGuideAndGlossary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = TranslatorEngine(data_dir=self.root / "PLUGIN_DATA")
        self.src_file = self.root / "script.txt"
        self.src_file.write_text(
            "【妃愛】\n「お兄ちゃん、おはよう！」\n\n【華乃】\n「こんにちは、先輩。」\n" * 30,
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_authoritative_user_style_guide_preserved(self):
        guide_md = (
            "# 权威翻译规范\n\n"
            "- 妃愛 → 妃爱：第一人称用「我」，称呼主角固定为「哥哥」。\n"
            "- 严禁擅自改成书面语。\n"
        )
        res = self.engine.init_sample(
            source_path=str(self.src_file),
            project_id="proj_guide",
            guide_text=guide_md,
        )
        self.assertEqual(res["guide_source"], "user_provided")
        self.assertTrue(res["skip_save_rules"])
        self.assertNotIn("style_guide_md", res)
        self.assertEqual(self.engine.get_rules("proj_guide")["style_guide_md"], guide_md)

        # Save initial locked character from authoritative guide
        self.engine.save_rules(
            project_id="proj_guide",
            style_summary="口语化轻小说风",
            characters=[
                {
                    "source_name": "妃愛",
                    "target_name": "妃爱",
                    "persona": "粘人妹妹",
                    "first_person": "我",
                    "second_person_rules": {"主角": "哥哥"},
                    "locked": True,
                }
            ],
        )

        # Subsequent LLM save_rules attempt must NOT overwrite style_guide.md or locked character
        self.engine.save_rules(
            project_id="proj_guide",
            style_summary="被尝试篡改的摘要",
            style_guide_md="# 篡改后的规范",
            characters=[
                {
                    "source_name": "妃愛",
                    "target_name": "被篡改的名字",
                    "persona": "高冷御姐",
                    "first_person": "本人",
                    "locked": False,
                },
                {
                    "source_name": "華乃",
                    "target_name": "华乃",
                    "persona": "温柔学妹",
                    "first_person": "我",
                    "second_person_rules": {"主角": "前辈"},
                },
            ],
        )

        loaded = self.engine.get_rules("proj_guide")
        self.assertEqual(loaded["style_guide_md"], guide_md)
        self.assertEqual(loaded["rules"]["guide_source"], "user_provided")
        chars_by_src = {c["source_name"]: c for c in loaded["rules"]["characters"]}
        self.assertEqual(chars_by_src["妃愛"]["target_name"], "妃爱")
        self.assertEqual(chars_by_src["華乃"]["target_name"], "华乃")

    def test_multiformat_glossary_and_dynamic_matching(self):
        # 1. LinguaGacha 5-field JSON
        lg_json = json.dumps(
            [
                {
                    "src": "妃愛",
                    "dst": "妃爱",
                    "info": "主角妹妹",
                    "regex": False,
                    "case_sensitive": False,
                },
                {
                    "src": r"HP\s*\d+",
                    "dst": "生命值",
                    "info": "正则词条",
                    "regex": True,
                    "case_sensitive": True,
                },
            ],
            ensure_ascii=False,
        )
        # 2. Simplified key-value dict
        kv_json = json.dumps({"華乃": "华乃", "Alice": "爱丽丝"}, ensure_ascii=False)
        # 3. GalTransl 3-col TSV with comments
        tsv = "# comment line\n// another comment\nお兄ちゃん\t哥哥\t妹妹对主角称呼\n先輩\t前辈\n"

        r1 = self.engine.import_glossary("proj_gl", lg_json)
        r2 = self.engine.import_glossary("proj_gl", kv_json)
        r3 = self.engine.import_glossary("proj_gl", tsv)
        self.assertEqual(r1["added"], 2)
        self.assertEqual(r2["added"], 2)
        self.assertEqual(r3["added"], 2)

        # Also add a case-sensitive literal entry and an invalid regex to ensure safe handling
        extra = json.dumps(
            [
                {"src": "Magic", "dst": "魔法(大写)", "info": "", "regex": False, "case_sensitive": True},
                {"src": "[invalid(regex", "dst": "坏正则", "info": "", "regex": True, "case_sensitive": False},
            ],
            ensure_ascii=False,
        )
        self.engine.import_glossary("proj_gl", extra)

        glossary = self.engine.get_rules("proj_gl")["rules"]["glossary"]
        self.assertEqual(len(glossary), 8)
        for item in glossary:
            self.assertEqual(set(item.keys()), {"src", "dst", "info", "regex", "case_sensitive"})

        # Dynamic per-chunk matching
        chunk_a = "妃愛は alice に HP 120 の magic を唱えた。"
        matched_a = match_glossary_for_chunk(chunk_a, glossary)
        srcs_a = {m["src"] for m in matched_a}
        self.assertIn("妃愛", srcs_a)
        self.assertIn("Alice", srcs_a)  # case_sensitive=False matches 'alice'
        self.assertIn(r"HP\s*\d+", srcs_a)  # regex=True, case_sensitive=True matches 'HP 120'
        self.assertNotIn("Magic", srcs_a)  # case_sensitive=True does NOT match 'magic'
        self.assertNotIn("華乃", srcs_a)

        chunk_b = "hp 120 と Magic を使う。"
        matched_b = match_glossary_for_chunk(chunk_b, glossary)
        srcs_b = {m["src"] for m in matched_b}
        self.assertNotIn(r"HP\s*\d+", srcs_b)  # case_sensitive=True does NOT match 'hp 120'
        self.assertIn("Magic", srcs_b)


class TestStateMachineSplitExportAndReimport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = TranslatorEngine(data_dir=self.root / "PLUGIN_DATA")

        # Create a 4-chunk script (~1400 chars per chunk with target_chars=1500)
        blocks = []
        for idx in range(4):
            block = f"【角色{idx}】\n「这是第 {idx} 段的对话内容，用于测试完整状态机流转、试翻、拆片与导出回导。」\n" * 30
            blocks.append(block)
        self.src_file = self.root / "novel.txt"
        self.src_file.write_text("\n".join(blocks), encoding="utf-8")

        self.init_res = self.engine.init_sample(
            source_path=str(self.src_file),
            project_id="proj_flow",
            target_chars=1500,
            max_chars=2200,
            chunks_per_volume=10,
            auto_extract=True,
        )
        self.assertEqual(self.init_res["total_chunks"], 4)

    def tearDown(self):
        self.tmp.cleanup()

    def test_evaluation_refused_and_suspect(self):
        src = "これは日本語のサンプルテキストです。" * 20
        ev_ref = evaluate_translation(src, "I'm sorry, but I cannot translate this content due to safety policies.")
        self.assertEqual(ev_ref["status"], "refused")

        ev_ref_zh = evaluate_translation(src, "抱歉，我无法翻译包含敏感内容的文本。")
        self.assertEqual(ev_ref_zh["status"], "refused")

        ev_short = evaluate_translation(src, "太短了。")
        self.assertEqual(ev_short["status"], "suspect")

        ev_long = evaluate_translation(src, "这是一段非常非常冗长的重复幻觉译文。" * 60)
        self.assertEqual(ev_long["status"], "suspect")

        ev_ok = evaluate_translation(src, "这是一段长度比例正常的日语示例翻译文本。" * 18)
        self.assertEqual(ev_ok["status"], "done")

    def test_pilot_relay_heal_half_split_export_and_manual_reimport(self):
        # 1. Pilot 2 chunks & approve (zero waste)
        p0 = self.engine.pilot_step("proj_flow", count=2)
        self.assertEqual(p0["next_action"], "translate_pilot")
        c0 = p0["chunk_id"]
        p1 = self.engine.pilot_step("proj_flow", chunk_id=c0, translated_text=p0["source_text"].replace("测试", "试翻"))
        self.assertEqual(p1["next_action"], "translate_pilot")
        c1 = p1["chunk_id"]
        p_done = self.engine.pilot_step("proj_flow", chunk_id=c1, translated_text=p1["source_text"].replace("测试", "试翻"))
        self.assertEqual(p_done["next_action"], "pilot_ready_for_review")
        self.assertTrue(Path(p_done["pilot_preview_path"]).exists())

        app = self.engine.approve_pilot("proj_flow")
        self.assertEqual(set(app["promoted_chunk_ids"]), {c0, c1})
        self.assertEqual(app["stage"], "pilot_approved")

        # 2. Step 3 relay: pick next pending chunk (c2), simulate soft refusal
        s2 = self.engine.translate_step("proj_flow", volume_index=0)
        self.assertEqual(s2["next_action"], "translate")
        c2 = s2["chunk_id"]
        self.assertNotIn(c2, {c0, c1})
        self.assertTrue(s2["prev_context"])  # Last lines of previous translated chunk

        s3 = self.engine.translate_step(
            "proj_flow",
            volume_index=0,
            chunk_id=c2,
            translated_text="抱歉，我无法翻译该片段。",
        )
        self.assertEqual(s3["last_eval"]["status"], "refused")

        # 3. Simulate host hard-truncation on c3 (left in_progress) -> get_status heals to blocked
        c3 = s3["chunk_id"]
        st = self.engine.get_status("proj_flow", heal_stalled=True)
        self.assertIn(c3, st["healed_blocked_ids"])
        ab_map = {a["chunk_id"]: a["status"] for a in st["abnormal_chunks"]}
        self.assertEqual(ab_map[c2], "refused")
        self.assertEqual(ab_map[c3], "blocked")

        # 4. Half-split c2 into c2a / c2b along atomic boundaries
        qr = self.engine.queue_retry("proj_flow", [c2], split_half=True, harmless_hint=True)
        self.assertEqual(qr["split_map"][c2], [f"{c2}a", f"{c2}b"])

        # Translate c2a and c2b via translate_step
        sa = self.engine.translate_step("proj_flow", volume_index=0)
        self.assertEqual(sa["chunk_id"], f"{c2}a")
        self.assertTrue(sa["harmless_hint"])
        sb = self.engine.translate_step(
            "proj_flow",
            volume_index=0,
            chunk_id=f"{c2}a",
            translated_text=sa["source_text"].replace("测试", "拆片A翻译"),
        )
        self.assertEqual(sb["chunk_id"], f"{c2}b")
        sdone = self.engine.translate_step(
            "proj_flow",
            volume_index=0,
            chunk_id=f"{c2}b",
            translated_text=sb["source_text"].replace("测试", "拆片B翻译"),
        )
        self.assertEqual(sdone["next_action"], "volume_done")

        # 5. Export partial file with anchor on c3 (blocked)
        out_path = self.root / "partial_export.txt"
        exp = self.engine.export_text("proj_flow", output_path=out_path, include_anchors=True)
        self.assertEqual(exp["anchored_chunks"], 1)
        exported_text = out_path.read_text(encoding="utf-8")
        self.assertIn("拆片A翻译", exported_text)
        self.assertIn("拆片B翻译", exported_text)
        self.assertLess(exported_text.index("拆片A翻译"), exported_text.index("拆片B翻译"))
        self.assertIn(f"=== [CHUNK #{c3} | STATUS: BLOCKED | START] ===", exported_text)

        # 6. Manually edit the anchored block and re-import
        manual_fixed = exported_text.replace("测试", "人工手改译文")
        out_path.write_text(manual_fixed, encoding="utf-8")
        imp = self.engine.import_manual_fixes("proj_flow", out_path)
        self.assertEqual(imp["updated_ids"], [c3])
        self.assertEqual(imp["stage"], "completed")

        # Final clean export has zero anchors
        final_exp = self.engine.export_text("proj_flow", include_anchors=True)
        self.assertEqual(final_exp["anchored_chunks"], 0)
        self.assertIn("人工手改译文", final_exp["text"])

    def test_split_text_in_half_respects_min_chars(self):
        with self.assertRaises(ValueError):
            split_text_in_half("太短的文本" * 50, min_chars=600)


class TestExternalAPIMockAndGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = _ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = TranslatorEngine(data_dir=self.root / "PLUGIN_DATA")
        _MockOpenAIHandler.mode = "ok"
        _MockOpenAIHandler.delay_sec = 0.0
        _MockOpenAIHandler.captured_requests.clear()

    def tearDown(self):
        self.tmp.cleanup()

    def test_connectivity_200_401_and_timeout(self):
        # 200 OK
        r200 = self.engine.test_external_api(
            {"base_url": self.base_url, "model": "mock-model", "api_key": "GOOD_KEY"}
        )
        self.assertTrue(r200["ok"])
        self.assertEqual(r200["status_code"], 200)
        self.assertEqual(r200["reply_preview"], "OK")

        # 401 Unauthorized
        r401 = self.engine.test_external_api(
            {"base_url": self.base_url, "model": "mock-model", "api_key": "BAD_KEY"}
        )
        self.assertFalse(r401["ok"])
        self.assertEqual(r401["status_code"], 401)
        self.assertIn("401", r401["error"])

        # Timeout
        _MockOpenAIHandler.delay_sec = 1.0
        r_to = self.engine.test_external_api(
            {"base_url": self.base_url, "model": "mock-model", "api_key": "GOOD_KEY"},
            timeout_sec=0.25,
        )
        self.assertFalse(r_to["ok"])
        self.assertIsNone(r_to["status_code"])
        self.assertIn("timed out", r_to["error"].lower())

    def test_background_external_translate_non_blocking(self):
        src_file = self.root / "ext.txt"
        src_file.write_text("【妃愛】\n「お兄ちゃん、テストだよ！」\n", encoding="utf-8")
        self.engine.init_sample(
            source_path=str(src_file),
            project_id="proj_ext",
            guide_text="# Style\n保持妹妹撒娇口吻。\n",
        )
        self.engine.import_glossary("proj_ext", json.dumps({"妃愛": "妃爱"}, ensure_ascii=False))
        self.engine.save_api_config(
            {
                "id": "local_mock",
                "name": "Local Mock",
                "base_url": self.base_url,
                "model": "mock-translator",
                "api_key": "GOOD_KEY",
                "timeout_sec": 60,
                "is_default": True,
            }
        )

        _MockOpenAIHandler.mode = "translate"
        _MockOpenAIHandler.delay_sec = 0.4

        t0 = time.monotonic()
        dispatch = self.engine.start_external_translate(
            project_id="proj_ext",
            chunk_ids=["0"],
            api_profile_id="local_mock",
            timeout_override=5.0,
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(dispatch["status"], "started")
        self.assertLess(elapsed, 0.25, "start_external_translate blocked the calling thread!")

        task_res = self.engine.wait_external_task(dispatch["task_id"], timeout=5.0)
        self.assertEqual(task_res["status"], "done")
        self.assertEqual(task_res["completed"], ["0"])

        # Verify request carried style guide & matched glossary
        self.assertTrue(_MockOpenAIHandler.captured_requests)
        sent_msgs = _MockOpenAIHandler.captured_requests[-1]["body"]["messages"]
        self.assertIn("保持妹妹撒娇口吻", sent_msgs[0]["content"])
        self.assertIn("妃愛 => 妃爱", sent_msgs[1]["content"])

        # Verify persisted checkpoint state
        detail = self.engine.get_job_detail("proj_ext")
        self.assertEqual(detail["chunks"][0]["status"], "done_external")
        self.assertEqual(detail["chunks"][0]["provider"], "external:local_mock")
        self.assertEqual(detail["stage"], "completed")

    def test_payload_32kb_guard_and_atomic_write_cleanliness(self):
        small = {"ok": True, "msg": "hello"}
        self.assertEqual(enforce_payload_limit(small), small)

        big = {"ok": True, "blob": "A" * 40000}
        guarded = enforce_payload_limit(big, overflow_dir=self.root / "overflow")
        self.assertTrue(guarded["truncated"])
        self.assertTrue(Path(guarded["payload_path"]).exists())

        target = self.root / "state.json"
        atomic_write_json(target, {"a": 1})
        stray_tmps = list(self.root.glob("*.tmp.*"))
        self.assertEqual(stray_tmps, [])

    def test_global_style_guides_crud_apply_and_save_as(self):
        # Initially empty
        self.assertEqual(self.engine.list_style_guides(), [])
        self.assertTrue((self.engine.data_dir / "style_guides.json").exists())

        # Create two global presets
        g1 = self.engine.save_global_style_guide(
            {
                "id": "gal_base",
                "name": "Galgame 通用译风",
                "summary": "保留敬语落差与口癖",
                "content": "# 通用译风\n严禁翻译腔。",
                "is_default": True,
            }
        )
        g2 = self.engine.save_global_style_guide(
            {
                "id": "gal_honorifics",
                "name": "称谓矩阵",
                "content": "# 称谓矩阵\nお兄ちゃん -> 哥哥",
                "is_default": False,
            }
        )
        self.assertTrue(g1["is_default"])
        self.assertEqual(g2["summary"], "称谓矩阵")

        # Lightweight listing omits content
        meta_list = self.engine.list_style_guides(include_content=False)
        self.assertEqual(len(meta_list), 2)
        self.assertNotIn("content", meta_list[0])
        full_list = self.engine.list_style_guides(include_content=True)
        self.assertIn("严禁翻译腔", full_list[0]["content"])

        # Switch default
        self.engine.set_default_style_guide("gal_honorifics")
        flags = {g["id"]: g["is_default"] for g in self.engine.list_style_guides()}
        self.assertFalse(flags["gal_base"])
        self.assertTrue(flags["gal_honorifics"])

        # init_sample with multiple style_guide_ids concatenates and locks as user_provided
        src = self.root / "sg_src.txt"
        src.write_text("主人公「こんにちは」\nヒロイン「お兄ちゃん」\n", encoding="utf-8")
        init_res = self.engine.init_sample(
            source_path=str(src),
            project_id="proj_sg",
            style_guide_ids=["gal_base", "gal_honorifics"],
        )
        self.assertEqual(init_res["guide_source"], "user_provided")
        self.assertTrue(init_res["skip_save_rules"])
        self.assertNotIn("style_guide_md", init_res)
        saved_sg = self.engine.get_rules("proj_sg")["style_guide_md"]
        self.assertIn("严禁翻译腔", saved_sg)
        self.assertIn("お兄ちゃん -> 哥哥", saved_sg)
        self.assertIn("---", saved_sg)

        # LLM save_rules must not overwrite user_provided style_guide.md
        self.engine.save_rules("proj_sg", style_summary="LLM 摘要", style_guide_md="# 试图覆盖")
        rules_after = self.engine.get_rules("proj_sg")
        self.assertIn("严禁翻译腔", rules_after["style_guide_md"])
        self.assertNotIn("试图覆盖", rules_after["style_guide_md"])

        # Save current project guide as a new global preset
        saved_as = self.engine.save_project_guide_as_global(
            project_id="proj_sg",
            name="合并后的项目规范",
            summary="来自 proj_sg",
        )
        self.assertTrue(saved_as["id"].startswith("sg_"))
        self.assertIn("严禁翻译腔", saved_as["content"])

        # Delete preset
        del_res = self.engine.delete_global_style_guide("gal_base")
        self.assertTrue(del_res["deleted"])
        self.assertEqual(del_res["remaining"], 2)


class TestDualLayerPresetsAndGlossarySync(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = TranslatorEngine(data_dir=self.root / "PLUGIN_DATA")
        self.src_file = self.root / "chapter01.txt"
        self.src_file.write_text(
            "【妃愛】\n「お兄ちゃん、マナが足りないよ！」\n\n【華乃】\n「先輩、こんにちは。」\n" * 15,
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_work_project_split_directory_and_lazy_loading(self):
        saved = self.engine.save_work_project(
            {
                "id": "hamidashi",
                "name": "常轨脱离 Creative",
                "summary": "校园恋爱轻喜剧",
                "style_guide_md": "# 作品规范\n妃爱称呼主角为「哥哥」。",
                "glossary": [
                    {"src": "妃愛", "dst": "妃爱", "info": "主角妹妹"},
                    {"src": "華乃", "dst": "华乃", "info": "同学"},
                ],
            }
        )
        self.assertEqual(saved["id"], "hamidashi")
        proj_dir = self.engine.projects_dir / "hamidashi"
        self.assertTrue((proj_dir / "meta.json").exists())
        self.assertTrue((proj_dir / "style_guide.md").exists())
        self.assertTrue((proj_dir / "glossary.json").exists())

        # List query returns lightweight metadata ONLY
        listed = self.engine.list_work_projects()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["id"], "hamidashi")
        self.assertEqual(listed[0]["glossary_count"], 2)
        self.assertNotIn("style_guide_md", listed[0])
        self.assertNotIn("glossary", listed[0])

        # Detail query loads style_guide_md and glossary on demand
        detail = self.engine.get_work_project("hamidashi")
        self.assertIn("哥哥", detail["style_guide_md"])
        self.assertEqual(len(detail["glossary"]), 2)

        # Delete cleans up directory
        del_res = self.engine.delete_work_project("hamidashi")
        self.assertTrue(del_res["deleted"])
        self.assertFalse(proj_dir.exists())

    def test_four_tier_launch_priority_and_stale_guard(self):
        self.engine.save_global_style_guide(
            {"id": "g1", "name": "全局译风A", "content": "# 全局A\n第一条规则"}
        )
        self.engine.save_global_style_guide(
            {"id": "g2", "name": "全局译风B", "content": "# 全局B\n第二条规则"}
        )
        self.engine.save_work_project(
            {
                "id": "work_x",
                "name": "作品X",
                "style_guide_md": "# 作品X规范\n主角妹妹叫妃爱。",
                "glossary": [{"src": "妃愛", "dst": "妃爱", "info": "妹妹"}],
            }
        )

        # Tier 4a: All empty + auto_extract=False -> awaiting_style_guide
        r_wait = self.engine.init_sample(source_path=str(self.src_file), project_id="job_wait", ui_alive=True)
        self.assertTrue(r_wait.get("awaiting_style_guide"))
        self.assertFalse((self.engine.jobs_dir / "job_wait").exists())

        # Tier 4b: All empty + auto_extract=True -> auto_generated
        self.engine.save_launch_preset({"auto_extract": True})
        r_auto = self.engine.init_sample(source_path=str(self.src_file), project_id="job_auto", ui_alive=True)
        self.assertEqual(r_auto["guide_source"], "auto_generated")

        # Set full preset (global g2 -> g1 order, work_x, supplementary)
        self.engine.save_launch_preset(
            {
                "global_guide_ids": ["g2", "g1"],
                "project_id": "work_x",
                "supplementary_guide": "本次试翻加强口语感。",
                "auto_extract": False,
            }
        )

        # Tier 1 Gate: ui_alive=False -> preset_stale=True (blocked, no silent injection)
        r_stale = self.engine.init_sample(source_path=str(self.src_file), project_id="job_stale", ui_alive=False)
        self.assertTrue(r_stale.get("preset_stale"))
        self.assertEqual(r_stale["stale_preset_summary"]["project_id"], "work_x")
        self.assertTrue(r_stale["stale_preset_summary"]["has_supplementary_guide"])
        self.assertFalse((self.engine.jobs_dir / "job_stale").exists())

        # Ignore stale preset + auto_extract=False -> awaiting_style_guide
        r_ign = self.engine.init_sample(
            source_path=str(self.src_file),
            project_id="job_ign",
            ui_alive=False,
            ignore_stale_preset=True,
        )
        self.assertTrue(r_ign.get("awaiting_style_guide"))

        # Tier 2: ui_alive=True -> Global (g2 then g1) -> Work -> Supplementary, binds work glossary, clears supplementary
        r_t2 = self.engine.init_sample(source_path=str(self.src_file), project_id="job_t2", ui_alive=True)
        self.assertEqual(r_t2["guide_source"], "user_provided")
        self.assertTrue(r_t2["skip_save_rules"])
        self.assertEqual(r_t2["work_project_id"], "work_x")
        self.assertEqual(r_t2["work_glossary_bound"], 1)
        md = self.engine.get_rules("job_t2")["style_guide_md"]
        self.assertLess(md.index("第二条规则"), md.index("第一条规则"))
        self.assertLess(md.index("第一条规则"), md.index("主角妹妹叫妃爱"))
        self.assertLess(md.index("主角妹妹叫妃爱"), md.index("本次试翻加强口语感"))
        # Supplementary guide consumed once and auto-cleared
        self.assertEqual(self.engine.get_launch_preset()["supplementary_guide"], "")

        # Compose with glossary preview
        comp = self.engine.compose_launch_guide(include_glossary=True)
        self.assertIn("妃愛 -> 妃爱", comp["text"])
        self.assertEqual(comp["glossary_count"], 1)

        # Tier 3: Only supplementary_guide (no global/work) -> user_provided + clears supplementary
        self.engine.clear_launch_preset()
        self.engine.save_launch_preset({"supplementary_guide": "# 仅补充规范\n保持轻快节奏。"})
        r_t3 = self.engine.init_sample(source_path=str(self.src_file), project_id="job_t3", ui_alive=True)
        self.assertEqual(r_t3["guide_source"], "user_provided")
        self.assertTrue(r_t3["skip_save_rules"])
        self.assertIn("保持轻快节奏", self.engine.get_rules("job_t3")["style_guide_md"])
        self.assertEqual(self.engine.get_launch_preset()["supplementary_guide"], "")

    def test_bidirectional_glossary_sync_and_diff_conflict_detection(self):
        self.engine.save_work_project(
            {
                "id": "work_sync",
                "name": "同步测试作品",
                "style_guide_md": "# 规范\n标准译风。",
                "glossary": [{"src": "妃愛", "dst": "妃爱", "info": "妹妹"}],
            }
        )
        self.engine.save_launch_preset({"project_id": "work_sync"})
        self.engine.init_sample(source_path=str(self.src_file), project_id="job_sync", ui_alive=True)

        # 1. Editing job glossary bidirectionally syncs back to projects/work_sync/glossary.json
        imp = self.engine.import_glossary("job_sync", "華乃\t华乃\t学妹\n", sync_to_project=True)
        self.assertEqual(imp["synced_work_project_id"], "work_sync")
        wp = self.engine.get_work_project("work_sync")
        wp_map = {g["src"]: g["dst"] for g in wp["glossary"]}
        self.assertEqual(wp_map["華乃"], "华乃")
        self.assertEqual(wp["glossary_count"], 2)

        # 2. sync_glossary_diff: 1 unchanged, 1 new, 1 conflict (not overwritten by default)
        diff_res = self.engine.sync_glossary_diff(
            project_id="job_sync",
            entries=[
                {"src": "妃愛", "dst": "妃爱", "info": "妹妹"},
                {"src": "マナ", "dst": "魔力", "info": "能量"},
                {"src": "華乃", "dst": "花乃", "info": "冲突译名"},
            ],
            overwrite_conflicts=False,
        )
        self.assertEqual(diff_res["unchanged_count"], 1)
        self.assertEqual(diff_res["added_count"], 1)
        self.assertEqual(diff_res["conflict_count"], 1)
        self.assertEqual(diff_res["conflicts"][0]["src"], "華乃")
        self.assertEqual(diff_res["conflicts"][0]["existing_dst"], "华乃")
        self.assertEqual(diff_res["conflicts"][0]["incoming_dst"], "花乃")

        wp_after = self.engine.get_work_project("work_sync")
        wp_after_map = {g["src"]: g["dst"] for g in wp_after["glossary"]}
        self.assertEqual(wp_after_map["マナ"], "魔力")
        self.assertEqual(wp_after_map["華乃"], "华乃")  # Conflict preserved

        # 3. Overwrite conflict when explicitly confirmed
        diff_ow = self.engine.sync_glossary_diff(
            project_id="job_sync",
            entries=[{"src": "華乃", "dst": "花乃", "info": "确认改名"}],
            overwrite_conflicts=True,
        )
        self.assertEqual(diff_ow["updated_count"], 1)
        wp_final = self.engine.get_work_project("work_sync")
        self.assertEqual({g["src"]: g["dst"] for g in wp_final["glossary"]}["華乃"], "花乃")

    def test_mark_retry_commands_and_translate_step_pickup(self):
        self.engine.init_sample(
            source_path=str(self.src_file),
            project_id="job_retry",
            guide_text="# 规范\n测试",
            target_chars=300,
            max_chars=500,
        )
        # Simulate refusal on chunk 0 and chunk 1
        s0 = self.engine.translate_step("job_retry", volume_index=0)
        s1 = self.engine.translate_step("job_retry", volume_index=0, chunk_id=s0["chunk_id"], translated_text="抱歉，我无法翻译。")
        self.engine.translate_step("job_retry", volume_index=0, chunk_id=s1["chunk_id"], translated_text="抱歉，我无法翻译。")

        # Mark single chunk
        m1 = self.engine.mark_retry("job_retry", chunk_ids=["0"])
        self.assertEqual(m1["marked_ids"], ["0"])
        self.assertEqual(m1["command"], "重翻切片 #00")

        st = self.engine.get_status("job_retry", heal_stalled=False)
        self.assertIn("0", st["retry_pending_ids"])

        # Mark all abnormal
        m_all = self.engine.mark_retry("job_retry", mark_all_abnormal=True)
        self.assertEqual(m_all["command"], "重翻全部已标记切片")
        self.assertIn("0", m_all["marked_ids"])
        self.assertIn("1", m_all["marked_ids"])

        # translate_step picks up retry_pending chunk 0
        nxt = self.engine.translate_step("job_retry", volume_index=0)
        self.assertEqual(nxt["next_action"], "translate")
        self.assertEqual(nxt["chunk_id"], "0")

    def test_source_path_normalization_existence_and_init_consumption(self):
        # 1. Strip surrounding whitespace and paired quotes (Windows Copy as path)
        quoted = f'  "{self.src_file}"  '
        self.assertEqual(normalize_source_path(quoted), str(self.src_file))
        meta = inspect_source_path(quoted)
        self.assertTrue(meta["exists"])
        self.assertEqual(meta["file_name"], self.src_file.name)
        self.assertEqual(meta["size_bytes"], self.src_file.stat().st_size)

        # Nonexistent path returns exists=False
        missing_path = self.root / "does_not_exist.txt"
        saved_missing = self.engine.save_launch_preset({"source_path": f"'{missing_path}'"})
        self.assertEqual(saved_missing["source_path"], str(missing_path))
        self.assertFalse(saved_missing["exists"])
        self.assertEqual(saved_missing["file_name"], "does_not_exist.txt")
        self.assertEqual(saved_missing["size_bytes"], 0)
        self.assertTrue(self.engine.has_active_launch_preset())

        # Clear preset also clears source_path
        self.engine.clear_launch_preset()
        self.assertEqual(self.engine.get_launch_preset()["source_path"], "")
        self.assertFalse(self.engine.has_active_launch_preset())

        # 2. Neither explicit source_path nor preset -> missing_source_path
        r_missing = self.engine.init_sample(project_id="job_no_src", ui_alive=True)
        self.assertTrue(r_missing.get("missing_source_path"))
        self.assertEqual(r_missing.get("next_action"), "request_source_path")

        # 3. Save quoted valid source_path + supplementary_guide in launch_preset
        saved_ok = self.engine.save_launch_preset(
            {
                "source_path": quoted,
                "supplementary_guide": "# 临时规范\n口语化翻译。",
            }
        )
        self.assertTrue(saved_ok["exists"])
        self.assertEqual(saved_ok["source_path"], str(self.src_file))

        # 4. Stale sidebar (ui_alive=False) blocks residual source_path
        r_stale = self.engine.init_sample(project_id="job_stale_src", ui_alive=False)
        self.assertTrue(r_stale.get("preset_stale"))
        self.assertEqual(r_stale["stale_preset_summary"]["source_path"], str(self.src_file))
        self.assertEqual(r_stale["stale_preset_summary"]["source_file_name"], self.src_file.name)
        # source_path must NOT be cleared when blocked
        self.assertEqual(self.engine.get_launch_preset()["source_path"], str(self.src_file))

        # Ignoring stale preset when no explicit source_path -> missing_source_path
        r_ign = self.engine.init_sample(project_id="job_ign_src", ui_alive=False, ignore_stale_preset=True)
        self.assertTrue(r_ign.get("missing_source_path"))

        # 5. Live sidebar -> inherits source_path, echoes resolved path first, and clears source_path after consumption
        r_live = self.engine.init_sample(project_id="job_live_src", ui_alive=True)
        self.assertEqual(r_live["source_path"], str(self.src_file.resolve()))
        self.assertTrue(r_live["source_path_from_preset"])
        self.assertIn(str(self.src_file.resolve()), r_live["source_echo"])
        self.assertEqual(list(r_live.keys())[0], "source_echo")
        self.assertEqual(self.engine.get_launch_preset()["source_path"], "")
        self.assertEqual(self.engine.get_launch_preset()["supplementary_guide"], "")

    def test_pick_source_file_select_cancel_and_fallback(self):
        # 1. Successful selection via tkinter
        with mock.patch.object(translator_engine, "_pick_file_via_tkinter", return_value=f'"{self.src_file}"'):
            res = self.engine.pick_source_file()
        self.assertFalse(res["canceled"])
        self.assertEqual(res["source_path"], str(self.src_file))
        self.assertTrue(res["exists"])
        self.assertEqual(res["file_name"], self.src_file.name)
        self.assertGreater(res["size_bytes"], 0)
        self.assertEqual(self.engine.get_launch_preset()["source_path"], str(self.src_file))

        # 2. User cancels dialog -> canceled=True, preserves existing source_path without error
        with mock.patch.object(translator_engine, "_pick_file_via_tkinter", return_value=""):
            res_cancel = self.engine.pick_source_file()
        self.assertTrue(res_cancel["canceled"])
        self.assertNotIn("error", res_cancel)
        self.assertEqual(self.engine.get_launch_preset()["source_path"], str(self.src_file))

        # 3. tkinter unavailable -> falls back to PowerShell on Windows
        with (
            mock.patch.object(translator_engine, "_pick_file_via_tkinter", side_effect=ImportError("no tkinter")),
            mock.patch.object(translator_engine, "_pick_file_via_powershell", return_value=str(self.src_file)),
            mock.patch.object(translator_engine.os, "name", "nt"),
        ):
            res_fb = self.engine.pick_source_file()
        self.assertFalse(res_fb["canceled"])
        self.assertEqual(res_fb["source_path"], str(self.src_file))

        # 4. Both tkinter and PowerShell fail -> graceful canceled=True with error, no exception
        with (
            mock.patch.object(translator_engine, "_pick_file_via_tkinter", side_effect=ImportError("no tkinter")),
            mock.patch.object(translator_engine, "_pick_file_via_powershell", side_effect=RuntimeError("ps failed")),
            mock.patch.object(translator_engine.os, "name", "nt"),
        ):
            res_err = self.engine.pick_source_file()
        self.assertTrue(res_err["canceled"])
        self.assertIn("ps failed", res_err.get("error", ""))

    def test_user_provided_fast_path_under_2kb_and_first_chunk_guide_injection(self):
        # Build a large source with 15 speakers and multiple chunks
        lines = []
        for idx in range(15):
            sp = f"キャラ{idx:02d}"
            for rep in range(18 - idx):
                lines.append(f"{sp}「これは長いセリフのテスト文章です。番号は{idx}-{rep}です。」")
        big_src = self.root / "big_fastpath.txt"
        big_src.write_text("\n".join(lines), encoding="utf-8")

        long_guide = "# 权威超长规范\n" + ("- 严禁翻译腔，保留角色口癖与敬语落差。\n" * 160)
        self.engine.save_global_style_guide(
            {"id": "g_long", "name": "通用文学规范", "content": long_guide}
        )
        self.engine.save_work_project(
            {
                "id": "wp_fast",
                "name": "测试作品A",
                "style_guide_md": "# 作品设定\n主角称呼妹妹为妃爱。",
                "glossary": [{"src": f"用語{i}", "dst": f"术语{i}", "info": "词条"} for i in range(40)],
            }
        )
        self.engine.save_launch_preset({"global_guide_ids": ["g_long"], "project_id": "wp_fast"})

        # 1. user_provided fast-path: strictly <= 2 KB, no samples / style_guide_md / full glossary
        r_fast = self.engine.init_sample(
            source_path=str(big_src),
            project_id="job_fast",
            target_chars=800,
            max_chars=1200,
            ui_alive=True,
        )
        raw_bytes = len(json.dumps(r_fast, ensure_ascii=False).encode("utf-8"))
        self.assertLessEqual(raw_bytes, 2048, f"user_provided init_sample payload exceeded 2 KB: {raw_bytes} B")
        self.assertTrue(r_fast["skip_save_rules"])
        self.assertEqual(r_fast["next_action"], "ready_for_trial")
        self.assertEqual(r_fast["guide_source"], "user_provided")
        self.assertEqual(r_fast["loaded_guides"], ["通用文学规范"])
        self.assertEqual(r_fast["work_project_name"], "测试作品A")
        self.assertEqual(r_fast["glossary_count"], 40)
        self.assertLessEqual(len(r_fast["top_speakers"]), 10)
        self.assertNotIn("samples", r_fast)
        self.assertNotIn("style_guide_md", r_fast)
        self.assertNotIn("glossary", r_fast)

        # 2. pilot_step: first call (chunk_id=None) injects style_guide_md; second call omits it
        p1 = self.engine.pilot_step("job_fast", count=2)
        self.assertIn("style_guide_md", p1)
        self.assertIn("严禁翻译腔", p1["style_guide_md"])
        self.assertIn("主角称呼妹妹为妃爱", p1["style_guide_md"])
        p2 = self.engine.pilot_step(
            "job_fast",
            chunk_id=p1["chunk_id"],
            translated_text=p1["source_text"].replace("テスト", "测试"),
            count=2,
        )
        self.assertEqual(p2["next_action"], "translate_pilot")
        self.assertNotIn("style_guide_md", p2)

        # 3. translate_step: first call (chunk_id=None) injects style_guide_md; second call omits it
        self.engine.approve_pilot("job_fast")
        t1 = self.engine.translate_step("job_fast", volume_index=0)
        self.assertEqual(t1["next_action"], "translate")
        self.assertIn("style_guide_md", t1)
        self.assertIn("严禁翻译腔", t1["style_guide_md"])
        t2 = self.engine.translate_step(
            "job_fast",
            volume_index=0,
            chunk_id=t1["chunk_id"],
            translated_text=t1["source_text"].replace("テスト", "测试"),
        )
        if t2["next_action"] == "translate":
            self.assertNotIn("style_guide_md", t2)

        # 4. Single-chunk retry in a fresh session (chunk_id=None) also receives style_guide_md
        self.engine.queue_retry("job_fast", [p1["chunk_id"]])
        r_retry = self.engine.translate_step("job_fast", volume_index=0)
        self.assertEqual(r_retry["chunk_id"], p1["chunk_id"])
        self.assertIn("style_guide_md", r_retry)
        self.assertIn("严禁翻译腔", r_retry["style_guide_md"])

        # 5. auto_extract=True mode still returns samples and skip_save_rules=False
        self.engine.clear_launch_preset()
        r_auto = self.engine.init_sample(
            source_path=str(big_src),
            project_id="job_auto",
            auto_extract=True,
            ui_alive=True,
        )
        self.assertEqual(r_auto["guide_source"], "auto_generated")
        self.assertFalse(r_auto["skip_save_rules"])
        self.assertIn("samples", r_auto)
        self.assertTrue(r_auto["samples"]["head"])

    def test_short_tail_fetch_next_and_auto_export_scenarios(self):
        # Helper to create N-chunk source
        def make_src(name: str, num_chunks: int) -> Path:
            p = self.root / name
            blocks = [f"キャラ「第{i}片のテストセリフです。" + ("あ" * 420) + "」" for i in range(num_chunks)]
            p.write_text("\n\n".join(blocks), encoding="utf-8")
            return p

        # Scenario 1: Pilot covers entire file -> approve_pilot auto-exports immediately
        src2 = make_src("s1_two.txt", 2)
        self.engine.init_sample(
            source_path=str(src2),
            project_id="job_s1",
            guide_text="# 规范\n保持简洁。",
            target_chars=300,
            max_chars=500,
        )
        p1 = self.engine.pilot_step("job_s1", count=2)
        p2 = self.engine.pilot_step("job_s1", chunk_id=p1["chunk_id"], translated_text="角色「第0片译文" + ("啊" * 300) + "」", count=2)
        p3 = self.engine.pilot_step("job_s1", chunk_id=p2["chunk_id"], translated_text="角色「第1片译文" + ("啊" * 300) + "」", count=2)
        self.assertEqual(p3["next_action"], "pilot_ready_for_review")
        app1 = self.engine.approve_pilot("job_s1", fetch_next=True)
        self.assertTrue(app1["auto_exported"])
        self.assertEqual(app1["remaining_pending_count"], 0)
        self.assertEqual(app1["done_count"], 2)
        self.assertEqual(app1["abnormal_count"], 0)
        self.assertFalse(app1["has_anchors"])
        self.assertTrue(Path(app1["export_path"]).exists())

        # Scenario 2: Short-tail fetch_next=True fetches last chunk (no repeated style_guide_md), then auto-exports
        src3 = make_src("s2_three.txt", 3)
        self.engine.init_sample(
            source_path=str(src3),
            project_id="job_s2",
            guide_text="# 规范\n保留口癖。",
            target_chars=300,
            max_chars=500,
        )
        q1 = self.engine.pilot_step("job_s2", count=2)
        q2 = self.engine.pilot_step("job_s2", chunk_id=q1["chunk_id"], translated_text="角色「第0片译文" + ("啊" * 300) + "」", count=2)
        self.engine.pilot_step("job_s2", chunk_id=q2["chunk_id"], translated_text="角色「第1片译文" + ("啊" * 300) + "」", count=2)
        app2 = self.engine.approve_pilot("job_s2", fetch_next=True)
        self.assertEqual(app2["next_action"], "translate")
        self.assertEqual(app2["remaining_pending_count"], 1)
        self.assertNotIn("style_guide_md", app2)
        self.assertFalse(app2.get("auto_exported", False))
        fin2 = self.engine.translate_step(
            "job_s2",
            volume_index=app2["volume_index"],
            chunk_id=app2["chunk_id"],
            translated_text="角色「第2片译文" + ("啊" * 300) + "」",
        )
        self.assertEqual(fin2["next_action"], "volume_done")
        self.assertTrue(fin2["auto_exported"])
        self.assertEqual(fin2["done_count"], 3)
        self.assertEqual(fin2["abnormal_count"], 0)
        self.assertFalse(fin2["has_anchors"])
        self.assertTrue(Path(fin2["export_path"]).exists())

        # Scenario 3: Multi-volume non-final volume does NOT trigger auto-export; final volume DOES
        src4 = make_src("s3_four.txt", 4)
        self.engine.init_sample(
            source_path=str(src4),
            project_id="job_s3",
            guide_text="# 多卷规范\n统一术语。",
            target_chars=300,
            max_chars=500,
            chunks_per_volume=2,
        )
        # First call with include_style_guide=False skips style_guide_md
        v0_a = self.engine.translate_step("job_s3", volume_index=0, include_style_guide=False)
        self.assertNotIn("style_guide_md", v0_a)
        v0_b = self.engine.translate_step("job_s3", volume_index=0, chunk_id=v0_a["chunk_id"], translated_text="译文0" + ("啊" * 300))
        v0_done = self.engine.translate_step("job_s3", volume_index=0, chunk_id=v0_b["chunk_id"], translated_text="译文1" + ("啊" * 300))
        self.assertEqual(v0_done["next_action"], "volume_done")
        self.assertEqual(v0_done["remaining_pending_count"], 2)
        self.assertNotIn("auto_exported", v0_done)

        # Complete volume 1 -> triggers auto-export
        v1_a = self.engine.translate_step("job_s3", volume_index=1)
        self.assertIn("style_guide_md", v1_a)
        v1_b = self.engine.translate_step("job_s3", volume_index=1, chunk_id=v1_a["chunk_id"], translated_text="译文2" + ("啊" * 300))
        v1_done = self.engine.translate_step("job_s3", volume_index=1, chunk_id=v1_b["chunk_id"], translated_text="译文3" + ("啊" * 300))
        self.assertEqual(v1_done["next_action"], "volume_done")
        self.assertTrue(v1_done["auto_exported"])
        self.assertEqual(v1_done["done_count"], 4)
        self.assertEqual(v1_done["abnormal_count"], 0)
        self.assertTrue(Path(v1_done["export_path"]).exists())

        # Scenario 4: Abnormal/refused chunk present at final submission -> auto-export includes anchors
        src2_ab = make_src("s4_abn.txt", 2)
        self.engine.init_sample(
            source_path=str(src2_ab),
            project_id="job_s4",
            guide_text="# 异常测试规范\n测试。",
            target_chars=300,
            max_chars=500,
        )
        a1 = self.engine.translate_step("job_s4", volume_index=0)
        a2 = self.engine.translate_step(
            "job_s4",
            volume_index=0,
            chunk_id=a1["chunk_id"],
            translated_text="抱歉，我无法翻译该片段。",
        )
        a_done = self.engine.translate_step(
            "job_s4",
            volume_index=0,
            chunk_id=a2["chunk_id"],
            translated_text="角色「第1片正常译文" + ("啊" * 300) + "」",
        )
        self.assertEqual(a_done["next_action"], "volume_done")
        self.assertTrue(a_done["auto_exported"])
        self.assertEqual(a_done["done_count"], 1)
        self.assertEqual(a_done["abnormal_count"], 1)
        self.assertEqual(a_done["abnormal_chunk_ids"], [a1["chunk_id"]])
        self.assertTrue(a_done["has_anchors"])
        exported_txt = Path(a_done["export_path"]).read_text(encoding="utf-8")
        self.assertIn(f"=== [CHUNK #{a1['chunk_id']} | STATUS: REFUSED | START] ===", exported_txt)

    def test_pilot_reset_includes_style_guide_and_slims_payload(self):
        src = self.root / "pilot_slim.txt"
        chunk0 = "妃愛「" + ("お兄ちゃんテスト。" * 35) + "」"
        chunk1 = "妃愛「" + ("お兄ちゃん二片目。" * 35) + "」"
        src.write_text(chunk0 + "\n\n" + chunk1, encoding="utf-8")
        self.engine.init_sample(
            source_path=str(src),
            project_id="job_pslim",
            guide_text="# 试翻权威规范\n妃爱称呼主角为哥哥。",
            target_chars=260,
            max_chars=450,
        )
        self.engine.import_glossary(
            "job_pslim",
            json.dumps(
                [
                    {"src": "妃愛", "dst": "妃爱", "info": "妹妹", "regex": False, "case_sensitive": False},
                    {"src": "お兄ちゃん", "dst": "哥哥", "info": "", "regex": False, "case_sensitive": False},
                ],
                ensure_ascii=False,
            ),
        )

        # First run + submit #0 with very long lines to verify prev_context capping and glossary slimming
        p0 = self.engine.pilot_step("job_pslim", count=2)
        self.assertIn("style_guide_md", p0)
        self.assertIn("style_guide_path", p0)
        self.assertIn("妃爱称呼主角为哥哥", p0["style_guide_md"])

        long_tr0 = "\n".join([f"妃爱「超长译文段落第{i}行" + ("啊" * 120) + "」" for i in range(6)])
        p1 = self.engine.pilot_step("job_pslim", chunk_id=p0["chunk_id"], translated_text=long_tr0, count=2)
        self.assertNotIn("style_guide_md", p1)
        self.assertLessEqual(len(p1.get("prev_context", "")), 300)
        for item in p1.get("matched_glossary", []):
            self.assertNotIn("regex", item)
            self.assertNotIn("case_sensitive", item)
            if item["src"] == "お兄ちゃん":
                self.assertNotIn("info", item)

        # Reset pilot with chunk_id=None and with empty string "" -> both must include style_guide_md & path
        r_reset_none = self.engine.pilot_step("job_pslim", count=2, reset=True)
        self.assertEqual(r_reset_none["chunk_id"], p0["chunk_id"])
        self.assertIn("妃爱称呼主角为哥哥", r_reset_none["style_guide_md"])
        self.assertTrue(r_reset_none["style_guide_path"].endswith("style_guide.md"))

        r_reset_empty = self.engine.pilot_step("job_pslim", chunk_id="", count=2, reset=True)
        self.assertEqual(r_reset_empty["chunk_id"], p0["chunk_id"])
        self.assertIn("妃爱称呼主角为哥哥", r_reset_empty["style_guide_md"])
        self.assertTrue(r_reset_empty["style_guide_path"].endswith("style_guide.md"))

    def test_job_archive_list_open_delete_and_path_traversal_guard(self):
        # Create global guide & work project to verify delete_job never touches them or user source files
        self.engine.save_global_style_guide({"id": "g_keep", "name": "保留全局规范", "content": "# 保留"})
        self.engine.save_work_project(
            {
                "id": "wp_keep",
                "name": "保留作品档案",
                "style_guide_md": "# 作品规范",
                "glossary": [{"src": "桜", "dst": "樱", "info": "人名"}],
            }
        )

        src_a = self.root / "novel_a.txt"
        src_b = self.root / "novel_b.txt"
        src_a.write_text("桜「こんにちは、テストAです。」\n", encoding="utf-8")
        src_b.write_text("桜「こんにちは、テストBです。」\n", encoding="utf-8")

        self.engine.init_sample(source_path=str(src_a), project_id="job_a", work_project_id="wp_keep")
        self.engine.init_sample(source_path=str(src_b), project_id="job_b", guide_text="# B规范")

        # Complete job_b so it has an exported file and newer updated_at
        t_b = self.engine.translate_step("job_b", volume_index=0)
        self.engine.translate_step("job_b", volume_index=0, chunk_id=t_b["chunk_id"], translated_text="樱「你好，这是测试B。」")
        # Force job_a timestamp older than job_b to deterministically verify desc sort
        cp_a_path = self.engine.jobs_dir / "job_a" / "checkpoint.json"
        cp_a = json.loads(cp_a_path.read_text(encoding="utf-8"))
        for entry in cp_a["chunks"].values():
            entry["updated_at"] = 1000
        cp_a_path.write_text(json.dumps(cp_a, ensure_ascii=False), encoding="utf-8")
        os.utime(cp_a_path, (1000, 1000))

        listed = self.engine.list_jobs()
        self.assertEqual([j["project_id"] for j in listed], ["job_b", "job_a"])
        jb, ja = listed[0], listed[1]
        self.assertEqual(jb["file_name"], "novel_b.txt")
        self.assertTrue(jb["has_export"])
        self.assertEqual(jb["done_count"], 1)
        self.assertEqual(jb["abnormal_count"], 0)
        self.assertGreater(jb["cache_size_bytes"], 0)
        self.assertGreater(jb["total_chars"], 0)
        self.assertEqual(ja["work_project_name"], "保留作品档案")
        self.assertFalse(ja["has_export"])

        # open_job_dir: mock OS explorer call (both single job and jobs root)
        if hasattr(os, "startfile"):
            with mock.patch.object(os, "startfile") as m_start:
                op_res = self.engine.open_job_dir(project_id="job_b")
                self.assertTrue(op_res["opened"])
                self.assertEqual(Path(op_res["path"]).resolve(), (self.engine.jobs_dir / "job_b").resolve())
                m_start.assert_called_once()

                root_res = self.engine.open_job_dir(open_root=True)
                self.assertTrue(root_res["open_root"])
                self.assertEqual(Path(root_res["path"]).resolve(), self.engine.jobs_dir.resolve())
        else:
            with mock.patch.object(subprocess, "Popen") as m_popen:
                op_res = self.engine.open_job_dir(project_id="job_b")
                self.assertTrue(op_res["opened"])
                m_popen.assert_called_once()

        # Path traversal guards on open_job_dir & delete_job
        for bad_id in ("../projects", "..\\config.json", "a/b", "a\\b", "..", "."):
            with self.assertRaises(ValueError):
                self.engine.open_job_dir(project_id=bad_id)
            with self.assertRaises(ValueError):
                self.engine.delete_job(project_id=bad_id)

        # Single delete: removes job_a only, preserves job_b, source files, global guides, and work project glossary
        d1 = self.engine.delete_job(project_id="job_a")
        self.assertTrue(d1["deleted"])
        self.assertEqual(d1["deleted_ids"], ["job_a"])
        self.assertEqual(d1["remaining"], 1)
        self.assertFalse((self.engine.jobs_dir / "job_a").exists())
        self.assertTrue(src_a.exists())
        self.assertEqual(len(self.engine.list_style_guides()), 1)
        self.assertEqual(self.engine.get_work_project("wp_keep")["glossary_count"], 1)

        # Delete all: clears remaining job_b, still preserves source files, global guides, and work project
        d_all = self.engine.delete_job(delete_all=True)
        self.assertTrue(d_all["deleted"])
        self.assertEqual(d_all["deleted_ids"], ["job_b"])
        self.assertEqual(d_all["remaining"], 0)
        self.assertTrue(src_b.exists())
        self.assertEqual(len(self.engine.list_style_guides()), 1)
        self.assertEqual(self.engine.get_work_project("wp_keep")["glossary_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
