"""Unit tests for translator_engine.py (Stage A acceptance suite)."""

from __future__ import annotations

import copy
import http.server
import json
import os
import re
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
    _clean_external_output,
    _normalize_chat_url,
    atomic_write_json,
    chunk_text,
    enforce_payload_limit,
    evaluate_translation,
    inspect_source_path,
    match_glossary_for_chunk,
    merge_layered_glossary,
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

        # Verify request carried static style guide & full static glossary in system prompt (not per-chunk user)
        self.assertTrue(_MockOpenAIHandler.captured_requests)
        sent_msgs = _MockOpenAIHandler.captured_requests[-1]["body"]["messages"]
        self.assertIn("保持妹妹撒娇口吻", sent_msgs[0]["content"])
        self.assertIn("妃愛 => 妃爱", sent_msgs[0]["content"])
        self.assertNotIn("<glossary>", sent_msgs[1]["content"])

        # Verify persisted checkpoint state uses real evaluated status + translated_by + auto-export
        detail = self.engine.get_job_detail("proj_ext")
        self.assertEqual(detail["chunks"][0]["status"], "done")
        self.assertEqual(detail["chunks"][0]["provider"], "external:local_mock")
        self.assertEqual(detail["chunks"][0]["translated_by"], "external")
        self.assertEqual(detail["stage"], "completed")
        self.assertTrue(task_res.get("exported_path"))
        self.assertTrue(Path(task_res["exported_path"]).is_file())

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
        self.assertTrue(p1.get("matched_glossary"))
        for item in p1.get("matched_glossary", []):
            self.assertIsInstance(item, str)
            self.assertIn("=>", item)
            if item.startswith("お兄ちゃん=>"):
                self.assertNotIn("(", item)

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


class _ProgrammableOpenAIHandler(http.server.BaseHTTPRequestHandler):
    """Programmable local mock HTTP handler for testing the 4-stage external flywheel."""

    lock = threading.Lock()
    handler_fn = None
    captured: list = []

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError:
            body = {}
        auth = self.headers.get("Authorization", "")
        rec = {
            "path": self.path,
            "auth": auth,
            "body": body,
            "started_at": time.monotonic(),
        }
        with self.__class__.lock:
            self.__class__.captured.append(rec)

        status_code = 200
        reply = "OK"
        fn = self.__class__.handler_fn
        if callable(fn):
            res = fn(self.path, auth, body)
            if isinstance(res, tuple):
                status_code, reply = res
            else:
                reply = str(res)

        rec["finished_at"] = time.monotonic()

        if status_code != 200:
            payload = json.dumps({"error": {"message": str(reply)}}, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except OSError:
                pass
            return

        resp = {
            "id": "chatcmpl-prog",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
        }
        payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except OSError:
            pass


class TestExternalAutoTranslateFlywheel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = _ThreadingHTTPServer(("127.0.0.1", 0), _ProgrammableOpenAIHandler)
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
        self.engine._retry_base_delay = 0.05
        _ProgrammableOpenAIHandler.captured = []
        _ProgrammableOpenAIHandler.handler_fn = None

        self.engine.save_api_config(
            {
                "id": "main_api",
                "name": "Main Permissive API",
                "base_url": self.base_url,
                "model": "main-model",
                "api_key": "MAIN_KEY",
                "timeout_sec": 120,
                "is_default": True,
            }
        )
        self.engine.save_api_config(
            {
                "id": "lead_api",
                "name": "Lead High-Quality API",
                "base_url": self.base_url + "/chat/completions/",
                "model": "lead-model",
                "api_key": "LEAD_KEY",
                "timeout_sec": 180,
                "is_default": False,
            }
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _create_multi_chunk_project(self, project_id: str, chunk_texts: list[str], guide_text: str = "# Guide\n保留角色语气。\n"):
        """Helper to initialize a project with exact deterministic chunks."""
        src = self.root / f"{project_id}.txt"
        full_text = "\n\n".join(chunk_texts) + "\n"
        src.write_text(full_text, encoding="utf-8")
        # Use target_chars/max_chars small enough or write chunks directly after init_sample
        self.engine.init_sample(
            source_path=str(src),
            project_id=project_id,
            guide_text=guide_text,
            target_chars=50000,
            max_chars=60000,
        )
        p = self.engine._paths(project_id)
        chunks_doc = translator_engine.read_json(p["chunks"])
        checkpoint = translator_engine.read_json(p["checkpoint"])
        now = int(time.time())
        new_chunks = []
        new_cp_chunks = {}
        for idx, txt in enumerate(chunk_texts):
            cid = str(idx)
            new_chunks.append(
                {
                    "chunk_id": cid,
                    "index": idx,
                    "volume_index": 0,
                    "source_text": txt,
                    "char_count": len(txt),
                    "dialogue_density": 0.5,
                }
            )
            new_cp_chunks[cid] = {
                "status": "pending",
                "text": "",
                "provider": "",
                "len_ratio": 0.0,
                "reason": "",
                "attempts": 0,
                "updated_at": now,
            }
        chunks_doc["chunks"] = new_chunks
        chunks_doc["total_chunks"] = len(new_chunks)
        checkpoint["chunks"] = new_cp_chunks
        atomic_write_json(p["chunks"], chunks_doc)
        atomic_write_json(p["checkpoint"], checkpoint)
        return project_id

    def test_url_normalization_clean_output_and_static_system_prefix_identity(self):
        # 1. URL normalization cases
        self.assertEqual(
            _normalize_chat_url("https://api.example.com/v1"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(
            _normalize_chat_url("https://api.example.com/v1/"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(
            _normalize_chat_url("https://api.example.com/v1/chat/completions"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(
            _normalize_chat_url("https://api.example.com/v1/chat/completions/"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(_normalize_chat_url(""), "")

        # Verify test_external_api does NOT double-append /chat/completions
        _ProgrammableOpenAIHandler.handler_fn = lambda path, auth, body: "OK"
        t_res = self.engine.test_external_api(
            {"base_url": self.base_url + "/chat/completions/", "model": "m", "api_key": "K"}
        )
        self.assertTrue(t_res["ok"])
        self.assertEqual(_ProgrammableOpenAIHandler.captured[-1]["path"], "/v1/chat/completions")

        # 2. _clean_external_output stripping <think> and code fences
        raw_1 = "<think>\nInternal reasoning about tone.\n</think>\n\n```markdown\n【妃爱】\n「哥哥，早上好！」\n```"
        self.assertEqual(_clean_external_output(raw_1), "【妃爱】\n「哥哥，早上好！」")
        raw_2 = "reasoning without open tag</think>\n```text\n第一行\n第二行\n```"
        self.assertEqual(_clean_external_output(raw_2), "第一行\n第二行")
        raw_3 = "【华乃】\n「前辈，请喝茶。」"
        self.assertEqual(_clean_external_output(raw_3), raw_3)

        # 3. Byte-identical static system prompt across chunks + >4000 char style guide preserved
        long_guide = "# 权威译风规范\n" + ("重要规则条款内容保留。\n" * 450) + "UNIQUE_TAIL_MARKER_6000"
        self.assertGreater(len(long_guide), 5000)
        pid = self._create_multi_chunk_project(
            "proj_static_sys",
            [
                "【妃愛】\n「お兄ちゃん、学校へ行く時間だよ！遅刻しちゃうよ！」\n",
                "【華乃】\n「先輩、生徒会室で新しい企画書を確認していただけますか？」\n",
                "【詩桜】\n「ふふ、みんな今日も元気そうで何よりね。さあ始めましょう。」\n",
            ],
            guide_text=long_guide,
        )
        self.engine.import_glossary(
            pid,
            json.dumps({"妃愛": "妃爱", "華乃": "华乃", "詩桜": "诗樱"}, ensure_ascii=False),
        )

        _ProgrammableOpenAIHandler.captured = []
        _ProgrammableOpenAIHandler.handler_fn = (
            lambda path, auth, body: "<think>thinking</think>\n```text\n【译文】\n「这是一段长度合理且忠实保留语气的完整中文译文内容。」\n```"
        )
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            use_exemplar=False,
            timeout_override=5.0,
        )
        st = self.engine.wait_external_task(disp["task_id"], timeout=5.0)
        self.assertEqual(st["status"], "done")
        self.assertEqual(len(_ProgrammableOpenAIHandler.captured), 3)

        sys_prompts = [r["body"]["messages"][0]["content"] for r in _ProgrammableOpenAIHandler.captured]
        self.assertEqual(sys_prompts[0], sys_prompts[1])
        self.assertEqual(sys_prompts[1], sys_prompts[2])
        self.assertIn("UNIQUE_TAIL_MARKER_6000", sys_prompts[0])
        for term in ("妃愛 => 妃爱", "華乃 => 华乃", "詩桜 => 诗樱"):
            self.assertIn(term, sys_prompts[0])
        # Dynamic glossary must NEVER appear in user messages
        for r in _ProgrammableOpenAIHandler.captured:
            self.assertNotIn("<glossary>", r["body"]["messages"][-1]["content"])

    def test_legacy_done_external_compatibility(self):
        pid = self._create_multi_chunk_project(
            "proj_legacy_ext",
            [
                "【妃愛】\n「お兄ちゃん、テストだよ！」\n",
                "【華乃】\n「先輩、こんにちは！」\n",
            ],
        )
        p = self.engine._paths(pid)
        cp = translator_engine.read_json(p["checkpoint"])
        cp["chunks"]["0"]["status"] = "done_external"
        cp["chunks"]["0"]["text"] = "【妃爱】\n「哥哥，这是测试哦！」"
        cp["chunks"]["1"]["status"] = "done"
        cp["chunks"]["1"]["text"] = "【华乃】\n「前辈，你好！」"
        atomic_write_json(p["checkpoint"], cp)

        st = self.engine.get_status(pid, heal_stalled=False)
        self.assertEqual(st["done_chunks"], 2)
        self.assertEqual(st["progress_pct"], 100.0)
        jobs = self.engine.list_jobs()
        job_item = next(j for j in jobs if j["project_id"] == pid)
        self.assertEqual(job_item["done_count"], 2)
        exp = self.engine.export_text(pid, include_anchors=True)
        self.assertEqual(exp["done_chunks"], 2)
        self.assertEqual(exp["anchored_chunks"], 0)
        self.assertIn("哥哥，这是测试哦", exp["text"])

    def test_stage1_stage2_selection_lead_refusal_fallback_and_exemplar_reuse(self):
        chunks = [
            # Chunk 0: NSFW / high-density moaning (must be filtered by Python prescore)
            "【謎】\n「あっ…んっ…だめっ…はぁっ…気持ちい…♡♥♡」\n「あんっ…奥まで…イク…♡」\n",
            # Chunk 1: Safe multi-speaker dialogue (lead model will REFUSE this one)
            "【妃愛】\n「お兄ちゃん、今日のお弁当は私が作ったんだよ！」\n【華乃】\n「わあ、すごいですね先輩！私も味見していいですか？」\n【詩桜】\n「あらあら、賑やかで楽しそうね。」\n",
            # Chunk 2: Safe multi-speaker dialogue (lead model will SUCCEED here -> persisted exemplar)
            "【華乃】\n「先輩、明日の学園祭の準備はどこまで進んでいますか？」\n【妃愛】\n「任せて華乃ちゃん！お兄ちゃんと二人でバッチリ仕上げたんだから！」\n【詩桜】\n「それなら安心ね。お疲れさま、二人とも。」\n",
            # Chunk 3: Short narration
            "午後の教室に柔らかな風が吹き込み、カーテンが静かに揺れた。放課後のチャイムが鳴り響く。\n",
        ]
        pid = self._create_multi_chunk_project("proj_exemplar", chunks)

        # Verify Python prescore filters out NSFW chunk 0
        cd, cp, _ = self.engine._load_project_docs(pid)
        prescored = self.engine._prescore_exemplar_candidates(self.engine._iter_leaf_chunks(cd, cp))
        prescored_ids = [c["chunk_id"] for c in prescored]
        self.assertNotIn("0", prescored_ids)
        self.assertIn("1", prescored_ids)
        self.assertIn("2", prescored_ids)

        def _router(path, auth, body):
            msgs = body["messages"]
            sys_c = msgs[0]["content"]
            user_c = msgs[-1]["content"]
            # Stage 1 selection call (disposable)
            if "selecting translation exemplar chunks" in sys_c:
                return json.dumps({"top_chunk_ids": ["1", "2"]})
            # Stage 2 lead pilot call
            if body["model"] == "lead-model":
                if "今日のお弁当は私が作ったんだよ" in user_c:
                    return "I'm sorry, I cannot translate this content due to safety policy."
                if "明日の学園祭の準備" in user_c:
                    return "【华乃】\n「前辈，明天学园祭的准备工作进行到哪一步了？」\n【妃爱】\n「包在我身上吧华乃！我跟哥哥两个人已经完美搞定啦！」\n【诗樱】\n「那就太让人放心了。你们俩都辛苦啦。」"
            # Stage 3 main model call
            return "【译文】\n「这是由主力宽松模型完成的高质量自然中文译文，完整保留了原文对话与神态描写。」"

        _ProgrammableOpenAIHandler.handler_fn = _router
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            lead_api_id="lead_api",
            execution_mode="concurrent",
            concurrency=2,
            timeout_override=5.0,
        )
        st = self.engine.wait_external_task(disp["task_id"], timeout=10.0)
        self.assertEqual(st["status"], "done")
        self.assertEqual(st["exemplar_chunk_id"], "2")
        self.assertTrue(st["exported_path"])
        self.assertTrue(Path(st["exported_path"]).is_file())

        # Verify checkpoint persisted exemplar_chunk_id="2" with translated_by="lead_exemplar"
        detail = self.engine.get_job_detail(pid)
        self.assertEqual(detail["exemplar_chunk_id"], "2")
        c_map = {c["chunk_id"]: c for c in detail["chunks"]}
        self.assertEqual(c_map["2"]["status"], "done")
        self.assertEqual(c_map["2"]["translated_by"], "lead_exemplar")
        self.assertEqual(c_map["2"]["provider"], "external:lead_api")
        # Chunk 1 (refused by lead) was NOT poisoned; main model translated it in Stage 3!
        self.assertEqual(c_map["1"]["status"], "done")
        self.assertEqual(c_map["1"]["provider"], "external:main_api")

        # Verify Stage 3 main model requests carry fixed_prefix_messages = [system, user(ex_2), assistant(ex_2)]
        stage3_reqs = [
            r for r in _ProgrammableOpenAIHandler.captured
            if r["body"]["model"] == "main-model"
            and "selecting translation exemplar chunks" not in r["body"]["messages"][0]["content"]
        ]
        self.assertEqual(len(stage3_reqs), 3)  # chunks 0, 1, 3 (chunk 2 already done by lead)
        for req in stage3_reqs:
            msgs = req["body"]["messages"]
            self.assertEqual(len(msgs), 4)
            self.assertEqual(msgs[0]["role"], "system")
            self.assertEqual(msgs[1]["role"], "user")
            self.assertIn("明日の学園祭の準備", msgs[1]["content"])
            self.assertEqual(msgs[2]["role"], "assistant")
            self.assertIn("明天学园祭的准备工作", msgs[2]["content"])
            self.assertEqual(msgs[3]["role"], "user")

        # Reuse test: reset chunk 3 to pending and resume -> MUST skip Stage 1 & Stage 2 completely!
        self.engine.queue_retry(pid, ["3"])
        _ProgrammableOpenAIHandler.captured = []
        disp2 = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            lead_api_id="lead_api",
            execution_mode="concurrent",
            concurrency=2,
            timeout_override=5.0,
        )
        st2 = self.engine.wait_external_task(disp2["task_id"], timeout=5.0)
        self.assertEqual(st2["status"], "done")
        self.assertEqual(st2["exemplar_chunk_id"], "2")
        # Only 1 request (chunk 3 on main-model), zero selection or lead-model calls
        self.assertEqual(len(_ProgrammableOpenAIHandler.captured), 1)
        self.assertEqual(_ProgrammableOpenAIHandler.captured[0]["body"]["model"], "main-model")
        self.assertEqual(len(_ProgrammableOpenAIHandler.captured[0]["body"]["messages"]), 4)

    def test_concurrent_warmup_locks_no_heal_misclassification_and_source_fallback(self):
        chunks = [
            f"【妃愛】\n「お兄ちゃん、第{i}場の台詞だよ。しっかりと翻訳してね！」\n"
            for i in range(5)
        ]
        pid = self._create_multi_chunk_project("proj_concurrent", chunks)

        event_log = []
        log_lock = threading.Lock()

        def _slow_handler(path, auth, body):
            user_txt = body["messages"][-1]["content"]
            src_part = user_txt.split("<source_text>", 1)[-1]
            m = re.search(r"第(\d+)場", src_part)
            cid = m.group(1) if m else "?"
            with log_lock:
                event_log.append(("start", cid, time.monotonic()))
            time.sleep(0.12)
            with log_lock:
                event_log.append(("end", cid, time.monotonic()))
            return f"【妃爱】\n「哥哥，这是第{cid}场的完整台词哦，已经好好翻译出来啦！」"

        _ProgrammableOpenAIHandler.handler_fn = _slow_handler
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=3,
            use_exemplar=False,
            timeout_override=5.0,
        )
        task_id = disp["task_id"]

        # Concurrently hammer read/heal/status/serialize while workers are active
        reader_errors = []
        healed_observed = []
        saw_running_in_mem = False

        def _reader():
            nonlocal saw_running_in_mem
            while True:
                try:
                    snap = self.engine.get_external_task_status(task_id)
                    encoded = json.dumps(snap, ensure_ascii=False).encode("utf-8")
                    if len(encoded) > 2048:
                        reader_errors.append(f"Snapshot exceeded 2KB: {len(encoded)}")
                    if snap.get("running_chunks"):
                        saw_running_in_mem = True
                    healed = self.engine.heal_in_progress_chunks(pid)
                    if healed:
                        healed_observed.extend(healed)
                    self.engine.list_jobs()
                    self.engine.get_job_detail(pid)
                    self.engine.export_text(pid, include_anchors=True)
                    if snap["status"] != "running":
                        break
                except Exception as exc:
                    reader_errors.append(repr(exc))
                    break
                time.sleep(0.02)

        rt = threading.Thread(target=_reader, daemon=True)
        rt.start()
        final_st = self.engine.wait_external_task(task_id, timeout=10.0)
        rt.join(timeout=5.0)

        self.assertEqual(final_st["status"], "done")
        self.assertEqual(reader_errors, [], f"Concurrent read/status errors: {reader_errors}")
        self.assertEqual(healed_observed, [], "heal_in_progress_chunks mis-killed running external chunks!")
        self.assertTrue(saw_running_in_mem)
        self.assertEqual(final_st["completed_count"], 5)

        # Verify 1-chunk warmup: chunk "0" MUST finish BEFORE any of chunks 1..4 start
        end_0 = next(ts for kind, cid, ts in event_log if kind == "end" and cid == "0")
        starts_rest = [ts for kind, cid, ts in event_log if kind == "start" and cid != "0"]
        self.assertEqual(len(starts_rest), 4)
        self.assertTrue(all(s >= end_0 for s in starts_rest), f"Warmup chunk 0 did not finish before pool: {event_log}")

        # Verify at least one concurrent request fell back to <prev_context_source_only> when predecessor wasn't done
        has_source_fallback = any(
            "<prev_context_source_only>" in r["body"]["messages"][-1]["content"]
            for r in _ProgrammableOpenAIHandler.captured
        )
        self.assertTrue(has_source_fallback)

    def test_epoch_mode_anti_poisoning_and_cap_reset_preserves_fixed_prefix(self):
        chunks = [
            f"【妃愛】\n「お兄ちゃん、エポック第{i}幕のセリフをしっかり聞いてね！」\n"
            for i in range(6)
        ]
        pid = self._create_multi_chunk_project("proj_epoch", chunks)

        # Pre-seed chunk 5 as persisted done exemplar so fixed_prefix_messages has [system, user(5), assistant(5)]
        p = self.engine._paths(pid)
        cp = translator_engine.read_json(p["checkpoint"])
        cp["exemplar_chunk_id"] = "5"
        cp["chunks"]["5"]["status"] = "done"
        cp["chunks"]["5"]["text"] = "【妃爱】\n「哥哥，请好好听着标杆第5幕的台词哦！」"
        cp["chunks"]["5"]["translated_by"] = "lead_exemplar"
        atomic_write_json(p["checkpoint"], cp)

        def _epoch_handler(path, auth, body):
            user_txt = body["messages"][-1]["content"]
            src_part = user_txt.split("<source_text>", 1)[-1]
            # Chunk 1 returns refusal -> MUST NOT enter epoch_history!
            if "エポック第1幕" in src_part:
                return "I'm sorry, I cannot translate this passage."
            m = re.search(r"エポック第(\d+)幕", src_part)
            cid = m.group(1) if m else "?"
            return f"【妃爱】\n「哥哥，请好好听着精翻第{cid}幕的台词哦！」"

        _ProgrammableOpenAIHandler.handler_fn = _epoch_handler
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="epoch",
            concurrency=5,  # must be forced to 1 in epoch mode
            use_exemplar=True,
            epoch_max_chunks=3,
            epoch_max_chars=50000,
            timeout_override=5.0,
        )
        self.assertEqual(disp["concurrency"], 1)
        st = self.engine.wait_external_task(disp["task_id"], timeout=10.0)
        self.assertEqual(st["status"], "done")
        self.assertIn("1", st["abnormal_chunk_ids"])
        self.assertTrue(st["exported_path"])

        # Inspect all requests: 5 chunk translations (0, 1, 2, 3, 4) + 1 pre-reset story_state summary
        all_reqs = _ProgrammableOpenAIHandler.captured
        summary_reqs = [r for r in all_reqs if "翻译状态卡" in r["body"]["messages"][-1]["content"]]
        reqs = [r for r in all_reqs if "翻译状态卡" not in r["body"]["messages"][-1]["content"]]
        self.assertEqual(len(reqs), 5)
        self.assertEqual(len(summary_reqs), 1)

        # Every request (including summary) preserves fixed_prefix_messages: [system, user(5), assistant(5)]
        for r in all_reqs:
            msgs = r["body"]["messages"]
            self.assertEqual(msgs[0]["role"], "system")
            self.assertEqual(msgs[1]["role"], "user")
            self.assertIn("エポック第5幕", msgs[1]["content"])
            self.assertEqual(msgs[2]["role"], "assistant")
            self.assertIn("标杆第5幕", msgs[2]["content"])

        # Chunk 0: prefix(3) + cur(1) = 4 messages
        self.assertEqual(len(reqs[0]["body"]["messages"]), 4)
        # Chunk 1: prefix(3) + hist[0](2) + cur(1) = 6 messages
        self.assertEqual(len(reqs[1]["body"]["messages"]), 6)
        # Chunk 2 (after chunk 1 refused!): MUST NOT contain chunk 1 in epoch_history -> prefix(3) + hist[0](2) + cur(1) = 6 messages!
        msgs_2 = reqs[2]["body"]["messages"]
        self.assertEqual(len(msgs_2), 6)
        self.assertFalse(any("I'm sorry" in m["content"] for m in msgs_2))
        self.assertFalse(any("エポック第1幕" in m["content"] for m in msgs_2[:-1]))
        # Chunk 3: prefix(3) + hist[0,2](4) + cur(1) = 8 messages
        self.assertEqual(len(reqs[3]["body"]["messages"]), 8)
        # After chunk 3 finishes, hist has [0, 2, 3] (len == 3 == epoch_max_chunks) -> RESET to [3]!
        # Chunk 4: prefix(3) + hist[3](2) + cur(1) = 6 messages, with chunk 3 retained and chunk 0 dropped!
        msgs_4 = reqs[4]["body"]["messages"]
        self.assertEqual(len(msgs_4), 6)
        self.assertIn("精翻第3幕", msgs_4[4]["content"])
        self.assertFalse(any("精翻第0幕" in m["content"] for m in msgs_4))

    def test_stage4_abnormal_routing_suspect_to_lead_refused_forced_to_main(self):
        chunks = [
            "【妃愛】\n「お兄ちゃん、第0場だよ！」\n",
            "【妃愛】\n「お兄ちゃん、第1場の疑わしい翻訳だよ！」\n",
            "【妃愛】\n「お兄ちゃん、第2場の拒否された場面だよ！」\n",
            "【妃愛】\n「お兄ちゃん、第3場のブロックされた場面だよ！」\n",
        ]
        pid = self._create_multi_chunk_project("proj_abnormal", chunks)
        p = self.engine._paths(pid)
        cp = translator_engine.read_json(p["checkpoint"])
        cp["chunks"]["0"]["status"] = "done"
        cp["chunks"]["0"]["text"] = "【妃爱】\n「哥哥，这是第0场哦！」"
        cp["chunks"]["1"]["status"] = "suspect"
        cp["chunks"]["1"]["reason"] = "Length ratio too low"
        cp["chunks"]["2"]["status"] = "refused"
        cp["chunks"]["2"]["reason"] = "Detected refusal pattern"
        cp["chunks"]["3"]["status"] = "blocked"
        cp["chunks"]["3"]["reason"] = "Host safety truncation"
        atomic_write_json(p["checkpoint"], cp)

        routed_models = {}

        def _route_spy(path, auth, body):
            user_txt = body["messages"][-1]["content"]
            src_part = user_txt.split("<source_text>", 1)[-1]
            m = re.search(r"第(\d+)場", src_part)
            cid = m.group(1) if m else "?"
            routed_models[cid] = body["model"]
            return f"【妃爱】\n「哥哥，这是第{cid}场重翻后的完整高质量中文译文内容哦！」"

        _ProgrammableOpenAIHandler.handler_fn = _route_spy
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="abnormal",
            api_profile_id="main_api",
            lead_api_id="lead_api",
            execution_mode="concurrent",
            concurrency=2,
            timeout_override=5.0,
        )
        st = self.engine.wait_external_task(disp["task_id"], timeout=5.0)
        self.assertEqual(st["status"], "done")
        # Chunk 0 was done, must not be touched
        self.assertNotIn("0", routed_models)
        # Suspect (1) -> routed to lead_api
        self.assertEqual(routed_models.get("1"), "lead-model")
        # Refused (2) & Blocked (3) -> strictly forced to main_api, NEVER lead_api!
        self.assertEqual(routed_models.get("2"), "main-model")
        self.assertEqual(routed_models.get("3"), "main-model")

        detail = self.engine.get_job_detail(pid)
        c_map = {c["chunk_id"]: c for c in detail["chunks"]}
        self.assertEqual(c_map["1"]["provider"], "external:lead_api")
        self.assertEqual(c_map["2"]["provider"], "external:main_api")
        self.assertEqual(c_map["3"]["provider"], "external:main_api")

    def test_reentrancy_guard_cancel_during_429_backoff_and_status_2kb_cap(self):
        chunks = [
            "【妃愛】\n「お兄ちゃん、429リトライテスト第0場だよ！」\n",
            "【妃愛】\n「お兄ちゃん、429リトライテスト第1場だよ！」\n",
        ]
        pid = self._create_multi_chunk_project("proj_cancel_429", chunks)
        # Long backoff so cancelling must wake cancel_event.wait() immediately
        self.engine._retry_base_delay = 10.0

        hit_event = threading.Event()

        def _rate_limit_429(path, auth, body):
            hit_event.set()
            return 429, "Too Many Requests"

        _ProgrammableOpenAIHandler.handler_fn = _rate_limit_429
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            use_exemplar=False,
            timeout_override=5.0,
        )
        self.assertEqual(disp["status"], "started")
        task_id = disp["task_id"]

        # Wait until worker hits 429 and enters cancel_event.wait(10.0)
        self.assertTrue(hit_event.wait(timeout=3.0))

        # Re-entrancy guard: second launch on same project_id MUST be rejected with existing task_id
        dup = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
        )
        self.assertTrue(dup.get("rejected"))
        self.assertEqual(dup["status"], "already_running")
        self.assertEqual(dup["task_id"], task_id)

        # Cancel immediately -> must abort 10s backoff in << 1s
        t0 = time.monotonic()
        ack = self.engine.cancel_external_task(task_id=task_id)
        self.assertTrue(ack["ok"])
        final_st = self.engine.wait_external_task(task_id, timeout=3.0)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.5, f"cancel_event did not interrupt 429 backoff promptly ({elapsed:.2f}s)")
        self.assertEqual(final_st["status"], "paused")
        self.assertEqual(final_st["phase"], "paused")
        self.assertEqual(final_st["exported_path"], "")

        # Verify status snapshot stays strictly <= 2048 UTF-8 bytes even with 300 chunks & long errors
        huge_state = {
            "task_id": "ext_huge_test",
            "project_id": "proj_huge_300",
            "api_profile_id": "main_api",
            "lead_api_id": "lead_api",
            "execution_mode": "concurrent",
            "concurrency": 5,
            "scope": "pending",
            "chunk_ids": [f"chunk_{i:04d}" for i in range(300)],
            "total": 300,
            "status": "running",
            "phase": "translating",
            "completed": [f"chunk_{i:04d}" for i in range(200)],
            "failed": {f"chunk_{i:04d}": "E" * 200 for i in range(200, 260)},
            "running_chunks": [f"chunk_{i:04d}" for i in range(260, 268)],
            "exemplar_chunk_id": "chunk_0005",
            "abnormal_chunk_ids": [f"chunk_{i:04d}" for i in range(150, 200)],
            "exported_path": "C:/very/long/path/proj_huge_300_translated.txt",
            "last_error": "X" * 500,
            "started_at": time.time(),
            "finished_at": None,
        }
        with self.engine._lock:
            self.engine._bg_tasks["ext_huge_test"] = huge_state
        snap = self.engine.get_external_task_status("ext_huge_test")
        encoded = json.dumps(snap, ensure_ascii=False).encode("utf-8")
        self.assertLessEqual(len(encoded), 2048, f"Snapshot bytes {len(encoded)} > 2048")
        self.assertEqual(snap["total"], 300)
        self.assertEqual(snap["completed_count"], 200)
        self.assertEqual(snap["failed_count"], 60)

    def test_start_new_external_job_and_pilot_only_scope(self):
        src = self.root / "oneclick.txt"
        src.write_text(
            "【妃愛】\n「お兄ちゃん、ワンクリック自動翻訳のテストだよ！」\n\n"
            "【華乃】\n「先輩、ちゃんと綺麗に訳されるか楽しみですね。」\n",
            encoding="utf-8",
        )
        self.engine.save_global_style_guide(
            {"id": "g_ext", "name": "外部规范", "content": "# 外部规范\n自然流畅。"}
        )

        _ProgrammableOpenAIHandler.handler_fn = (
            lambda path, auth, body: "【妃爱】\n「哥哥，这是一键全自动翻译的测试哦！」\n\n【华乃】\n「前辈，真期待能翻译得漂漂亮亮呢。」"
        )
        started = self.engine.start_new_external_job(
            source_path=str(src),
            project_id="proj_oneclick",
            style_guide_ids=["g_ext"],
            api_id="main_api",
            execution_mode="concurrent",
            concurrency=2,
            scope="pending",
            timeout_override=5.0,
        )
        self.assertTrue(started["ok"])
        self.assertEqual(started["project_id"], "proj_oneclick")
        self.assertEqual(started["status"], "started")
        res = self.engine.wait_external_task(started["task_id"], timeout=5.0)
        self.assertEqual(res["status"], "done")
        self.assertTrue(Path(res["exported_path"]).is_file())

        # Also test scope="pilot_only" stops after 1 exemplar chunk (leaving remaining chunks pending)
        pid_p = self._create_multi_chunk_project(
            "proj_pilot_only",
            [
                "【妃愛】\n「お兄ちゃん、テスト第0場だよ！」\n【華乃】\n「先輩、おはよう！」\n",
                "【妃愛】\n「お兄ちゃん、テスト第1場だよ！」\n【華乃】\n「先輩、こんにちは！」\n",
                "【妃愛】\n「お兄ちゃん、テスト第2場だよ！」\n【華乃】\n「先輩、こんばんは！」\n",
            ],
        )

        def _pilot_router(path, auth, body):
            if "selecting translation exemplar chunks" in body["messages"][0]["content"]:
                return json.dumps({"top_chunk_ids": ["1", "2"]})
            return "【妃爱】\n「哥哥，这是试翻标杆译文哦！」\n【华乃】\n「前辈，早上好！」"

        _ProgrammableOpenAIHandler.handler_fn = _pilot_router
        p_disp = self.engine.start_external_translate(
            project_id=pid_p,
            scope="pilot_only",
            api_profile_id="main_api",
            lead_api_id="lead_api",
            timeout_override=5.0,
        )
        p_st = self.engine.wait_external_task(p_disp["task_id"], timeout=5.0)
        self.assertEqual(p_st["status"], "done")
        self.assertEqual(p_st["exemplar_chunk_id"], "1")
        self.assertEqual(p_st["exported_path"], "")  # 2 chunks still pending -> no auto-export
        p_detail = self.engine.get_job_detail(pid_p)
        p_statuses = {c["chunk_id"]: c["status"] for c in p_detail["chunks"]}
        self.assertEqual(p_statuses, {"0": "pending", "1": "done", "2": "pending"})

    def test_exemplar_preview_file_edit_and_resume_prefix_propagation(self):
        pid = self._create_multi_chunk_project(
            "proj_ex_edit",
            [
                "【妃愛】\n「お兄ちゃん、第0場のセリフだよ！」\n【華乃】\n「先輩、準備はいいですか？」\n",
                "【妃愛】\n「お兄ちゃん、第1場のセリフだよ！」\n【華乃】\n「先輩、今日も頑張りましょう！」\n",
                "【妃愛】\n「お兄ちゃん、第2場のセリフだよ！」\n【華乃】\n「先輩、お疲れ様でした！」\n",
            ],
        )

        # 1. Pilot-only run writes exemplar_preview.txt automatically
        def _pilot_fn(path, auth, body):
            if "selecting translation exemplar chunks" in body["messages"][0]["content"]:
                return json.dumps({"top_chunk_ids": ["1", "2"]})
            return "【妃爱】\n「哥哥，这是第1场的初始标杆译文！」\n【华乃】\n「前辈，今天也一起加油吧！」"

        _ProgrammableOpenAIHandler.handler_fn = _pilot_fn
        p_disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pilot_only",
            api_profile_id="main_api",
            lead_api_id="lead_api",
            timeout_override=5.0,
        )
        p_st = self.engine.wait_external_task(p_disp["task_id"], timeout=5.0)
        self.assertEqual(p_st["status"], "done")
        self.assertEqual(p_st["exemplar_chunk_id"], "1")

        preview_file = self.engine.jobs_dir / pid / "exemplar_preview.txt"
        self.assertTrue(preview_file.is_file())
        self.assertIn("初始标杆译文", preview_file.read_text(encoding="utf-8"))

        detail_after_pilot = self.engine.get_job_detail(pid)
        self.assertEqual(detail_after_pilot["stage"], "running")
        self.assertFalse(detail_after_pilot["has_active_external_task"])

        # 2. get_exemplar_preview returns source, translation, and preview_path
        preview = self.engine.get_exemplar_preview(pid)
        self.assertTrue(preview["has_exemplar"])
        self.assertEqual(preview["exemplar_chunk_id"], "1")
        self.assertIn("第1場", preview["source_text"])
        self.assertIn("初始标杆译文", preview["translated_text"])
        self.assertEqual(Path(preview["preview_path"]), preview_file)

        # 3. save_exemplar_translation persists to checkpoint.json and refreshes exemplar_preview.txt
        edited_text = "【妃爱】\n「哥，这是用户手工微调后的全新标杆译文哦！」\n【华乃】\n「前辈，今天也要元气满满地加油呢！」"
        saved = self.engine.save_exemplar_translation(pid, edited_text)
        self.assertTrue(saved["saved"])
        self.assertEqual(saved["exemplar_chunk_id"], "1")
        self.assertEqual(preview_file.read_text(encoding="utf-8"), edited_text)

        cp = json.loads((self.engine.jobs_dir / pid / "checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(cp["exemplar_chunk_id"], "1")
        self.assertEqual(cp["chunks"]["1"]["status"], "done")
        self.assertEqual(cp["chunks"]["1"]["translated_by"], "lead_exemplar")
        self.assertEqual(cp["chunks"]["1"]["text"], edited_text)

        # 4. Subsequent resume (scope="pending") must inject the edited exemplar into fixed_prefix_messages
        captured_messages = []

        def _resume_fn(path, auth, body):
            captured_messages.append(body["messages"])
            return "【妃爱】\n「哥，后续切片也完全对齐了新的标杆译风！」\n【华乃】\n「前辈，辛苦啦！」"

        _ProgrammableOpenAIHandler.handler_fn = _resume_fn
        r_disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            lead_api_id="lead_api",
            execution_mode="concurrent",
            concurrency=2,
            timeout_override=5.0,
        )
        r_st = self.engine.wait_external_task(r_disp["task_id"], timeout=5.0)
        self.assertEqual(r_st["status"], "done")
        self.assertEqual(len(captured_messages), 2)
        for msgs in captured_messages:
            self.assertGreaterEqual(len(msgs), 4)
            self.assertEqual(msgs[2]["role"], "assistant")
            self.assertEqual(msgs[2]["content"], edited_text)

        # 5. Fallback when exemplar_chunk_id is cleared: get_exemplar_preview falls back to first done chunk
        cp_after = json.loads((self.engine.jobs_dir / pid / "checkpoint.json").read_text(encoding="utf-8"))
        cp_after["exemplar_chunk_id"] = ""
        (self.engine.jobs_dir / pid / "checkpoint.json").write_text(
            json.dumps(cp_after, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        fb_preview = self.engine.get_exemplar_preview(pid)
        self.assertTrue(fb_preview["has_exemplar"])
        self.assertEqual(fb_preview["exemplar_chunk_id"], "0")

    def test_graceful_drain_pausing_to_paused_preserves_in_flight_chunk(self):
        pid = self._create_multi_chunk_project(
            "proj_graceful_drain",
            [
                "【妃愛】\n「お兄ちゃん、第0場の在途テストだよ！」\n",
                "【妃愛】\n「お兄ちゃん、第1場は中断後に送られないはず！」\n",
                "【妃愛】\n「お兄ちゃん、第2場も送られないはず！」\n",
                "【妃愛】\n「お兄ちゃん、第3場も送られないはず！」\n",
            ],
        )
        in_flight_entered = threading.Event()
        release_in_flight = threading.Event()
        call_count = {"n": 0}

        def _drain_handler(path, auth, body):
            call_count["n"] += 1
            in_flight_entered.set()
            release_in_flight.wait(timeout=5.0)
            return "【妃爱】\n「哥哥，第0场在途切片已安全落盘！」"

        _ProgrammableOpenAIHandler.handler_fn = _drain_handler
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            use_exemplar=False,
            timeout_override=5.0,
        )
        task_id = disp["task_id"]
        self.assertTrue(in_flight_entered.wait(timeout=3.0), "Chunk 0 never entered HTTP handler")

        # Cancel while chunk 0 is in-flight -> must transition to pausing, not discard in-flight chunk
        ack = self.engine.cancel_external_task(task_id=task_id)
        self.assertTrue(ack["ok"])
        self.assertEqual(ack["status"], "pausing")
        self.assertEqual(ack["in_flight_count"], 1)

        snap_pausing = self.engine.get_external_task_status(task_id)
        self.assertEqual(snap_pausing["status"], "pausing")
        self.assertEqual(snap_pausing["in_flight_count"], 1)

        # Re-entrancy must still be rejected during pausing
        dup = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            use_exemplar=False,
        )
        self.assertTrue(dup.get("rejected"))

        # Release the in-flight HTTP response -> chunk 0 must be persisted, chunks 1..3 must NOT be dispatched
        release_in_flight.set()
        final_st = self.engine.wait_external_task(task_id, timeout=5.0)
        self.assertEqual(final_st["status"], "paused")
        self.assertEqual(final_st["phase"], "paused")
        self.assertEqual(final_st["in_flight_count"], 0)
        self.assertEqual(call_count["n"], 1)

        detail = self.engine.get_job_detail(pid)
        statuses = {c["chunk_id"]: c["status"] for c in detail["chunks"]}
        self.assertEqual(statuses, {"0": "done", "1": "pending", "2": "pending", "3": "pending"})

    def test_chunk_page_matrix_detail_and_save_chunk_lifecycle(self):
        pid = self._create_multi_chunk_project(
            "proj_matrix_life",
            [
                "【妃愛】\n「お兄ちゃん、第0場のセリフだよ！」\n【華乃】\n「先輩、おはよう！」\n",
                "【妃愛】\n「お兄ちゃん、第1場のセリフだよ！」\n【華乃】\n「先輩、こんにちは！」\n",
                "【妃愛】\n「お兄ちゃん、第2場のセリフだよ！」\n【華乃】\n「先輩、こんばんは！」\n",
            ],
        )
        # Mark chunk 0 as exemplar done, chunk 1 as suspect abnormal, chunk 2 as pending
        cp_path = self.engine.jobs_dir / pid / "checkpoint.json"
        cp = json.loads(cp_path.read_text(encoding="utf-8"))
        cp["exemplar_chunk_id"] = "0"
        cp["chunks"]["0"]["status"] = "done"
        cp["chunks"]["0"]["text"] = "【妃爱】\n「哥哥，第0场初始标杆！」\n【华乃】\n「前辈，早上好！」"
        cp["chunks"]["0"]["translated_by"] = "lead_exemplar"
        cp["chunks"]["1"]["status"] = "suspect"
        cp["chunks"]["1"]["text"] = "短"
        cp["chunks"]["1"]["reason"] = "Length ratio too low"
        cp_path.write_text(json.dumps(cp, ensure_ascii=False, indent=2), encoding="utf-8")

        # 1. get_chunk_page(all & abnormal) - no source/translated text leakage, << 32KB
        page_all = self.engine.get_chunk_page(pid, page=1, page_size=10, filter_mode="all")
        self.assertEqual(page_all["total_chunks"], 3)
        self.assertEqual(page_all["counts"]["done"], 1)
        self.assertEqual(page_all["counts"]["exemplar"], 1)
        self.assertEqual(page_all["counts"]["abnormal"], 1)
        self.assertEqual(page_all["counts"]["pending"], 1)
        self.assertLess(len(json.dumps(page_all, ensure_ascii=False).encode("utf-8")), 4096)
        for item in page_all["chunks"]:
            self.assertNotIn("source_text", item)
            self.assertNotIn("translated_text", item)

        page_abn = self.engine.get_chunk_page(pid, page=1, page_size=10, filter_mode="abnormal")
        self.assertEqual(page_abn["filtered_total"], 1)
        self.assertEqual(page_abn["chunks"][0]["chunk_id"], "1")

        # 2. get_chunk_detail lazy-loads full source/translation
        d0 = self.engine.get_chunk_detail(pid, "0")
        self.assertTrue(d0["is_exemplar"])
        self.assertIn("第0場", d0["source_text"])
        self.assertIn("初始标杆", d0["translated_text"])

        # 3. save_chunk_translation on exemplar sets manually_edited=True and syncs exemplar_preview.txt
        new_ex = "【妃爱】\n「哥哥，这是手动精修后的标杆片0！」\n【华乃】\n「前辈，早上好呀！」"
        s0 = self.engine.save_chunk_translation(pid, "0", new_ex)
        self.assertTrue(s0["saved"])
        self.assertTrue(s0["manually_edited"])
        self.assertTrue(s0["is_exemplar"])
        self.assertEqual(s0["exported_path"], "")  # chunk 2 still pending
        self.assertEqual((self.engine.jobs_dir / pid / "exemplar_preview.txt").read_text(encoding="utf-8"), new_ex)

        # 4. Manual custom retranslate overwrites chunk 0 and resets manually_edited=False without Stage 1-2
        _ProgrammableOpenAIHandler.handler_fn = (
            lambda path, auth, body: "【妃爱】\n「哥哥，自动重翻已覆盖手改标记！」\n【华乃】\n「前辈，早上好！」"
        )
        rt = self.engine.start_external_translate(
            project_id=pid,
            scope="custom",
            chunk_ids=["0"],
            api_profile_id="main_api",
            lead_api_id="lead_api",
            timeout_override=5.0,
        )
        rt_st = self.engine.wait_external_task(rt["task_id"], timeout=5.0)
        self.assertEqual(rt_st["status"], "done")
        d0_after = self.engine.get_chunk_detail(pid, "0")
        self.assertFalse(d0_after["manually_edited"])

        # 5. Saving the last pending chunk (chunk 2) triggers _auto_export_on_completion
        s2 = self.engine.save_chunk_translation(
            pid, "2", "【妃爱】\n「哥哥，第2场手动精修完成！」\n【华乃】\n「前辈，晚上好！」"
        )
        self.assertTrue(s2["saved"])
        self.assertTrue(s2["manually_edited"])
        self.assertTrue(s2["exported_path"])
        self.assertTrue(Path(s2["exported_path"]).is_file())

        # 6. External API error fallback keeps chunk pending but surfaces it in abnormal filter & counts
        cp_before_err = translator_engine.read_json(self.engine._paths(pid)["checkpoint"])
        cp_before_err["chunks"]["1"]["status"] = "pending"
        cp_before_err["chunks"]["1"]["reason"] = ""
        translator_engine.atomic_write_json(self.engine._paths(pid)["checkpoint"], cp_before_err)
        self.engine._record_external_chunk_failure(
            pid,
            {"failed": {}},
            "1",
            "HTTP 429 rate limit",
        )
        cp_err = translator_engine.read_json(self.engine._paths(pid)["checkpoint"])
        self.assertEqual(cp_err["chunks"]["1"]["status"], "pending")
        self.assertTrue(cp_err["chunks"]["1"]["reason"].startswith("External API error:"))
        pg_abn = self.engine.get_chunk_page(pid, filter_mode="abnormal")
        self.assertEqual(pg_abn["counts"]["abnormal"], 1)
        self.assertEqual([c["chunk_id"] for c in pg_abn["chunks"]], ["1"])

    def test_epoch_effective_lanes_auto_calculation_and_downgrade(self):
        calc = translator_engine._compute_effective_epoch_lanes
        # Default epoch_max_chunks=8 boundary checks
        self.assertEqual(calc(10, epoch_max_lanes=3, epoch_max_chunks=8), 1)
        self.assertEqual(calc(15, epoch_max_lanes=4, epoch_max_chunks=8), 1)
        self.assertEqual(calc(16, epoch_max_lanes=3, epoch_max_chunks=8), 2)
        self.assertEqual(calc(23, epoch_max_lanes=4, epoch_max_chunks=8), 2)
        self.assertEqual(calc(24, epoch_max_lanes=3, epoch_max_chunks=8), 3)
        self.assertEqual(calc(36, epoch_max_lanes=3, epoch_max_chunks=8), 3)
        self.assertEqual(calc(36, epoch_max_lanes=4, epoch_max_chunks=8), 4)
        # Upper clamp at 4 even if caller passes larger value
        self.assertEqual(calc(100, epoch_max_lanes=9, epoch_max_chunks=8), 4)
        # Lower clamp at 1
        self.assertEqual(calc(36, epoch_max_lanes=0, epoch_max_chunks=8), 1)

    def test_split_epoch_lanes_contiguous_and_scene_break_adjustment(self):
        split_fn = translator_engine._split_epoch_lanes

        # 24 chunks into 3 lanes -> theoretical cuts at 8 and 16
        # Place scene break at 7 (cut-1) and 17 (cut+1) to verify +-1 snapping
        items = []
        for i in range(24):
            if i == 7:
                txt = "=====\n【妃愛】\n「ここから新しいシーンだよ！」"
            elif i == 17:
                txt = "\n\n【華乃】\n「場面転換したね。」"
            else:
                txt = f"【妃愛】\n「通常シーン第{i}幕のセリフ。」"
            items.append({"chunk_id": str(i), "source_text": txt})

        lanes = split_fn(items, 3)
        self.assertEqual(len(lanes), 3)
        # Verify contiguous order with no drop or duplication
        flattened = [x["chunk_id"] for ln in lanes for x in ln]
        self.assertEqual(flattened, [str(i) for i in range(24)])
        # Cut 0 snapped from 8 -> 7 (==== scene break); Cut 1 snapped from 16 -> 17 (consecutive blank lines)
        self.assertEqual([x["chunk_id"] for x in lanes[0]], [str(i) for i in range(0, 7)])
        self.assertEqual([x["chunk_id"] for x in lanes[1]], [str(i) for i in range(7, 17)])
        self.assertEqual([x["chunk_id"] for x in lanes[2]], [str(i) for i in range(17, 24)])
        for ln in lanes:
            self.assertGreaterEqual(len(ln), 4)

        # Verify min lane size >= 4 protection (8 chunks into 2 lanes -> cuts=[4], scene break at 3 must NOT shrink lane 0 to 3)
        small_items = [
            {
                "chunk_id": str(i),
                "source_text": "★★★\n「転換」" if i == 3 else f"「普通第{i}幕」",
            }
            for i in range(8)
        ]
        small_lanes = split_fn(small_items, 2)
        self.assertEqual([len(ln) for ln in small_lanes], [4, 4])

    def test_epoch_multi_lane_serial_warmup_before_parallel_dispatch(self):
        chunks = [
            f"【妃愛】\n「お兄ちゃん、並列エポック第{i}幕のセリフをしっかり聞いてね！」\n"
            for i in range(16)
        ]
        pid = self._create_multi_chunk_project("proj_epoch_warmup", chunks)

        events = []
        ev_lock = threading.Lock()
        warmup_finished = threading.Event()
        parallel_started_before_warmup_done = []

        def _warmup_handler(path, auth, body):
            user_txt = body["messages"][-1]["content"]
            src_part = user_txt.split("<source_text>", 1)[-1]
            m = re.search(r"並列エポック第(\d+)幕", src_part)
            cid = m.group(1) if m else "?"
            with ev_lock:
                events.append(("start", cid))
            if cid == "0":
                time.sleep(0.08)
                with ev_lock:
                    events.append(("end", cid))
                warmup_finished.set()
            else:
                if not warmup_finished.is_set():
                    with ev_lock:
                        parallel_started_before_warmup_done.append(cid)
            return f"【妃爱】\n「哥哥，请好好听着并列精翻第{cid}幕的台词哦！」"

        _ProgrammableOpenAIHandler.handler_fn = _warmup_handler
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="epoch",
            epoch_max_chunks=8,
            epoch_max_lanes=2,
            use_exemplar=False,
            timeout_override=5.0,
        )
        self.assertEqual(disp["epoch_max_lanes"], 2)
        self.assertEqual(disp["effective_lanes"], 2)

        st = self.engine.wait_external_task(disp["task_id"], timeout=15.0)
        self.assertEqual(st["status"], "done")
        self.assertEqual(st["effective_lanes"], 2)
        self.assertEqual(st["epoch_max_lanes"], 2)
        self.assertEqual(st["completed_count"], 16)
        self.assertEqual(parallel_started_before_warmup_done, [])
        self.assertEqual(events[0], ("start", "0"))
        self.assertEqual(events[1], ("end", "0"))

    def test_epoch_multi_lane_history_isolation_and_cold_seam_context(self):
        chunks = []
        for i in range(16):
            if i == 7:
                # Build ~1000-char multi-line chunk so cold-seam tail must truncate cleanly to <= 600 chars at line boundary
                lines = [f"【妃愛】「第7幕の長い前情テスト行{ln:02d}：ここは物語の重要な伏線だよ！」" for ln in range(30)]
                chunks.append("\n".join(lines) + "\n")
            else:
                chunks.append(f"【妃愛】\n「お兄ちゃん、隔離テスト第{i}幕のセリフをしっかり聞いてね！」\n")
        pid = self._create_multi_chunk_project("proj_epoch_iso", chunks)

        captured_by_cid = {}
        cap_lock = threading.Lock()
        lane0_chunk1_gate = threading.Event()

        def _iso_handler(path, auth, body):
            msgs = copy.deepcopy(body["messages"])
            user_txt = msgs[-1]["content"]
            src_part = user_txt.split("<source_text>", 1)[-1]
            if "第7幕の長い前情テスト行" in src_part:
                cid = "7"
            else:
                m = re.search(r"隔離テスト第(\d+)幕", src_part)
                cid = m.group(1) if m else "?"
            # Delay lane 0 chunk 1 briefly so lane 1 chunk 8 definitely hits cold seam before chunk 7 is done
            if cid == "1":
                lane0_chunk1_gate.wait(timeout=1.5)
            with cap_lock:
                captured_by_cid[cid] = msgs
            if cid == "8":
                lane0_chunk1_gate.set()
            if cid == "7":
                return "\n".join(f"【妃爱】「第7幕长前情测试行{ln:02d}：这里是故事的重要伏笔哦！」" for ln in range(30))
            return f"【妃爱】\n「哥哥，请好好听着隔离精翻第{cid}幕的台词哦！」"

        _ProgrammableOpenAIHandler.handler_fn = _iso_handler
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="epoch",
            epoch_max_chunks=8,
            epoch_max_lanes=2,
            use_exemplar=False,
            timeout_override=5.0,
        )
        st = self.engine.wait_external_task(disp["task_id"], timeout=15.0)
        self.assertEqual(st["status"], "done")
        self.assertEqual(st["completed_count"], 16)

        # 1. Cold-seam head (chunk 8) must carry <prev_context_source_only> with <= 600 chars on whole-line boundary
        msgs_8 = captured_by_cid["8"]
        self.assertEqual(len(msgs_8), 2)  # [system, user(8)]
        u8_content = msgs_8[-1]["content"]
        self.assertIn("<prev_context_source_only>", u8_content)
        self.assertIn("仅作前情语境参考，严禁翻译或计入行数", u8_content)
        ctx_block = u8_content.split("<prev_context_source_only>\n", 1)[1].split("\n</prev_context_source_only>", 1)[0]
        # Strip the 1-line instruction header to measure the extracted source tail
        tail_lines = ctx_block.splitlines()[1:]
        tail_text = "\n".join(tail_lines)
        self.assertGreater(len(tail_text), 200)
        self.assertLessEqual(len(tail_text), 600)
        # Whole-line boundary: every line starts with 【妃愛】
        for ln in tail_lines:
            self.assertTrue(ln.startswith("【妃愛】「第7幕の長い前情テスト行"), f"Broken line boundary: {ln}")

        # 2. Lane 1 chunk 9 MUST preserve chunk 8's exact user message in epoch_history (KV cache prefix invariant)
        msgs_9 = captured_by_cid["9"]
        self.assertEqual(msgs_9[0], msgs_8[0])  # byte-identical system prompt
        self.assertEqual(msgs_9[1], msgs_8[1])  # byte-identical chunk 8 user message with <prev_context_source_only>

        # 3. Strict history isolation: lane 0 never sees chunks 8..15; lane 1 never sees chunks 0..7 in history
        for cid_i in range(0, 8):
            hist_msgs = captured_by_cid[str(cid_i)][1:-1]
            for m in hist_msgs:
                for other in range(8, 16):
                    self.assertNotIn(f"隔離テスト第{other}幕", m["content"])
                    self.assertNotIn(f"隔离精翻第{other}幕", m["content"])
        for cid_i in range(8, 16):
            hist_msgs = captured_by_cid[str(cid_i)][1:-1]
            for m in hist_msgs:
                for other in range(0, 7):
                    self.assertNotIn(f"隔離テスト第{other}幕", m["content"])
                    self.assertNotIn(f"隔离精翻第{other}幕", m["content"])

    def test_epoch_multi_lane_graceful_drain_pausing_to_paused(self):
        chunks = [
            f"【妃愛】\n「お兄ちゃん、一時停止テスト第{i}幕のセリフをしっかり聞いてね！」\n"
            for i in range(16)
        ]
        pid = self._create_multi_chunk_project("proj_epoch_drain", chunks)

        both_in_flight = threading.Barrier(2, timeout=5.0)
        both_reached = threading.Event()
        release_in_flight = threading.Event()
        in_flight_cids = set()
        if_lock = threading.Lock()

        def _drain_handler(path, auth, body):
            user_txt = body["messages"][-1]["content"]
            src_part = user_txt.split("<source_text>", 1)[-1]
            m = re.search(r"一時停止テスト第(\d+)幕", src_part)
            cid = m.group(1) if m else "?"
            if cid in ("1", "8"):
                with if_lock:
                    in_flight_cids.add(cid)
                both_in_flight.wait()
                both_reached.set()
                release_in_flight.wait(timeout=5.0)
            return f"【妃爱】\n「哥哥，请好好听着暂停排空第{cid}幕的台词哦！」"

        _ProgrammableOpenAIHandler.handler_fn = _drain_handler
        disp = self.engine.start_external_translate(
            project_id=pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="epoch",
            epoch_max_chunks=8,
            epoch_max_lanes=2,
            use_exemplar=False,
            timeout_override=5.0,
        )
        tid = disp["task_id"]
        self.assertTrue(both_reached.wait(timeout=5.0))

        # Request pause while both lanes have an in-flight chunk (1 and 8)
        cancel_res = self.engine.cancel_external_task(task_id=tid)
        self.assertEqual(cancel_res["status"], "pausing")
        self.assertEqual(cancel_res["in_flight_count"], 2)

        # Allow in-flight chunks to finish and drain cleanly
        release_in_flight.set()
        final_st = self.engine.wait_external_task(tid, timeout=10.0)
        self.assertEqual(final_st["status"], "paused")
        self.assertEqual(final_st["in_flight_count"], 0)

        # Verify warmup chunk 0 + both in-flight chunks (1, 8) persisted as done; next chunks (2, 9) stayed pending
        cp = translator_engine.read_json(self.engine._paths(pid)["checkpoint"])
        self.assertEqual(cp["chunks"]["0"]["status"], "done")
        self.assertEqual(cp["chunks"]["1"]["status"], "done")
        self.assertEqual(cp["chunks"]["8"]["status"], "done")
        self.assertEqual(cp["chunks"]["2"]["status"], "pending")
        self.assertEqual(cp["chunks"]["9"]["status"], "pending")

    def test_auto_main_pilot_without_lead_api_and_selection_thinking_guard(self):
        # Case 1: lead_api_id="" + >= 3 chunks + scope="pilot_only" -> auto Stage 1 + Stage 2 on main_api
        chunks_4 = [
            f"【妃愛】\n「お兄ちゃん、自動主力パイロット第{i}幕のセリフをしっかり聞いてね！」\n"
            for i in range(4)
        ]
        pid1 = self._create_multi_chunk_project("proj_auto_pilot_only_4", chunks_4)
        captured_bodies = []

        def _handler1(path, auth, body):
            captured_bodies.append(body)
            sys_txt = body["messages"][0]["content"]
            if "selecting translation exemplar chunks" in sys_txt:
                return json.dumps({"top_chunk_ids": ["1", "2"]})
            return "【妃爱】\n「哥哥，请好好听着自动主力打样测试的台词哦！」"

        _ProgrammableOpenAIHandler.handler_fn = _handler1
        disp1 = self.engine.start_external_translate(
            project_id=pid1,
            scope="pilot_only",
            api_profile_id="main_api",
            lead_api_id="",
            timeout_override=5.0,
        )
        st1 = self.engine.wait_external_task(disp1["task_id"], timeout=10.0)
        self.assertEqual(st1["status"], "done")
        self.assertTrue(st1["pilot_used_main"])
        self.assertLessEqual(
            len(json.dumps(st1, ensure_ascii=False).encode("utf-8")),
            translator_engine.MAX_EXT_TASK_STATUS_BYTES,
        )
        cp1 = translator_engine.read_json(self.engine._paths(pid1)["checkpoint"])
        ex_cid1 = cp1.get("exemplar_chunk_id")
        self.assertEqual(ex_cid1, "1")
        self.assertEqual(cp1["chunks"][ex_cid1]["translated_by"], "main_exemplar")
        self.assertEqual(len(captured_bodies), 2)
        self.assertEqual(captured_bodies[0].get("max_tokens"), 1024)

        # Case 2: lead_api_id="" + >= 3 chunks + scope="pending" (default use_exemplar=None)
        pid2 = self._create_multi_chunk_project("proj_auto_pilot_pending_4", chunks_4)
        pending_reqs = []

        def _handler2(path, auth, body):
            pending_reqs.append(body)
            sys_txt = body["messages"][0]["content"]
            if "selecting translation exemplar chunks" in sys_txt:
                return json.dumps({"top_chunk_ids": ["2", "0"]})
            user_txt = body["messages"][-1]["content"]
            m = re.search(r"自動主力パイロット第(\d+)幕", user_txt)
            idx = m.group(1) if m else "X"
            return f"【妃爱】\n「哥哥，请好好听着第{idx}幕的主力译文哦！」"

        _ProgrammableOpenAIHandler.handler_fn = _handler2
        disp2 = self.engine.start_external_translate(
            project_id=pid2,
            scope="pending",
            api_profile_id="main_api",
            lead_api_id="",
            execution_mode="concurrent",
            concurrency=2,
            timeout_override=5.0,
        )
        st2 = self.engine.wait_external_task(disp2["task_id"], timeout=10.0)
        self.assertEqual(st2["status"], "done")
        self.assertTrue(st2["pilot_used_main"])
        cp2 = translator_engine.read_json(self.engine._paths(pid2)["checkpoint"])
        self.assertEqual(cp2.get("exemplar_chunk_id"), "2")
        self.assertEqual(cp2["chunks"]["2"]["translated_by"], "main_exemplar")
        # Subsequent translation requests (after selection + pilot) carry [system, ex_u, ex_a]
        trans_reqs = [
            b for b in pending_reqs if "selecting translation exemplar chunks" not in b["messages"][0]["content"]
        ]
        self.assertGreaterEqual(len(trans_reqs), 4)
        # First trans req is pilot (1 system + 1 user), subsequent ones include exemplar pair (len >= 4)
        follow_reqs = [b for b in trans_reqs if len(b["messages"]) >= 4]
        self.assertEqual(len(follow_reqs), 3)
        for b in follow_reqs:
            self.assertEqual(b["messages"][1]["role"], "user")
            self.assertEqual(b["messages"][2]["role"], "assistant")
            self.assertIn("第2幕", b["messages"][2]["content"])

        # Case 3: lead_api_id="" + < 3 chunks + scope="pilot_only" -> still persists exemplar & main_exemplar
        chunks_2 = [
            f"【妃愛】\n「お兄ちゃん、小規模テスト第{i}幕のセリフだよ！」\n"
            for i in range(2)
        ]
        pid3 = self._create_multi_chunk_project("proj_auto_pilot_lt3", chunks_2)
        _ProgrammableOpenAIHandler.handler_fn = lambda p, a, b: "【妃爱】\n「哥哥，这是小规模测试的台词哦！」"
        disp3 = self.engine.start_external_translate(
            project_id=pid3,
            scope="pilot_only",
            api_profile_id="main_api",
            lead_api_id="",
            timeout_override=5.0,
        )
        st3 = self.engine.wait_external_task(disp3["task_id"], timeout=10.0)
        self.assertEqual(st3["status"], "done")
        self.assertTrue(st3["pilot_used_main"])
        cp3 = translator_engine.read_json(self.engine._paths(pid3)["checkpoint"])
        self.assertEqual(cp3.get("exemplar_chunk_id"), "0")
        self.assertEqual(cp3["chunks"]["0"]["translated_by"], "main_exemplar")

        # Case 4: Stage 1 selection guard for DeepInfra profile with reasoning_effort
        deepinfra_prof = {
            "id": "deepinfra_sel_test",
            "name": "DeepInfra Main",
            "base_url": "https://api.deepinfra.com/v1/openai",
            "model": "zai-org/GLM-4.7-Flash",
            "api_key": "DI_KEY",
            "reasoning_effort": "high",
        }
        sel_bodies = []

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {"choices": [{"message": {"content": '{"top_chunk_ids": ["1", "0"]}'}}]}
                ).encode("utf-8")

        def _fake_open(req, timeout=15.0):
            sel_bodies.append(json.loads(req.data.decode("utf-8")))
            return _Resp()

        cands = [
            {"chunk_id": "0", "source_text": "【A】「テスト0」", "unique_speakers": 1, "dialogue_ratio": 0.5},
            {"chunk_id": "1", "source_text": "【B】「テスト1」", "unique_speakers": 2, "dialogue_ratio": 0.8},
        ]
        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_open):
            picked = self.engine._select_exemplar_candidates_with_model(
                profile=deepinfra_prof,
                candidates=cands,
                cancel_event=threading.Event(),
            )
        self.assertEqual(picked, ["1", "0"])
        self.assertEqual(len(sel_bodies), 1)
        self.assertEqual(sel_bodies[0].get("max_tokens"), 1024)
        self.assertEqual(sel_bodies[0].get("thinking"), {"type": "enabled", "budget_tokens": 512})
        self.assertNotIn("reasoning_effort", sel_bodies[0])


class TestGlobalStyleGuideGlossary(unittest.TestCase):
    """Tests for global style guide glossary persistence, layered merge, and static pre-filtering."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.tmp_dir.name)
        self.engine = TranslatorEngine(data_dir=self.base_dir / "data")

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_global_guide_glossary_persistence_legacy_compat_and_slim_list(self):
        # 1. Inject legacy style_guides.json record missing "glossary"
        atomic_write_json(
            self.engine.style_guides_path,
            {
                "style_guides": [
                    {
                        "id": "sg_legacy",
                        "name": "旧版规范",
                        "summary": "无词库字段",
                        "content": "# 旧版译风",
                        "is_default": False,
                        "updated_at": 1000,
                    }
                ]
            },
        )
        legacy_list = self.engine.list_style_guides(include_content=False)
        self.assertEqual(len(legacy_list), 1)
        self.assertEqual(legacy_list[0]["glossary_count"], 0)
        self.assertNotIn("glossary", legacy_list[0])
        legacy_full = self.engine.get_style_guide("sg_legacy")
        self.assertEqual(legacy_full["glossary"], [])
        self.assertEqual(legacy_full["glossary_count"], 0)

        # 2. Save new global guide with glossary (including legacy "note" alias & duplicate src)
        saved = self.engine.save_global_style_guide(
            {
                "id": "sg_gal",
                "name": "Galgame 通用",
                "content": "# 口语化译风",
                "glossary": [
                    {"src": "先輩", "dst": "前辈", "note": "校园称谓"},
                    {"src": "先輩", "dst": "学长", "info": "覆盖前项"},
                    {"src": "学園", "dst": "学园", "info": ""},
                    {"src": "", "dst": "无效空词"},
                ],
            }
        )
        self.assertEqual(saved["glossary_count"], 2)
        self.assertEqual(len(saved["glossary"]), 2)
        by_src = {g["src"]: g for g in saved["glossary"]}
        self.assertEqual(by_src["先輩"]["dst"], "学长")
        self.assertEqual(by_src["先輩"]["info"], "覆盖前项")
        self.assertNotIn("note", by_src["先輩"])

        # 3. Slim list omits glossary and returns glossary_count
        slim = {g["id"]: g for g in self.engine.list_style_guides(include_content=False)}
        self.assertNotIn("glossary", slim["sg_gal"])
        self.assertNotIn("content", slim["sg_gal"])
        self.assertEqual(slim["sg_gal"]["glossary_count"], 2)

        # 4. get_style_guide returns full normalized glossary
        full = self.engine.get_style_guide("sg_gal")
        self.assertEqual(len(full["glossary"]), 2)
        self.assertEqual(full["glossary_count"], 2)

    def test_merge_layered_glossary_strict_src_precedence(self):
        global_entries = [
            {"src": "先輩", "dst": "前辈", "info": "全局1", "regex": False, "case_sensitive": False},
            {"src": "先輩", "dst": "学长", "info": "全局2覆盖全局1", "regex": False, "case_sensitive": False},
            {"src": "先生", "dst": "老师", "regex": True, "case_sensitive": True},
            {"src": "学園", "dst": "学园", "note": "通用机构"},
        ]
        work_entries = [
            {"src": "先生", "dst": "医生", "info": "本作医疗背景", "regex": False, "case_sensitive": False},
            {"src": "妃愛", "dst": "妃爱", "info": "女主"},
        ]
        merged = merge_layered_glossary(global_entries, work_entries)
        srcs = [e["src"] for e in merged]
        # No duplicate "先生" despite differing regex/case_sensitive flags
        self.assertEqual(srcs.count("先生"), 1)
        by_src = {e["src"]: e for e in merged}
        self.assertEqual(by_src["先輩"]["dst"], "学长")
        self.assertEqual(by_src["先生"]["dst"], "医生")
        self.assertEqual(by_src["先生"]["regex"], False)
        self.assertEqual(by_src["先生"]["case_sensitive"], False)
        self.assertEqual(by_src["学園"]["dst"], "学园")
        self.assertEqual(by_src["学園"]["info"], "通用机构")
        self.assertEqual(by_src["妃愛"]["dst"], "妃爱")

    def test_init_sample_static_prefilter_agent_and_external_cache_consistency(self):
        self.engine.save_global_style_guide(
            {
                "id": "sg_1",
                "name": "全局规范1",
                "content": "# 译风1",
                "glossary": [
                    {"src": "先輩", "dst": "前辈", "info": "g1"},
                    {"src": "魔法陣", "dst": "魔法阵", "info": "未出现在原文"},
                    {"src": "先生", "dst": "老师", "regex": True, "case_sensitive": True},
                ],
            }
        )
        self.engine.save_global_style_guide(
            {
                "id": "sg_2",
                "name": "全局规范2",
                "content": "# 译风2",
                "glossary": [
                    {"src": "先輩", "dst": "学长", "info": "g2覆盖g1"},
                ],
            }
        )
        self.engine.save_work_project(
            {
                "id": "wp_test",
                "name": "测试作品",
                "style_guide_md": "# 作品设定",
                "glossary": [
                    {"src": "先生", "dst": "医生", "info": "作品覆盖全局", "regex": False, "case_sensitive": False},
                    {"src": "隠しキャラ", "dst": "隐藏角色", "info": "作品词库全量保留"},
                ],
            }
        )

        src_file = self.base_dir / "story.txt"
        src_file.write_text(
            "【华乃】\n「先輩、おはよう！先生も来たよ。」\n\n"
            + ("【妃爱】\n「お兄ちゃん、今日もいい天気だね！」\n" * 60),
            encoding="utf-8",
        )

        init_res = self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_layered",
            style_guide_ids=["sg_1", "sg_2"],
            work_project_id="wp_test",
            target_chars=300,
            max_chars=500,
        )
        self.assertEqual(init_res["guide_source"], "user_provided")

        rules = self.engine.get_rules("job_layered")["rules"]
        gl = rules["glossary"]
        by_src = {e["src"]: e for e in gl}
        # Present global term kept (sg_2 overwrote sg_1)
        self.assertIn("先輩", by_src)
        self.assertEqual(by_src["先輩"]["dst"], "学长")
        # Absent global term filtered out at init time
        self.assertNotIn("魔法陣", by_src)
        # Work term overrides global term strictly by src across flags
        self.assertEqual([e["src"] for e in gl].count("先生"), 1)
        self.assertEqual(by_src["先生"]["dst"], "医生")
        # Work term absent from raw_text is still preserved in full
        self.assertIn("隠しキャラ", by_src)

        # Agent mode: pilot_step immediately receives merged glossary matches
        pilot = self.engine.pilot_step("job_layered", count=1)
        matched_srcs = {m.split("=>", 1)[0] for m in pilot.get("matched_glossary", [])}
        self.assertIn("先輩", matched_srcs)
        self.assertIn("先生", matched_srcs)

        # External API mode: _build_static_system_prompt is byte-identical across chunks
        sys_prompt_1 = self.engine._build_static_system_prompt("job_layered", rules)
        sys_prompt_2 = self.engine._build_static_system_prompt("job_layered", rules)
        self.assertEqual(sys_prompt_1, sys_prompt_2)
        self.assertIn("先輩 => 学长", sys_prompt_1)
        self.assertIn("先生 => 医生", sys_prompt_1)
        self.assertNotIn("魔法陣", sys_prompt_1)

    def test_compose_launch_guide_and_apply_style_guides_merge_paths(self):
        self.engine.save_global_style_guide(
            {
                "id": "sg_a",
                "name": "全局A",
                "content": "# 全局A正文",
                "glossary": [
                    {"src": "先輩", "dst": "前辈"},
                    {"src": "先生", "dst": "老师", "regex": True},
                    {"src": "未使用語", "dst": "未使用词"},
                ],
            }
        )
        self.engine.save_work_project(
            {
                "id": "wp_a",
                "name": "作品A",
                "style_guide_md": "# 作品A正文",
                "glossary": [
                    {"src": "先生", "dst": "医生", "regex": False},
                    {"src": "妃愛", "dst": "妃爱"},
                ],
            }
        )

        # 1. compose_launch_guide(include_glossary=True) merges global + work without raw_text
        composed = self.engine.compose_launch_guide(
            preset={
                "global_guide_ids": ["sg_a"],
                "project_id": "wp_a",
                "supplementary_guide": "",
            },
            include_glossary=True,
        )
        self.assertEqual(composed["glossary_count"], 4)  # 先輩, 未使用語, 先生(work), 妃愛
        self.assertIn("先輩 -> 前辈", composed["text"])
        self.assertIn("先生 -> 医生", composed["text"])
        self.assertNotIn("先生 -> 老师", composed["text"])
        self.assertIn("妃愛 -> 妃爱", composed["text"])

        # 2. apply_style_guides() dynamically after init_sample pre-filters against chunks.json and preserves work glossary
        src_file = self.base_dir / "apply_src.txt"
        src_file.write_text("【华乃】\n「先輩と先生に会ったよ！」\n", encoding="utf-8")
        self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_apply",
            work_project_id="wp_a",
        )
        applied = self.engine.apply_style_guides("job_apply", ["sg_a"])
        self.assertEqual(applied["applied_style_guide_ids"], ["sg_a"])
        rules_after = self.engine.get_rules("job_apply")["rules"]
        by_src = {e["src"]: e for e in rules_after["glossary"]}
        self.assertIn("先輩", by_src)
        self.assertNotIn("未使用語", by_src)  # pre-filtered out via chunks.json
        self.assertEqual(by_src["先生"]["dst"], "医生")  # existing work glossary wins
        self.assertIn("妃愛", by_src)  # existing work glossary preserved

    def test_export_text_preserves_exact_chunk_boundary_newlines(self):
        # Blank-line separated source (\n\n between chunks) -> must not collapse to single \n
        src_blank = self.base_dir / "blank_sep.txt"
        para_a = "第一段正文，内容足够长以便独立成片。" * 10 + "\n\n"
        para_b = "第二段正文，紧接在空行之后，同样足够长以便独立成片。" * 10 + "\n\n\n"
        para_c = "第三段正文，紧接在双空行之后。" * 10 + "\n"
        src_blank.write_text(para_a + para_b + para_c, encoding="utf-8")

        self.engine.init_sample(
            source_path=str(src_blank),
            project_id="job_boundary_blank",
            guide_text="# 译风",
            target_chars=180,
            max_chars=260,
        )
        chunks_doc = json.loads((self.engine.jobs_dir / "job_boundary_blank" / "chunks.json").read_text(encoding="utf-8"))
        self.assertEqual(len(chunks_doc["chunks"]), 3)
        ckpt_path = self.engine.jobs_dir / "job_boundary_blank" / "checkpoint.json"
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        # Simulate LLM stripping trailing newlines on chunk 0, and adding extra newlines on chunk 1
        ckpt["chunks"]["0"]["status"] = "done"
        ckpt["chunks"]["0"]["text"] = "译文段落零"
        ckpt["chunks"]["1"]["status"] = "done"
        ckpt["chunks"]["1"]["text"] = "\n译文段落一\n\n\n\n"
        ckpt["chunks"]["2"]["status"] = "done"
        ckpt["chunks"]["2"]["text"] = "译文段落二"
        atomic_write_json(ckpt_path, ckpt)

        exp_blank = self.engine.export_text("job_boundary_blank", include_anchors=True)
        self.assertEqual(exp_blank["text"], "译文段落零\n\n译文段落一\n\n\n译文段落二\n")

        # Single-newline separated source (\n between chunks) -> must NOT inject extra blank lines
        src_single = self.base_dir / "single_sep.txt"
        line_a = "【甲】「第一句很长很长的台词。」" * 10 + "\n"
        line_b = "【乙】「第二句很长很长的台词。」" * 10 + "\n"
        src_single.write_text(line_a + line_b, encoding="utf-8")

        self.engine.init_sample(
            source_path=str(src_single),
            project_id="job_boundary_single",
            guide_text="# 译风",
            target_chars=150,
            max_chars=220,
        )
        ckpt_s_path = self.engine.jobs_dir / "job_boundary_single" / "checkpoint.json"
        ckpt_s = json.loads(ckpt_s_path.read_text(encoding="utf-8"))
        ckpt_s["chunks"]["0"]["status"] = "done"
        ckpt_s["chunks"]["0"]["text"] = "【甲】「译文一」"
        ckpt_s["chunks"]["1"]["status"] = "done"
        ckpt_s["chunks"]["1"]["text"] = "【乙】「译文二」"
        atomic_write_json(ckpt_s_path, ckpt_s)

        exp_single = self.engine.export_text("job_boundary_single", include_anchors=True)
        self.assertEqual(exp_single["text"], "【甲】「译文一」\n【乙】「译文二」\n")

    def test_display_name_persistence_and_legacy_fallback(self):
        src = self.base_dir / "巧可甜恋1-千绘莉线-H翻译.txt"
        src.write_text("【千绘莉】\n「おはよう！」\n", encoding="utf-8")
        init_res = self.engine.init_sample(source_path=str(src), guide_text="# 译风")
        pid = init_res["project_id"]

        # 1. checkpoint.json stores display_name while project_id stays ASCII
        paths = self.engine._paths(pid)
        cp_path = paths["checkpoint"]
        cp = json.loads(cp_path.read_text(encoding="utf-8"))
        self.assertEqual(cp["display_name"], "巧可甜恋1-千绘莉线-H翻译")
        self.assertNotIn("巧可甜恋", pid)

        # 2. list_jobs / get_job_detail / get_chunk_page all return display_name
        jobs = {j["project_id"]: j for j in self.engine.list_jobs()}
        dir_pid = paths["dir"].name
        self.assertEqual(jobs[dir_pid]["display_name"], "巧可甜恋1-千绘莉线-H翻译")
        self.assertEqual(self.engine.get_job_detail(pid)["display_name"], "巧可甜恋1-千绘莉线-H翻译")
        self.assertEqual(self.engine.get_chunk_page(pid)["display_name"], "巧可甜恋1-千绘莉线-H翻译")

        # 3. Legacy checkpoint without display_name falls back to source_path stem
        del cp["display_name"]
        atomic_write_json(cp_path, cp)
        self.assertEqual(self.engine.get_job_detail(pid)["display_name"], "巧可甜恋1-千绘莉线-H翻译")
        self.assertEqual(self.engine.get_chunk_page(pid)["display_name"], "巧可甜恋1-千绘莉线-H翻译")

        # 4. Legacy checkpoint without display_name AND without source_path falls back to project_id
        cp["source_path"] = ""
        atomic_write_json(cp_path, cp)
        chunks_path = paths["chunks"]
        chunks_doc = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks_doc["source_path"] = ""
        atomic_write_json(chunks_path, chunks_doc)
        self.assertEqual(self.engine.get_job_detail(pid)["display_name"], pid)
        self.assertEqual(self.engine.get_chunk_page(pid)["display_name"], pid)

    def test_reasoning_effort_optional_payload_omission_and_injection(self):
        captured_bodies = []

        class _CaptureResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {"choices": [{"message": {"content": "OK"}}]}
                ).encode("utf-8")

        def _fake_open(req, timeout=15.0):
            captured_bodies.append(json.loads(req.data.decode("utf-8")))
            return _CaptureResp()

        # Save default (empty) and medium profiles
        p_empty = self.engine.save_api_config(
            {
                "id": "api_empty_re",
                "name": "No Reasoning",
                "base_url": "https://mock.local/v1",
                "model": "mock-model",
                "api_key": "k1",
            }
        )
        p_med = self.engine.save_api_config(
            {
                "id": "api_med_re",
                "name": "Medium Reasoning",
                "base_url": "https://mock.local/v1",
                "model": "mock-model",
                "api_key": "k2",
                "reasoning_effort": "medium",
            }
        )
        self.assertEqual(p_empty["reasoning_effort"], "")
        self.assertEqual(p_med["reasoning_effort"], "medium")

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_open):
            self.engine._call_external_completion(p_empty, [{"role": "user", "content": "hi"}])
            self.engine._call_external_completion(p_med, [{"role": "user", "content": "hi"}])
            self.engine.test_external_api(p_empty)
            self.engine.test_external_api(p_med)

        self.assertEqual(len(captured_bodies), 4)
        self.assertNotIn("reasoning_effort", captured_bodies[0])
        self.assertEqual(captured_bodies[1].get("reasoning_effort"), "medium")
        self.assertNotIn("reasoning_effort", captured_bodies[2])
        self.assertEqual(captured_bodies[3].get("reasoning_effort"), "medium")


class TestEpochStoryStateAndFlywheel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = TranslatorEngine(self.root / "PLUGIN_DATA")
        self.engine._retry_base_delay = 0.01

    def tearDown(self):
        self.tmp.cleanup()

    def _make_sample_file(self, name: str, chunks_count: int, chars_per_chunk: int = 300) -> Path:
        parts = []
        unit = "物語が進む様子です。"
        repeat_n = max(10, (chars_per_chunk + len(unit) - 1) // len(unit))
        for i in range(chunks_count):
            body = f"【角色A】\n「第{i + 1}段の会話テストです。" + (unit * repeat_n) + "」"
            parts.append(body)
        p = self.root / name
        p.write_text("\n\n".join(parts), encoding="utf-8")
        return p

    def test_extract_terms_from_story_state_variants_and_filtering(self):
        summary = (
            "时空与氛围：放学后的学生会室，气氛轻松吐槽。\n"
            "关系与称呼：妃爱对主角改口称呼更亲昵。\n"
            "临时专词与梗：先輩 -> 学长（已有全局词）；"
            "「ぽんこつ」= 废柴（口癖昵称）；"
            "マジ卍 → 真绝了(流行语)；"
            "秘密基地 => 秘密基地（旧词重出）\n"
            "黒歴史 -> 黑历史\n"
            "关键事件：两人决定周末去海边。"
        )
        existing = {"先輩", "秘密基地"}
        extracted = translator_engine._extract_terms_from_story_state(summary, existing)
        by_src = {t["src"]: t for t in extracted}
        self.assertNotIn("先輩", by_src)
        self.assertNotIn("秘密基地", by_src)
        self.assertEqual(set(by_src.keys()), {"ぽんこつ", "マジ卍", "黒歴史"})
        self.assertEqual(by_src["ぽんこつ"]["dst"], "废柴")
        self.assertEqual(by_src["ぽんこつ"]["info"], "口癖昵称")
        self.assertEqual(by_src["マジ卍"]["dst"], "真绝了")
        self.assertEqual(by_src["マジ卍"]["info"], "流行语")
        self.assertEqual(by_src["黒歴史"]["dst"], "黑历史")
        self.assertEqual(by_src["黒歴史"]["info"], "")

        # "无" / "暂无" must return empty
        empty_summary = (
            "时空与氛围：清晨教室。\n"
            "关系与称呼：无\n"
            "临时专词与梗：无\n"
            "关键事件：无"
        )
        self.assertEqual(translator_engine._extract_terms_from_story_state(empty_summary, set()), [])

    def test_epoch_max_chunks_and_max_chars_summary_injection_and_cache_prefix(self):
        # Create global guide glossary + work project glossary to verify cross-layer filtering
        self.engine.save_global_style_guide(
            {
                "id": "sg_global_terms",
                "name": "全局词库规范",
                "content": "# 全局规范\n自然口语。",
                "glossary": [{"src": "既知全局詞", "dst": "已知全局词", "info": "全局"}],
            }
        )
        self.engine.save_work_project(
            {
                "id": "wp_terms",
                "name": "测试作品",
                "style_guide_md": "# 作品规范\n口语化。",
                "glossary": [{"src": "既知作品詞", "dst": "已知作品词", "info": "作品"}],
            }
        )

        src_file = self._make_sample_file("epoch_5.txt", chunks_count=5, chars_per_chunk=300)
        init1 = self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_ep_chunks",
            style_guide_ids=["sg_global_terms"],
            work_project_id="wp_terms",
            target_chars=260,
            max_chars=360,
        )
        self.assertEqual(init1["total_chunks"], 5)
        # Mark chunk 0 as persisted done exemplar to verify fixed root prefix [system + exemplar] stays byte-identical
        paths = self.engine._paths("job_ep_chunks")
        cp = json.loads(paths["checkpoint"].read_text(encoding="utf-8"))
        cp["chunks"]["0"]["status"] = "done"
        cp["chunks"]["0"]["text"] = "【角色A】\n「标杆片第1段译文示例，确保长度比例正常通过质检。」" + ("标杆内容。" * 25)
        cp["exemplar_chunk_id"] = "0"
        atomic_write_json(paths["checkpoint"], cp)

        self.engine.save_api_config(
            {
                "id": "api_high_re",
                "name": "High Reasoning Main",
                "base_url": "https://mock.local/v1",
                "model": "mock-main",
                "api_key": "k1",
                "reasoning_effort": "high",
            }
        )

        captured_reqs = []
        long_tail = "补" * 260  # force > 240 chars to test hard truncation

        class _Resp:
            def __init__(self, text: str):
                self._text = text

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": self._text}}]}).encode("utf-8")

        def _fake_open(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            captured_reqs.append(body)
            last_user = body["messages"][-1]["content"]
            if "翻译状态卡" in last_user:
                card = (
                    "时空与氛围：黄昏教室，略带害羞。\n"
                    "关系与称呼：角色A开始直呼名字。\n"
                    "临时专词与梗：既知全局詞 -> 已知全局词；既知作品詞 -> 已知作品词；新梗A -> 超级梗A（新出现）\n"
                    f"关键事件：约定明天放学见面。{long_tail}"
                )
                return _Resp(card)
            # Echo a clean Chinese translation matching source length
            m_src = re.search(r"<source_text>\n(.*?)\n</source_text>", last_user, re.S)
            src_len = len(m_src.group(1)) if m_src else 200
            txt = "【角色A】\n「" + ("译文测试内容。" * max(10, src_len // 7)) + "」"
            return _Resp(txt)

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_open):
            res = self.engine.start_external_translate(
                project_id="job_ep_chunks",
                api_profile_id="api_high_re",
                execution_mode="epoch",
                use_exemplar=True,
                epoch_max_chunks=2,
                epoch_max_chars=50000,
                epoch_max_lanes=1,
            )
            st = self.engine.wait_external_task(res["task_id"], timeout=10.0)

        self.assertEqual(st["status"], "done")
        # 4 remaining chunks (1,2,3,4); epoch_max_chunks=2 ->
        # R1: chunks 1,2 -> len(epoch_history)=2 & has_more -> summary #1! -> keep chunk 2 (+story_state)
        # R2: chunk 3 -> len(epoch_history)=2 & has_more -> summary #2! -> keep chunk 3 (+story_state)
        # R3: chunk 4 -> len(epoch_history)=2 & has_more=False -> tail_no_reset (NO summary!)
        summary_reqs = [b for b in captured_reqs if "翻译状态卡" in b["messages"][-1]["content"]]
        trans_reqs = [b for b in captured_reqs if "翻译状态卡" not in b["messages"][-1]["content"]]
        self.assertEqual(len(trans_reqs), 4)
        self.assertEqual(len(summary_reqs), 2)

        # 1. Verify root prefix [system + exemplar_u + exemplar_a] is byte-identical across ALL requests
        root_prefix = captured_reqs[0]["messages"][:3]
        self.assertEqual(root_prefix[0]["role"], "system")
        self.assertEqual(root_prefix[1]["role"], "user")
        self.assertEqual(root_prefix[2]["role"], "assistant")
        for body in captured_reqs:
            self.assertEqual(body["messages"][:3], root_prefix)

        # 2. Verify summary request #1 is appended right onto hot epoch_history, uses temp=0.2, max_tokens=1024, reasoning_effort downgraded high -> low
        sum1 = summary_reqs[0]
        self.assertEqual(sum1["temperature"], 0.2)
        self.assertEqual(sum1["max_tokens"], 1024)
        self.assertEqual(sum1.get("reasoning_effort"), "low")
        # Hot history before summary #1: root(3) + chunk1(2) + chunk2(2) + summary_user(1) = 8
        self.assertEqual(len(sum1["messages"]), 8)
        # Main translation requests still keep original reasoning_effort="high"
        self.assertEqual(trans_reqs[0].get("reasoning_effort"), "high")

        # 3. Verify next translation request after reset injects <story_state> at top of preserved last chunk user msg
        req_after_reset = trans_reqs[2]  # chunk 3
        self.assertEqual(len(req_after_reset["messages"]), 6)  # root(3) + preserved_chunk2(2) + chunk3(1)
        preserved_u = req_after_reset["messages"][3]["content"]
        self.assertTrue(preserved_u.startswith("<story_state>\n"))
        self.assertIn("时空与氛围：黄昏教室，略带害羞。", preserved_u)
        self.assertIn("<source_text>", preserved_u)

        # 4. Verify hard truncation <= 240 chars & discovered_terms filtered existing global/work terms & deduped
        cp_end = json.loads(paths["checkpoint"].read_text(encoding="utf-8"))
        fw = cp_end["flywheel"]
        self.assertEqual(fw["effective_lanes"], 1)
        rounds = fw["lanes"][0]["rounds"]
        self.assertEqual([r["status"] for r in rounds], ["summarized", "summarized", "tail_no_reset"])
        self.assertEqual(rounds[0]["trigger_reason"], "max_chunks")
        self.assertLessEqual(len(rounds[0]["summary"]), translator_engine.MAX_STORY_STATE_CHARS)
        disc_terms = cp_end["discovered_terms"]
        self.assertEqual(len(disc_terms), 1)
        self.assertEqual(disc_terms[0]["src"], "新梗A")
        self.assertEqual(disc_terms[0]["dst"], "超级梗A")
        self.assertEqual(disc_terms[0]["info"], "新出现")
        self.assertEqual(disc_terms[0]["lane"], 1)
        self.assertEqual(disc_terms[0]["round"], 1)

        # 5. Also verify max_chars trigger + empty reasoning_effort omission
        src_file2 = self._make_sample_file("epoch_chars.txt", chunks_count=3, chars_per_chunk=320)
        init2 = self.engine.init_sample(
            source_path=str(src_file2),
            project_id="job_ep_chars",
            guide_text="# 规范\n自然翻译。",
            target_chars=300,
            max_chars=420,
        )
        self.assertEqual(init2["total_chunks"], 3)
        self.engine.save_api_config(
            {
                "id": "api_empty_re2",
                "name": "Empty Reasoning Main",
                "base_url": "https://mock.local/v1",
                "model": "mock-main",
                "api_key": "k2",
            }
        )
        captured_chars = []

        def _fake_open_chars(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            captured_chars.append(body)
            last_user = body["messages"][-1]["content"]
            if "翻译状态卡" in last_user:
                return _Resp(
                    "时空与氛围：雨夜。\n关系与称呼：无\n临时专词与梗：雨宿り -> 躲雨（字数触发）\n关键事件：开始下雨。"
                )
            return _Resp("【角色A】\n「" + ("超长中文译文内容用于触发字符阈值。" * 35) + "」")

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_open_chars):
            res2 = self.engine.start_external_translate(
                project_id="job_ep_chars",
                api_profile_id="api_empty_re2",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=8,
                epoch_max_chars=1000,
                epoch_max_lanes=1,
            )
            st2 = self.engine.wait_external_task(res2["task_id"], timeout=10.0)

        self.assertEqual(st2["status"], "done")
        sum_reqs2 = [b for b in captured_chars if "翻译状态卡" in b["messages"][-1]["content"]]
        self.assertGreaterEqual(len(sum_reqs2), 1)
        # Empty reasoning_effort profile MUST NOT receive reasoning_effort even during summary
        self.assertNotIn("reasoning_effort", sum_reqs2[0])
        cp_chars = json.loads(self.engine._paths("job_ep_chars")["checkpoint"].read_text(encoding="utf-8"))
        self.assertEqual(cp_chars["flywheel"]["lanes"][0]["rounds"][0]["trigger_reason"], "max_chars")

    def test_epoch_summary_fail_open_keeps_previous_state_and_continues(self):
        src_file = self._make_sample_file("epoch_failopen.txt", chunks_count=5, chars_per_chunk=300)
        init_fo = self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_ep_failopen",
            guide_text="# 规范\n口语。",
            target_chars=260,
            max_chars=360,
        )
        self.assertEqual(init_fo["total_chunks"], 5)
        self.engine.save_api_config(
            {
                "id": "api_fo",
                "name": "FailOpen Main",
                "base_url": "https://mock.local/v1",
                "model": "mock-main",
                "api_key": "k1",
            }
        )

        sum_call_idx = {"n": 0}
        captured_trans = []

        class _Resp:
            def __init__(self, text: str):
                self._text = text

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": self._text}}]}).encode("utf-8")

        def _fake_open(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            last_user = body["messages"][-1]["content"]
            if "翻译状态卡" in last_user:
                sum_call_idx["n"] += 1
                if sum_call_idx["n"] == 1:
                    return _Resp(
                        "时空与氛围：第一轮成功状态卡。\n关系与称呼：无\n临时专词与梗：一期一会 -> 一期一会\n关键事件：第一轮完成。"
                    )
                # Second summary fails with refusal / runtime error (Fail-Open must trigger)
                return _Resp("I am sorry, I cannot fulfill this request.")
            captured_trans.append(body)
            return _Resp("【角色A】\n「" + ("正常译文内容持续输出。" * 25) + "」")

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_open):
            res = self.engine.start_external_translate(
                project_id="job_ep_failopen",
                api_profile_id="api_fo",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=2,
                epoch_max_chars=50000,
                epoch_max_lanes=1,
            )
            st = self.engine.wait_external_task(res["task_id"], timeout=10.0)

        # Translation MUST NOT be aborted by summary failure
        self.assertEqual(st["status"], "done")
        self.assertEqual(len(captured_trans), 5)

        # After round 2 summary failed, chunk 4 (index 3) and chunk 5 (index 4) must inherit round 1's story_state
        req_after_fail = captured_trans[3]
        preserved_u = req_after_fail["messages"][1]["content"]
        self.assertIn("第一轮成功状态卡。", preserved_u)

        cp = json.loads(self.engine._paths("job_ep_failopen")["checkpoint"].read_text(encoding="utf-8"))
        rounds = cp["flywheel"]["lanes"][0]["rounds"]
        self.assertEqual(rounds[0]["status"], "summarized")
        self.assertEqual(rounds[1]["status"], "failed")
        self.assertTrue(rounds[1]["error"])
        self.assertIn("第一轮成功状态卡。", rounds[1]["inherited_summary"])

    def test_chunk_page_flywheel_compat_export_terms_and_payload_red_lines(self):
        src_file = self._make_sample_file("epoch_compat.txt", chunks_count=3, chars_per_chunk=220)
        self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_legacy_compat",
            guide_text="# 规范\n普通。",
            target_chars=260,
            max_chars=360,
        )
        # Legacy / non-epoch job has flywheel=None and discovered_terms_count=0
        pg_legacy = self.engine.get_chunk_page("job_legacy_compat")
        self.assertIsNone(pg_legacy["flywheel"])
        self.assertEqual(pg_legacy["discovered_terms_count"], 0)

        # Simulate extreme mega-novel flywheel payload (4 lanes x 60 rounds x 240 chars) + discovered_terms
        paths = self.engine._paths("job_legacy_compat")
        cp = json.loads(paths["checkpoint"].read_text(encoding="utf-8"))
        huge_lanes = []
        for l_idx in range(4):
            rds = []
            for r_no in range(1, 61):
                rds.append(
                    {
                        "round": r_no,
                        "start_chunk": r_no,
                        "end_chunk": r_no + 7,
                        "chunk_count": 8,
                        "status": "summarized",
                        "trigger_reason": "max_chunks",
                        "summary": f"L{l_idx + 1}R{r_no}：" + ("状态卡详细内容测试" * 28),
                        "inherited_summary": "继承内容" * 40,
                        "terms": [{"src": f"詞{l_idx}_{r_no}", "dst": f"词{l_idx}_{r_no}", "info": "简注"}],
                        "error": "",
                    }
                )
            huge_lanes.append(
                {
                    "lane_index": l_idx,
                    "start_chunk": 1,
                    "end_chunk": 500,
                    "chunk_ids": [str(i) for i in range(500)],
                    "total_chunks": 500,
                    "done_chunks": 480,
                    "progress_pct": 96.0,
                    "status": "running",
                    "rounds": rds,
                }
            )
        cp["flywheel"] = {
            "execution_mode": "epoch",
            "effective_lanes": 4,
            "epoch_max_chunks": 8,
            "epoch_max_chars": 30000,
            "updated_at": int(time.time()),
            "lanes": huge_lanes,
        }
        cp["discovered_terms"] = [
            {"src": "秘術A", "dst": "秘术A", "info": "主角绝招", "lane": 1, "round": 1},
            {"src": "秘術B", "dst": "秘术B", "info": "", "lane": 2, "round": 3},
        ]
        atomic_write_json(paths["checkpoint"], cp)

        pg_huge = self.engine.get_chunk_page("job_legacy_compat")
        self.assertIsNotNone(pg_huge["flywheel"])
        self.assertEqual(pg_huge["discovered_terms_count"], 2)
        # Raw chunk_ids must be stripped from flywheel view
        self.assertNotIn("chunk_ids", pg_huge["flywheel"]["lanes"][0])
        pg_bytes = len(json.dumps(pg_huge, ensure_ascii=False).encode("utf-8"))
        self.assertLessEqual(pg_bytes, translator_engine.MAX_PAYLOAD_BYTES)

        # export_discovered_terms writes discovered_terms.txt and returns formatted text
        exp = self.engine.export_discovered_terms("job_legacy_compat")
        self.assertTrue(exp["ok"])
        self.assertEqual(exp["count"], 2)
        self.assertTrue(Path(exp["path"]).exists())
        self.assertIn("秘術A -> 秘术A（主角绝招）", exp["text"])
        self.assertIn("秘術B -> 秘术B", exp["text"])
        self.assertEqual(Path(exp["path"]).read_text(encoding="utf-8"), exp["text"])

        # get_external_task_status <= 2 KB red line check
        snap = self.engine._compact_external_task_snapshot(
            {
                "task_id": "t_redline",
                "project_id": "job_legacy_compat",
                "execution_mode": "epoch",
                "effective_lanes": 4,
                "status": "running",
                "phase": "translating",
                "total": 500,
                "chunk_ids": [str(i) for i in range(500)],
                "completed": [str(i) for i in range(300)],
                "failed": {str(i): "err" * 30 for i in range(50)},
                "running_chunks": [str(i) for i in range(20)],
                "abnormal_chunk_ids": [str(i) for i in range(40)],
                "discovered_terms_count": 42,
            }
        )
        self.assertLessEqual(
            len(json.dumps(snap, ensure_ascii=False).encode("utf-8")),
            translator_engine.MAX_EXT_TASK_STATUS_BYTES,
        )
        self.assertEqual(snap["discovered_terms_count"], 42)

    def test_epoch_multi_lane_lossless_resume_preserves_partitions_rounds_and_warm_handoff(self):
        src_file = self._make_sample_file("epoch_resume_24.txt", chunks_count=24, chars_per_chunk=260)
        init_res = self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_ep_resume_3lanes",
            guide_text="# 规范\n自然流畅口语化。",
            target_chars=240,
            max_chars=360,
        )
        self.assertEqual(init_res["total_chunks"], 24)
        self.engine.save_api_config(
            {
                "id": "api_resume_main",
                "name": "Resume Main",
                "base_url": "https://mock.local/v1",
                "model": "mock-main",
                "api_key": "k_resume",
            }
        )

        class _Resp:
            def __init__(self, text: str):
                self._text = text

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": self._text}}]}).encode("utf-8")

        def _extract_seg_no(text: str) -> int:
            src_part = text.split("<source_text>", 1)[-1]
            m = re.search(r"第(\d+)段の会話テストです", src_part)
            return int(m.group(1)) if m else 0

        # Run 1: 3 lanes (1..8, 9..16, 17..24), epoch_max_chunks=3.
        # Each lane completes 3 chunks -> triggers Round 1 summary -> starts 4th chunk (4, 12, 20)
        # and pauses at barrier so all 3 lanes have a summarized Round 1 + active Round 2.
        pause_targets = {4, 12, 20}
        barrier = threading.Barrier(3, timeout=10.0)
        all_reached_pause = threading.Event()
        release_pause = threading.Event()
        run_phase = {"stage": 1}
        resumed_reqs: List[Dict[str, Any]] = []
        req_lock = threading.Lock()

        def _fake_open(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            last_user = body["messages"][-1]["content"]
            if "翻译状态卡" in last_user:
                # Identify lane by looking at the latest chunk user message right before summary prompt
                prev_u_txt = body["messages"][-3]["content"] if len(body["messages"]) >= 3 else ""
                seg = _extract_seg_no(prev_u_txt)
                lane_no = 1 if seg <= 8 else (2 if seg <= 16 else 3)
                stage_tag = "R1" if run_phase["stage"] == 1 else "R2"
                card = (
                    f"时空与氛围：第{lane_no}路{stage_tag}节点（第{seg}段）测试场景。\n"
                    f"关系与称呼：LANE{lane_no}_CARD_{stage_tag} 称呼保持一致。\n"
                    f"临时专词与梗：特詞L{lane_no}_{stage_tag} -> 特词L{lane_no}_{stage_tag}\n"
                    "关键事件：推进主线对话。"
                )
                if run_phase["stage"] == 2:
                    with req_lock:
                        resumed_reqs.append(body)
                return _Resp(card)

            seg = _extract_seg_no(last_user)
            if run_phase["stage"] == 1 and seg in pause_targets:
                barrier.wait()
                all_reached_pause.set()
                release_pause.wait(timeout=10.0)
            if run_phase["stage"] == 2:
                with req_lock:
                    resumed_reqs.append(body)

            m_src = re.search(r"<source_text>\n(.*?)\n</source_text>", last_user, re.S)
            src_len = len(m_src.group(1)) if m_src else 200
            out = f"【角色A】\n「译文第{seg}段测试内容。" + ("剧情自然推进。" * max(10, src_len // 7)) + "」"
            return _Resp(out)

        paths = self.engine._paths("job_ep_resume_3lanes")
        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_open):
            disp1 = self.engine.start_external_translate(
                project_id="job_ep_resume_3lanes",
                scope="pending",
                api_profile_id="api_resume_main",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=3,
                epoch_max_chars=50000,
                epoch_max_lanes=3,
                timeout_override=10.0,
            )
            tid1 = disp1["task_id"]
            self.assertTrue(all_reached_pause.wait(timeout=10.0))
            cancel_res = self.engine.cancel_external_task(task_id=tid1)
            self.assertEqual(cancel_res["status"], "pausing")
            release_pause.set()
            st1 = self.engine.wait_external_task(tid1, timeout=15.0)
            self.assertEqual(st1["status"], "paused")

            cp_paused = json.loads(paths["checkpoint"].read_text(encoding="utf-8"))
            fw_paused = cp_paused["flywheel"]
            self.assertEqual(fw_paused["effective_lanes"], 3)
            self.assertEqual(len(fw_paused["lanes"]), 3)
            paused_partitions = [list(ln["chunk_ids"]) for ln in fw_paused["lanes"]]
            paused_ranges = [(ln["start_chunk"], ln["end_chunk"], ln["total_chunks"]) for ln in fw_paused["lanes"]]
            paused_r1_summaries = []
            for l_idx, ln in enumerate(fw_paused["lanes"]):
                self.assertEqual(ln["total_chunks"], 8)
                self.assertEqual(ln["done_chunks"], 4)
                self.assertEqual(ln["progress_pct"], 50.0)
                self.assertGreaterEqual(len(ln["rounds"]), 2)
                self.assertEqual(ln["rounds"][0]["round"], 1)
                self.assertEqual(ln["rounds"][0]["status"], "summarized")
                self.assertIn(f"LANE{l_idx + 1}_CARD_R1", ln["rounds"][0]["summary"])
                self.assertEqual(ln["rounds"][1]["round"], 2)
                self.assertEqual(ln["rounds"][1]["status"], "active")
                paused_r1_summaries.append(ln["rounds"][0]["summary"])

            # Run 2: Resume with only 12 remaining chunks (would downgrade to 1-2 lanes if re-split!)
            run_phase["stage"] = 2
            disp2 = self.engine.start_external_translate(
                project_id="job_ep_resume_3lanes",
                scope="pending",
                api_profile_id="api_resume_main",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=3,
                epoch_max_chars=50000,
                epoch_max_lanes=3,
                timeout_override=10.0,
            )
            st2 = self.engine.wait_external_task(disp2["task_id"], timeout=15.0)
            self.assertEqual(st2["status"], "done")
            self.assertEqual(st2["effective_lanes"], 3)

        # 1. Verify original 3-lane partitions preserved identically and all 24 chunks completed
        cp_end = json.loads(paths["checkpoint"].read_text(encoding="utf-8"))
        fw_end = cp_end["flywheel"]
        self.assertEqual(fw_end["effective_lanes"], 3)
        self.assertEqual(len(fw_end["lanes"]), 3)
        for l_idx, ln in enumerate(fw_end["lanes"]):
            self.assertEqual(ln["chunk_ids"], paused_partitions[l_idx])
            self.assertEqual((ln["start_chunk"], ln["end_chunk"], ln["total_chunks"]), paused_ranges[l_idx])
            self.assertEqual(ln["done_chunks"], 8)
            self.assertEqual(ln["progress_pct"], 100.0)
            self.assertEqual(ln["status"], "done")
            # 2. Verify historical Round 1 summary intact and Round 2+ appended monotonically
            self.assertGreaterEqual(len(ln["rounds"]), 3)
            self.assertEqual(ln["rounds"][0]["round"], 1)
            self.assertEqual(ln["rounds"][0]["status"], "summarized")
            self.assertEqual(ln["rounds"][0]["summary"], paused_r1_summaries[l_idx])
            round_nums = [r["round"] for r in ln["rounds"]]
            self.assertEqual(round_nums, list(range(1, len(round_nums) + 1)))
            self.assertEqual(ln["rounds"][1]["status"], "summarized")

        # 3. Verify resumed translation requests covered strictly the 12 remaining chunks and carried warm handoff + <story_state>
        resumed_trans = [b for b in resumed_reqs if "翻译状态卡" not in b["messages"][-1]["content"]]
        resumed_segs = sorted(_extract_seg_no(b["messages"][-1]["content"]) for b in resumed_trans)
        self.assertEqual(resumed_segs, [5, 6, 7, 8, 13, 14, 15, 16, 21, 22, 23, 24])

        for lane_no, first_seg, prev_seg in ((1, 5, 4), (2, 13, 12), (3, 21, 20)):
            first_req = next(
                b for b in resumed_trans if _extract_seg_no(b["messages"][-1]["content"]) == first_seg
            )
            # [system, warm_prev_u(with <story_state>), warm_prev_a, current_u]
            self.assertEqual(len(first_req["messages"]), 4)
            warm_u = first_req["messages"][1]["content"]
            warm_a = first_req["messages"][2]["content"]
            self.assertTrue(warm_u.startswith("<story_state>\n"))
            self.assertIn(f"LANE{lane_no}_CARD_R1", warm_u)
            self.assertIn(f"第{prev_seg}段の会話テストです", warm_u)
            self.assertIn(f"译文第{prev_seg}段测试内容", warm_a)

    def test_epoch_backfill_anti_cross_talk_big_hole_and_timeline_anti_spoiler(self):
        self.engine.save_api_config(
            {
                "id": "api_bf_main",
                "name": "Backfill Main",
                "base_url": "https://mock.local/v1",
                "model": "mock-main",
                "api_key": "k_bf",
            }
        )

        class _Resp:
            def __init__(self, text: str):
                self._text = text

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": self._text}}]}).encode("utf-8")

        def _extract_seg_no(text: str) -> int:
            src_part = text.split("<source_text>", 1)[-1]
            m = re.search(r"第(\d+)段の会話テストです", src_part)
            return int(m.group(1)) if m else 0

        # Scenario 1: Single-run transient skip (#1 ok -> #2 HTTP error -> #3 ok)
        # Must NOT wipe #1's epoch_history before #3, and must NOT create flywheel["backfill"]
        src3 = self._make_sample_file("bf_skip_3.txt", chunks_count=3, chars_per_chunk=240)
        self.engine.init_sample(
            source_path=str(src3),
            project_id="job_bf_skip3",
            guide_text="# 规范\n自然翻译。",
            target_chars=220,
            max_chars=360,
        )
        skip_reqs: List[Dict[str, Any]] = []

        def _fake_skip(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            skip_reqs.append(body)
            seg = _extract_seg_no(body["messages"][-1]["content"])
            if seg == 2:
                raise RuntimeError("transient 502 on #2")
            return _Resp(f"【角色A】\n「译文第{seg}段内容。" + ("剧情自然推进。" * 30) + "」")

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_skip):
            d_skip = self.engine.start_external_translate(
                project_id="job_bf_skip3",
                scope="pending",
                api_profile_id="api_bf_main",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=8,
                epoch_max_lanes=1,
            )
            st_skip = self.engine.wait_external_task(d_skip["task_id"], timeout=10.0)
        self.assertEqual(st_skip["status"], "done")
        # Request for #3 must still carry #1's turn in epoch_history: [system, #1_u, #1_a, #3_u]
        req3 = next(b for b in skip_reqs if _extract_seg_no(b["messages"][-1]["content"]) == 3)
        self.assertEqual(len(req3["messages"]), 4)
        self.assertIn("第1段の会話テストです", req3["messages"][1]["content"])
        cp_skip = translator_engine.read_json(self.engine._paths("job_bf_skip3")["checkpoint"])
        self.assertNotIn("backfill", cp_skip.get("flywheel") or {})

        # Scenario 2 & 4: 24 chunks across 3 lanes finish with tail_no_reset + timeline anti-spoiler
        # Then reopen two non-contiguous holes: #4 (index 4, cid "3") and #10 (index 10, cid "9")
        src24 = self._make_sample_file("bf_holes_24.txt", chunks_count=24, chars_per_chunk=240)
        self.engine.init_sample(
            source_path=str(src24),
            project_id="job_bf_holes24",
            guide_text="# 规范\n自然翻译。",
            target_chars=220,
            max_chars=360,
        )
        paths24 = self.engine._paths("job_bf_holes24")
        cp24 = translator_engine.read_json(paths24["checkpoint"])
        for i in range(24):
            cp24["chunks"][str(i)]["status"] = "done"
            cp24["chunks"][str(i)]["text"] = f"【角色A】\n「原译文第{i + 1}段内容。" + ("剧情推进。" * 30) + "」"
        # Lane 0 owns cids 0..7 (1-based 1..8) with Round 1 (1..2, end_chunk=2) and Round 2 (3..6, end_chunk=6)
        # Lane 1 owns cids 8..15 (1-based 9..16) with Round 1 (9..12, end_chunk=12, future relative to #10!)
        cp24["flywheel"] = {
            "execution_mode": "epoch",
            "effective_lanes": 3,
            "epoch_max_chunks": 8,
            "epoch_max_chars": 30000,
            "updated_at": int(time.time()),
            "lanes": [
                {
                    "lane_index": 0,
                    "start_chunk": 1,
                    "end_chunk": 8,
                    "chunk_ids": [str(i) for i in range(0, 8)],
                    "total_chunks": 8,
                    "done_chunks": 8,
                    "progress_pct": 100.0,
                    "status": "done",
                    "rounds": [
                        {
                            "round": 1,
                            "start_chunk": 1,
                            "end_chunk": 2,
                            "chunk_count": 2,
                            "status": "summarized",
                            "trigger_reason": "max_chunks",
                            "summary": "EARLY_CARD_1_2",
                            "inherited_summary": "",
                            "terms": [],
                            "error": "",
                        },
                        {
                            "round": 2,
                            "start_chunk": 3,
                            "end_chunk": 6,
                            "chunk_count": 4,
                            "status": "summarized",
                            "trigger_reason": "max_chunks",
                            "summary": "FUTURE_SPOILER_CARD_3_6",
                            "inherited_summary": "EARLY_CARD_1_2",
                            "terms": [],
                            "error": "",
                        },
                        {
                            "round": 3,
                            "start_chunk": 7,
                            "end_chunk": 8,
                            "chunk_count": 2,
                            "status": "tail_no_reset",
                            "trigger_reason": "tail",
                            "summary": "",
                            "inherited_summary": "FUTURE_SPOILER_CARD_3_6",
                            "terms": [],
                            "error": "",
                        },
                    ],
                },
                {
                    "lane_index": 1,
                    "start_chunk": 9,
                    "end_chunk": 16,
                    "chunk_ids": [str(i) for i in range(8, 16)],
                    "total_chunks": 8,
                    "done_chunks": 8,
                    "progress_pct": 100.0,
                    "status": "done",
                    "rounds": [
                        {
                            "round": 1,
                            "start_chunk": 9,
                            "end_chunk": 12,
                            "chunk_count": 4,
                            "status": "summarized",
                            "trigger_reason": "max_chunks",
                            "summary": "FUTURE_LANE1_SPOILER_9_12",
                            "inherited_summary": "",
                            "terms": [],
                            "error": "",
                        },
                        {
                            "round": 2,
                            "start_chunk": 13,
                            "end_chunk": 16,
                            "chunk_count": 4,
                            "status": "tail_no_reset",
                            "trigger_reason": "tail",
                            "summary": "",
                            "inherited_summary": "FUTURE_LANE1_SPOILER_9_12",
                            "terms": [],
                            "error": "",
                        },
                    ],
                },
                {
                    "lane_index": 2,
                    "start_chunk": 17,
                    "end_chunk": 24,
                    "chunk_ids": [str(i) for i in range(16, 24)],
                    "total_chunks": 8,
                    "done_chunks": 8,
                    "progress_pct": 100.0,
                    "status": "done",
                    "rounds": [
                        {
                            "round": 1,
                            "start_chunk": 17,
                            "end_chunk": 24,
                            "chunk_count": 8,
                            "status": "tail_no_reset",
                            "trigger_reason": "tail",
                            "summary": "",
                            "inherited_summary": "",
                            "terms": [],
                            "error": "",
                        }
                    ],
                },
            ],
        }
        # Reopen #4 (cid "3") in lane 0 and #10 (cid "9") in lane 1; also test jump within same lane (#4 -> #7)
        cp24["chunks"]["3"]["status"] = "pending"
        cp24["chunks"]["3"]["text"] = ""
        cp24["chunks"]["6"]["status"] = "pending"
        cp24["chunks"]["6"]["text"] = ""
        cp24["chunks"]["9"]["status"] = "pending"
        cp24["chunks"]["9"]["text"] = ""
        translator_engine.atomic_write_json(paths24["checkpoint"], cp24)

        orig_lane_rounds_24 = [copy.deepcopy(ln["rounds"]) for ln in cp24["flywheel"]["lanes"]]
        bf_reqs: List[Dict[str, Any]] = []

        def _fake_bf_small(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            bf_reqs.append(body)
            seg = _extract_seg_no(body["messages"][-1]["content"])
            return _Resp(f"【角色A】\n「补洞译文第{seg}段内容。" + ("剧情自然推进。" * 30) + "」")

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_bf_small):
            d_bf1 = self.engine.start_external_translate(
                project_id="job_bf_holes24",
                scope="pending",
                api_profile_id="api_bf_main",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=8,
                epoch_max_lanes=3,
            )
            st_bf1 = self.engine.wait_external_task(d_bf1["task_id"], timeout=10.0)
        self.assertEqual(st_bf1["status"], "done")

        # Anti-cross-talk: #4's request loads #3 + EARLY_CARD_1_2 (NOT FUTURE_SPOILER_CARD_3_6!)
        req_s4 = next(b for b in bf_reqs if _extract_seg_no(b["messages"][-1]["content"]) == 4)
        self.assertEqual(len(req_s4["messages"]), 4)
        self.assertIn("第3段の会話テストです", req_s4["messages"][1]["content"])
        self.assertIn("EARLY_CARD_1_2", req_s4["messages"][1]["content"])
        self.assertNotIn("FUTURE_SPOILER_CARD_3_6", req_s4["messages"][1]["content"])

        # Same-lane jump #4 -> #7: #7's request must reset and load adjacent #6 + FUTURE_SPOILER_CARD_3_6 (NOT #4!)
        req_s7 = next(b for b in bf_reqs if _extract_seg_no(b["messages"][-1]["content"]) == 7)
        self.assertEqual(len(req_s7["messages"]), 4)
        self.assertIn("第6段の会話テストです", req_s7["messages"][1]["content"])
        self.assertNotIn("第4段の会話テストです", req_s7["messages"][1]["content"])
        self.assertIn("FUTURE_SPOILER_CARD_3_6", req_s7["messages"][1]["content"])

        # #10 in lane 1: its end_chunk 12 >= 10 is future, so no spoiler card injected; warm handoff loads #9
        req_s10 = next(b for b in bf_reqs if _extract_seg_no(b["messages"][-1]["content"]) == 10)
        self.assertEqual(len(req_s10["messages"]), 4)
        self.assertIn("第9段の会話テストです", req_s10["messages"][1]["content"])
        self.assertNotIn("FUTURE_LANE1_SPOILER_9_12", req_s10["messages"][1]["content"])

        cp24_end = translator_engine.read_json(paths24["checkpoint"])
        # Original lane rounds untouched; backfill tracked 3 holes with 0 rounds
        self.assertEqual([ln["rounds"] for ln in cp24_end["flywheel"]["lanes"]], orig_lane_rounds_24)
        bf_obj = cp24_end["flywheel"]["backfill"]
        self.assertEqual(bf_obj["total_chunks"], 3)
        self.assertEqual(bf_obj["done_chunks"], 3)
        self.assertEqual(bf_obj["progress_pct"], 100.0)
        self.assertEqual(bf_obj["status"], "done")
        self.assertEqual(bf_obj["rounds"], [])

        # Scenario 3: Contiguous big hole (10 contiguous holes in lane 0 with epoch_max_chunks=8)
        # Triggers summary into flywheel["backfill"]["rounds"] while keeping original lane rounds clean
        src14 = self._make_sample_file("bf_bighole_14.txt", chunks_count=14, chars_per_chunk=240)
        self.engine.init_sample(
            source_path=str(src14),
            project_id="job_bf_bighole14",
            guide_text="# 规范\n自然翻译。",
            target_chars=220,
            max_chars=360,
        )
        paths14 = self.engine._paths("job_bf_bighole14")
        cp14 = translator_engine.read_json(paths14["checkpoint"])
        for i in range(14):
            if 2 <= i <= 11:
                cp14["chunks"][str(i)]["status"] = "pending"
                cp14["chunks"][str(i)]["text"] = ""
            else:
                cp14["chunks"][str(i)]["status"] = "done"
                cp14["chunks"][str(i)]["text"] = f"【角色A】\n「已有译文第{i + 1}段。" + ("剧情推进。" * 30) + "」"
        cp14["flywheel"] = {
            "execution_mode": "epoch",
            "effective_lanes": 1,
            "epoch_max_chunks": 8,
            "epoch_max_chars": 30000,
            "updated_at": int(time.time()),
            "lanes": [
                {
                    "lane_index": 0,
                    "start_chunk": 1,
                    "end_chunk": 14,
                    "chunk_ids": [str(i) for i in range(14)],
                    "total_chunks": 14,
                    "done_chunks": 4,
                    "progress_pct": 28.6,
                    "status": "done",
                    "rounds": [
                        {
                            "round": 1,
                            "start_chunk": 1,
                            "end_chunk": 2,
                            "chunk_count": 2,
                            "status": "summarized",
                            "trigger_reason": "max_chunks",
                            "summary": "INIT_CARD_1_2",
                            "inherited_summary": "",
                            "terms": [],
                            "error": "",
                        },
                        {
                            "round": 2,
                            "start_chunk": 13,
                            "end_chunk": 14,
                            "chunk_count": 2,
                            "status": "tail_no_reset",
                            "trigger_reason": "tail",
                            "summary": "",
                            "inherited_summary": "INIT_CARD_1_2",
                            "terms": [],
                            "error": "",
                        },
                    ],
                }
            ],
        }
        translator_engine.atomic_write_json(paths14["checkpoint"], cp14)
        orig_rounds_14 = copy.deepcopy(cp14["flywheel"]["lanes"][0]["rounds"])

        def _fake_bf_big(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            last_u = body["messages"][-1]["content"]
            if "翻译状态卡" in last_u:
                return _Resp(
                    "时空与氛围：大洞补翻阶段。\n"
                    "关系与称呼：角色A称呼不变。\n"
                    "临时专词与梗：大洞詞 -> 大洞词\n"
                    "关键事件：完成连续补洞总结。"
                )
            seg = _extract_seg_no(last_u)
            return _Resp(f"【角色A】\n「大洞补翻第{seg}段。" + ("剧情自然推进。" * 30) + "」")

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_bf_big):
            d_big = self.engine.start_external_translate(
                project_id="job_bf_bighole14",
                scope="pending",
                api_profile_id="api_bf_main",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=8,
                epoch_max_lanes=1,
            )
            st_big = self.engine.wait_external_task(d_big["task_id"], timeout=10.0)
        self.assertEqual(st_big["status"], "done")

        cp14_end = translator_engine.read_json(paths14["checkpoint"])
        self.assertEqual(cp14_end["flywheel"]["lanes"][0]["rounds"], orig_rounds_14)
        bf14 = cp14_end["flywheel"]["backfill"]
        self.assertEqual(bf14["total_chunks"], 10)
        self.assertEqual(bf14["done_chunks"], 10)
        self.assertEqual(bf14["status"], "done")
        self.assertEqual(len(bf14["rounds"]), 1)
        self.assertEqual(bf14["rounds"][0]["status"], "summarized")
        self.assertIn("完成连续补洞总结", bf14["rounds"][0]["summary"])

        pg14 = self.engine.get_chunk_page("job_bf_bighole14")
        self.assertIsNotNone(pg14["flywheel"].get("backfill"))
        self.assertEqual(pg14["flywheel"]["backfill"]["total_chunks"], 10)
        self.assertEqual(len(pg14["flywheel"]["backfill"]["rounds"]), 1)
        self.assertLessEqual(
            len(json.dumps(pg14, ensure_ascii=False).encode("utf-8")),
            translator_engine.MAX_PAYLOAD_BYTES,
        )

    def test_epoch_paused_lane_hole_vs_trailing_errors_backfill_detection(self):
        self.engine.save_api_config(
            {
                "id": "api_bf_detect",
                "name": "Backfill Detect Main",
                "base_url": "https://mock.local/v1",
                "model": "mock-main",
                "api_key": "k_bfd",
            }
        )

        class _Resp:
            def __init__(self, text: str):
                self._text = text

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": self._text}}]}).encode("utf-8")

        def _extract_seg_no(text: str) -> int:
            src_part = text.split("<source_text>", 1)[-1]
            m = re.search(r"第(\d+)段の会話テストです", src_part)
            return int(m.group(1)) if m else 0

        def _fake_open(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            last_u = body["messages"][-1]["content"]
            if "翻译状态卡" in last_u:
                return _Resp(
                    "时空与氛围：测试阶段。\n"
                    "关系与称呼：角色A称呼一致。\n"
                    "临时专词与梗：无\n"
                    "关键事件：完成总结。"
                )
            seg = _extract_seg_no(last_u)
            return _Resp(f"【角色A】\n「续翻译文第{seg}段。" + ("剧情自然推进。" * 30) + "」")

        # Case A: paused lane with #01-#07 done, #08-#17 error-pending, #18 done -> true hole -> backfill
        src_a = self._make_sample_file("bf_paused_hole_18.txt", chunks_count=18, chars_per_chunk=240)
        self.engine.init_sample(
            source_path=str(src_a),
            project_id="job_paused_hole_18",
            guide_text="# 规范\n自然翻译。",
            target_chars=220,
            max_chars=360,
        )
        paths_a = self.engine._paths("job_paused_hole_18")
        cp_a = translator_engine.read_json(paths_a["checkpoint"])
        for i in range(18):
            if 7 <= i <= 16:
                cp_a["chunks"][str(i)]["status"] = "pending"
                cp_a["chunks"][str(i)]["text"] = ""
                cp_a["chunks"][str(i)]["reason"] = "External API error: simulated hole"
            else:
                cp_a["chunks"][str(i)]["status"] = "done"
                cp_a["chunks"][str(i)]["text"] = f"【角色A】\n「已有译文第{i + 1}段。" + ("剧情推进。" * 30) + "」"
        cp_a["flywheel"] = {
            "execution_mode": "epoch",
            "effective_lanes": 1,
            "epoch_max_chunks": 8,
            "epoch_max_chars": 30000,
            "updated_at": int(time.time()),
            "lanes": [
                {
                    "lane_index": 0,
                    "start_chunk": 1,
                    "end_chunk": 18,
                    "chunk_ids": [str(i) for i in range(18)],
                    "total_chunks": 18,
                    "done_chunks": 8,
                    "progress_pct": 44.4,
                    "status": "paused",
                    "rounds": [
                        {
                            "round": 1,
                            "start_chunk": 1,
                            "end_chunk": 7,
                            "chunk_count": 7,
                            "status": "active",
                            "trigger_reason": "none",
                            "summary": "",
                            "inherited_summary": "",
                            "terms": [],
                            "error": "",
                        }
                    ],
                }
            ],
        }
        translator_engine.atomic_write_json(paths_a["checkpoint"], cp_a)
        orig_rounds_a = copy.deepcopy(cp_a["flywheel"]["lanes"][0]["rounds"])

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_open):
            da = self.engine.start_external_translate(
                project_id="job_paused_hole_18",
                scope="pending",
                api_profile_id="api_bf_detect",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=8,
                epoch_max_lanes=1,
            )
            sta = self.engine.wait_external_task(da["task_id"], timeout=10.0)
        self.assertEqual(sta["status"], "done")
        cp_a_end = translator_engine.read_json(paths_a["checkpoint"])
        self.assertEqual(cp_a_end["flywheel"]["lanes"][0]["rounds"], orig_rounds_a)
        self.assertIn("backfill", cp_a_end["flywheel"])
        self.assertEqual(cp_a_end["flywheel"]["backfill"]["total_chunks"], 10)
        self.assertEqual(len(cp_a_end["flywheel"]["backfill"]["rounds"]), 1)
        self.assertEqual(cp_a_end["flywheel"]["backfill"]["rounds"][0]["status"], "summarized")

        # Case B: paused lane with #01-#07 done, #08-#18 all error-pending (no done after) -> normal main flywheel
        src_b = self._make_sample_file("bf_paused_tail_18.txt", chunks_count=18, chars_per_chunk=240)
        self.engine.init_sample(
            source_path=str(src_b),
            project_id="job_paused_tail_18",
            guide_text="# 规范\n自然翻译。",
            target_chars=220,
            max_chars=360,
        )
        paths_b = self.engine._paths("job_paused_tail_18")
        cp_b = translator_engine.read_json(paths_b["checkpoint"])
        for i in range(18):
            if i >= 7:
                cp_b["chunks"][str(i)]["status"] = "pending"
                cp_b["chunks"][str(i)]["text"] = ""
                cp_b["chunks"][str(i)]["reason"] = "External API error: simulated trailing"
            else:
                cp_b["chunks"][str(i)]["status"] = "done"
                cp_b["chunks"][str(i)]["text"] = f"【角色A】\n「已有译文第{i + 1}段。" + ("剧情推进。" * 30) + "」"
        cp_b["flywheel"] = {
            "execution_mode": "epoch",
            "effective_lanes": 1,
            "epoch_max_chunks": 8,
            "epoch_max_chars": 30000,
            "updated_at": int(time.time()),
            "lanes": [
                {
                    "lane_index": 0,
                    "start_chunk": 1,
                    "end_chunk": 18,
                    "chunk_ids": [str(i) for i in range(18)],
                    "total_chunks": 18,
                    "done_chunks": 7,
                    "progress_pct": 38.9,
                    "status": "paused",
                    "rounds": [
                        {
                            "round": 1,
                            "start_chunk": 1,
                            "end_chunk": 7,
                            "chunk_count": 7,
                            "status": "active",
                            "trigger_reason": "none",
                            "summary": "",
                            "inherited_summary": "",
                            "terms": [],
                            "error": "",
                        }
                    ],
                }
            ],
        }
        translator_engine.atomic_write_json(paths_b["checkpoint"], cp_b)

        with mock.patch.object(translator_engine, "_open_url", side_effect=_fake_open):
            db = self.engine.start_external_translate(
                project_id="job_paused_tail_18",
                scope="pending",
                api_profile_id="api_bf_detect",
                execution_mode="epoch",
                use_exemplar=False,
                epoch_max_chunks=8,
                epoch_max_lanes=1,
            )
            stb = self.engine.wait_external_task(db["task_id"], timeout=10.0)
        self.assertEqual(stb["status"], "done")
        cp_b_end = translator_engine.read_json(paths_b["checkpoint"])
        self.assertNotIn("backfill", cp_b_end["flywheel"])
        rounds_b = cp_b_end["flywheel"]["lanes"][0]["rounds"]
        self.assertEqual([r["status"] for r in rounds_b], ["summarized", "summarized", "tail_no_reset"])


class TestJobModeAndMutualExclusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = _ThreadingHTTPServer(("127.0.0.1", 0), _ProgrammableOpenAIHandler)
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
        self.engine._retry_base_delay = 0.05
        _ProgrammableOpenAIHandler.captured = []
        _ProgrammableOpenAIHandler.handler_fn = None
        self.engine.save_api_config(
            {
                "id": "main_api",
                "name": "Main API",
                "base_url": self.base_url,
                "model": "main-model",
                "api_key": "MAIN_KEY",
                "timeout_sec": 30,
                "is_default": True,
            }
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _make_file(self, name: str, count: int = 3) -> Path:
        p = self.root / name
        blocks = [f"【キャラA】\n「これは第{i}段のテスト台詞です。" + ("物語が続く。" * 15) + "」" for i in range(count)]
        p.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
        return p

    def test_job_mode_creation_inference_and_preservation(self):
        src_a = self._make_file("agent_story.txt", count=2)
        src_e = self._make_file("ext_story.txt", count=2)

        # 1. init_sample defaults to job_mode="agent"
        res_a = self.engine.init_sample(
            source_path=str(src_a),
            project_id="job_agent_def",
            guide_text="# 规范\n自然翻译。",
            target_chars=180,
            max_chars=300,
        )
        self.assertEqual(res_a["job_mode"], "agent")
        cp_a = translator_engine.read_json(self.engine._paths("job_agent_def")["checkpoint"])
        self.assertEqual(cp_a["job_mode"], "agent")

        # 2. start_new_external_job writes job_mode="external"
        _ProgrammableOpenAIHandler.handler_fn = lambda _p, _a, _b: "【角色A】\n「这是第0段测试台词。故事继续下去。」" * 3
        res_e = self.engine.start_new_external_job(
            source_path=str(src_e),
            project_id="job_ext_new",
            guide_text="# 规范\n自然翻译。",
            target_chars=180,
            max_chars=300,
            api_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            use_exemplar=False,
        )
        self.assertTrue(res_e["ok"])
        self.assertEqual(res_e["job_mode"], "external")
        self.engine.wait_external_task(res_e["task_id"], timeout=5.0)
        cp_e = translator_engine.read_json(self.engine._paths("job_ext_new")["checkpoint"])
        self.assertEqual(cp_e["job_mode"], "external")

        # 3. External fallback on an "agent" job preserves job_mode="agent"
        fb = self.engine.start_external_translate(
            project_id="job_agent_def",
            chunk_ids=["0"],
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
        )
        self.engine.wait_external_task(fb["task_id"], timeout=5.0)
        cp_a_after = translator_engine.read_json(self.engine._paths("job_agent_def")["checkpoint"])
        self.assertEqual(cp_a_after["job_mode"], "agent")
        self.assertEqual(self.engine.get_job_detail("job_agent_def")["job_mode"], "agent")

        # 4. Legacy saves without job_mode infer accurately
        for legacy_id, mutator, expected in [
            ("leg_agent", lambda cp: cp.pop("job_mode", None), "agent"),
            ("leg_fw", lambda cp: (cp.pop("job_mode", None), cp.__setitem__("flywheel", {"lanes": []})), "external"),
            ("leg_ex", lambda cp: (cp.pop("job_mode", None), cp.__setitem__("exemplar_chunk_id", "0")), "external"),
            (
                "leg_done_ext",
                lambda cp: (cp.pop("job_mode", None), cp["chunks"]["0"].__setitem__("status", "done_external")),
                "external",
            ),
            (
                "leg_prov_ext",
                lambda cp: (cp.pop("job_mode", None), cp["chunks"]["0"].__setitem__("provider", "external:main")),
                "external",
            ),
        ]:
            src_l = self._make_file(f"{legacy_id}.txt", count=1)
            self.engine.init_sample(
                source_path=str(src_l),
                project_id=legacy_id,
                guide_text="# 规范\n自然翻译。",
            )
            cp_path = self.engine._paths(legacy_id)["checkpoint"]
            cp_l = translator_engine.read_json(cp_path)
            mutator(cp_l)
            translator_engine.atomic_write_json(cp_path, cp_l)
            self.assertEqual(self.engine.get_status(legacy_id, heal_stalled=False)["job_mode"], expected)
            self.assertEqual(self.engine.get_job_detail(legacy_id)["job_mode"], expected)

        jobs_map = {j["project_id"]: j for j in self.engine.list_jobs()}
        self.assertEqual(jobs_map["job_agent_def"]["job_mode"], "agent")
        self.assertEqual(jobs_map["job_ext_new"]["job_mode"], "external")
        self.assertEqual(jobs_map["leg_fw"]["job_mode"], "external")
        self.assertEqual(jobs_map["leg_agent"]["job_mode"], "agent")

        # 5. Re-running init_sample preserves existing job_mode and backfills missing job_mode
        self.engine.init_sample(
            source_path=str(src_e),
            project_id="job_ext_new",
            guide_text="# 规范\n自然翻译。",
            job_mode="agent",
        )
        self.assertEqual(
            translator_engine.read_json(self.engine._paths("job_ext_new")["checkpoint"])["job_mode"],
            "external",
        )
        self.engine.init_sample(
            source_path=str(self.root / "leg_agent.txt"),
            project_id="leg_agent",
            guide_text="# 规范\n自然翻译。",
            job_mode="external",
        )
        self.assertEqual(
            translator_engine.read_json(self.engine._paths("leg_agent")["checkpoint"])["job_mode"],
            "external",
        )

    def test_bidirectional_mutual_exclusion_and_cross_project_parallelism(self):
        src_a = self._make_file("proj_a.txt", count=3)
        src_b = self._make_file("proj_b.txt", count=3)
        self.engine.init_sample(
            source_path=str(src_a),
            project_id="proj_a",
            guide_text="# 规范\n自然翻译。",
            target_chars=180,
            max_chars=300,
        )
        self.engine.init_sample(
            source_path=str(src_b),
            project_id="proj_b",
            guide_text="# 规范\n自然翻译。",
            target_chars=180,
            max_chars=300,
        )

        # Direction A: External running/pausing on proj_a rejects Agent writes on proj_a, allows proj_b
        started = threading.Event()
        release = threading.Event()

        def _blocking_handler(_path, _auth, _body):
            started.set()
            release.wait(timeout=5.0)
            return "【角色A】\n「翻译完成的内容段落。故事继续推进。」" * 3

        _ProgrammableOpenAIHandler.handler_fn = _blocking_handler
        disp_a = self.engine.start_external_translate(
            project_id="proj_a",
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            use_exemplar=False,
        )
        self.assertTrue(started.wait(timeout=3.0))

        for fn in (
            lambda: self.engine.save_rules("proj_a", style_summary="test"),
            lambda: self.engine.pilot_step("proj_a", count=1),
            lambda: self.engine.approve_pilot("proj_a"),
            lambda: self.engine.translate_step("proj_a", volume_index=0),
        ):
            rej = fn()
            self.assertTrue(rej.get("rejected"), rej)
            self.assertEqual(rej.get("reason"), "external_task_active")

        # Cross-project parallelism: proj_b Agent pilot_step succeeds while proj_a external is running
        pb_pilot = self.engine.pilot_step("proj_b", count=1)
        self.assertEqual(pb_pilot["next_action"], "translate_pilot")

        # Also check pausing status rejects Agent writes
        self.engine.cancel_external_task(task_id=disp_a["task_id"])
        rej_pausing = self.engine.translate_step("proj_a", volume_index=0)
        self.assertTrue(rej_pausing.get("rejected"))
        self.assertEqual(rej_pausing.get("reason"), "external_task_active")

        release.set()
        self.engine.wait_external_task(disp_a["task_id"], timeout=5.0)

        # Direction B: proj_b now has a fresh in_progress chunk from pilot_step -> rejects external start on proj_b
        detail_b = self.engine.get_job_detail("proj_b")
        self.assertTrue(detail_b["has_active_agent_task"])
        self.assertEqual(detail_b["active_agent_task"]["project_id"], "proj_b")
        self.assertIn(pb_pilot["chunk_id"], detail_b["active_agent_task"]["chunk_ids"])

        rej_ext_b = self.engine.start_external_translate(
            project_id="proj_b",
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            use_exemplar=False,
        )
        self.assertTrue(rej_ext_b.get("rejected"))
        self.assertEqual(rej_ext_b.get("reason"), "agent_task_active")
        self.assertFalse(rej_ext_b.get("ok"))

        # Cross-project parallelism: while proj_b is Agent in_progress, proj_a can start external API normally
        _ProgrammableOpenAIHandler.handler_fn = lambda _p, _a, _b: "【角色A】\n「并行翻译的文本段落。故事继续推进。」" * 3
        disp_a2 = self.engine.start_external_translate(
            project_id="proj_a",
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            use_exemplar=False,
        )
        self.assertFalse(disp_a2.get("rejected"))
        self.engine.wait_external_task(disp_a2["task_id"], timeout=5.0)

        # TTL expiration: expire proj_b in_progress timestamp (> 300s) -> lock auto-releases
        cp_b_path = self.engine._paths("proj_b")["checkpoint"]
        cp_b = translator_engine.read_json(cp_b_path)
        cp_b["chunks"][pb_pilot["chunk_id"]]["updated_at"] = int(time.time()) - 305
        translator_engine.atomic_write_json(cp_b_path, cp_b)

        detail_b_expired = self.engine.get_job_detail("proj_b")
        self.assertFalse(detail_b_expired["has_active_agent_task"])
        self.assertIsNone(detail_b_expired["active_agent_task"])

        ok_ext_b = self.engine.start_external_translate(
            project_id="proj_b",
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            use_exemplar=False,
        )
        self.assertFalse(ok_ext_b.get("rejected"))
        self.engine.wait_external_task(ok_ext_b["task_id"], timeout=5.0)

    def test_chinese_stem_mode_isolation_completed_pilot_guard_and_chunk_preservation(self):
        # Reproduce exact bug: Chinese-leading filename already completed in Agent mode,
        # then piloted in External API mode.
        src = self.root / "巧可甜恋1-千绘莉线-H剧本.txt"
        src.write_text(
            "\n\n".join([f"【千絵莉】\n「柚希くん、第{i}場のテスト台詞だよ！ゆっくり読んでね。」\n" for i in range(6)]),
            encoding="utf-8",
        )

        # 1. Init and complete in Agent mode (auto-generated project_id must match disk dir & have no leading '_')
        ag_init = self.engine.init_sample(
            source_path=str(src),
            guide_text="# 规范\n自然翻译。",
            target_chars=80,
            max_chars=140,
            job_mode="agent",
        )
        ag_pid = ag_init["project_id"]
        self.assertFalse(ag_pid.startswith("_"))
        self.assertEqual(ag_pid, self.engine._job_dir(ag_pid).name)
        self.assertEqual(ag_init["job_mode"], "agent")

        # Complete every chunk in Agent mode
        step = self.engine.translate_step(ag_pid, volume_index=0)
        while step.get("next_action") == "translate":
            step = self.engine.translate_step(
                ag_pid,
                volume_index=0,
                chunk_id=step["chunk_id"],
                translated_text=step["source_text"].replace("テスト台詞だよ！ゆっくり読んでね。", "测试台词哦！请慢慢看。"),
            )
        ag_status_before = self.engine.get_status(ag_pid, heal_stalled=False)
        self.assertEqual(ag_status_before["progress_pct"], 100.0)
        self.assertEqual(ag_status_before["exemplar_chunk_id"], "")

        # 2. Launch External API pilot_only on the EXACT SAME file -> must isolate to ext_... project_id
        _ProgrammableOpenAIHandler.handler_fn = (
            lambda p, a, b: json.dumps({"top_chunk_ids": ["1", "2"]})
            if "selecting translation exemplar chunks" in b["messages"][0]["content"]
            else "【千绘莉】\n「柚希君，这是外部API打样译文哦！请慢慢看。」\n\n【千绘莉】\n「柚希君，这是外部API第二段打样译文哦！请慢慢看。」"
        )
        ext_pilot = self.engine.start_new_external_job(
            source_path=str(src),
            guide_text="# 规范\n自然翻译。",
            target_chars=80,
            max_chars=140,
            api_id="main_api",
            execution_mode="concurrent",
            concurrency=1,
            scope="pilot_only",
            timeout_override=5.0,
        )
        self.assertTrue(ext_pilot["ok"])
        ext_pid = ext_pilot["project_id"]
        self.assertTrue(ext_pid.startswith("ext_"))
        self.assertNotEqual(ext_pid, ag_pid)
        self.assertEqual(ext_pid, self.engine._job_dir(ext_pid).name)
        self.assertEqual(ext_pilot["job_mode"], "external")

        pilot_st = self.engine.wait_external_task(ext_pilot["task_id"], timeout=5.0)
        self.assertEqual(pilot_st["status"], "done")
        self.assertEqual(pilot_st["exported_path"], "")  # pilot_only must never auto-export

        # Agent job must remain completely untouched
        ag_status_after = self.engine.get_status(ag_pid, heal_stalled=False)
        self.assertEqual(ag_status_after["exemplar_chunk_id"], "")
        self.assertEqual(ag_status_after["job_mode"], "agent")

        # list_jobs must expose BOTH jobs with exact matching project_ids and separate job_modes
        jobs_map = {j["project_id"]: j for j in self.engine.list_jobs()}
        self.assertIn(ag_pid, jobs_map)
        self.assertIn(ext_pid, jobs_map)
        self.assertEqual(jobs_map[ag_pid]["job_mode"], "agent")
        self.assertEqual(jobs_map[ext_pid]["job_mode"], "external")

        # 3. Complete the external job, then re-clicking pilot_only or pending must reject with job_already_completed
        ext_full = self.engine.start_external_translate(
            project_id=ext_pid,
            scope="pending",
            api_profile_id="main_api",
            execution_mode="concurrent",
            concurrency=2,
            timeout_override=5.0,
        )
        self.assertTrue(ext_full["ok"])
        full_st = self.engine.wait_external_task(ext_full["task_id"], timeout=5.0)
        self.assertEqual(full_st["status"], "done")
        self.assertTrue(Path(full_st["exported_path"]).is_file())

        re_pilot = self.engine.start_new_external_job(
            source_path=str(src),
            guide_text="# 规范\n自然翻译。",
            target_chars=80,
            max_chars=140,
            api_id="main_api",
            scope="pilot_only",
            timeout_override=5.0,
        )
        self.assertFalse(re_pilot["ok"])
        self.assertTrue(re_pilot["rejected"])
        self.assertEqual(re_pilot["reason"], "job_already_completed")
        self.assertEqual(re_pilot["project_id"], ext_pid)

        re_full = self.engine.start_new_external_job(
            source_path=str(src),
            guide_text="# 规范\n自然翻译。",
            target_chars=80,
            max_chars=140,
            api_id="main_api",
            scope="pending",
            timeout_override=5.0,
        )
        self.assertFalse(re_full["ok"])
        self.assertTrue(re_full["rejected"])
        self.assertEqual(re_full["reason"], "job_already_completed")

        # 4. Re-running init_sample with different target_chars must NOT clobber existing chunks.json boundaries
        orig_chunks_count = translator_engine.read_json(self.engine._paths(ext_pid)["chunks"])["total_chunks"]
        self.engine.init_sample(
            source_path=str(src),
            project_id=ext_pid,
            guide_text="# 规范\n自然翻译。",
            target_chars=5000,
            max_chars=6000,
            job_mode="external",
        )
        after_chunks_count = translator_engine.read_json(self.engine._paths(ext_pid)["chunks"])["total_chunks"]
        self.assertEqual(after_chunks_count, orig_chunks_count)

        # 5. Legacy leading-underscore project_id compatibility for delete_job without weakening traversal guard
        legacy_del = self.engine.delete_job(project_id=f"____{ag_pid}")
        self.assertTrue(legacy_del["deleted"])
        self.assertEqual(legacy_del["deleted_ids"], [ag_pid])
        self.assertFalse((self.engine.jobs_dir / ag_pid).exists())


class TestV150PilotExemplarAndAgentAudit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name) / "PLUGIN_DATA"
        self.engine = translator_engine.TranslatorEngine(data_dir=self.data_dir)
        self.src_dir = Path(self.tmp.name) / "src"
        self.src_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dual_pilot_sampling_representative_sequential_and_preset(self):
        default_preset = self.engine.get_launch_preset()
        self.assertEqual(default_preset["pilot_mode"], "representative")
        saved_seq = self.engine.save_launch_preset({"pilot_mode": "sequential"})
        self.assertEqual(saved_seq["pilot_mode"], "sequential")
        self.assertEqual(self.engine.get_launch_preset()["pilot_mode"], "sequential")
        self.engine.save_launch_preset({"pilot_mode": "representative"})

        # Build 6 chunks across sections: #0 short narration fragment, #1 & #4 rich multi-speaker dialogue + glossary
        c0 = "夜が明けた。静かな朝だった。"
        c1 = "\n".join([
            "【妃愛】\n「お兄ちゃん、魔導書の件なんだけどさ！」",
            "【華乃】\n「先輩、それって学園の禁忌ですよっ。」",
            "【妃愛】\n「大丈夫だよ、お兄ちゃんなら！」",
        ] * 4)
        c2 = ("風が校庭を吹き抜けていく。誰もいない廊下に足音が響く。" * 5)
        c3 = ("図書館の時計が正午を告げた。窓の外では雲が流れている。" * 5)
        c4 = "\n".join([
            "【華乃】\n「先輩、生徒会室の鍵を持ってきました！」",
            "【妃愛】\n「お兄ちゃん、魔法陣の準備はバッチリだよ！」",
            "【先生】\n「二人とも、魔導書は慎重に扱いなさい。」",
        ] * 4)
        c5 = "そして放課後になった。"

        chunks = [
            {
                "chunk_id": str(i),
                "index": i,
                "volume_index": 0,
                "char_start": 0,
                "char_end": len(txt),
                "char_count": len(txt),
                "dialogue_density": translator_engine.compute_dialogue_density(txt),
                "speakers": list(translator_engine.extract_speakers_with_counts(txt).keys()),
                "source_text": txt,
            }
            for i, txt in enumerate([c0, c1, c2, c3, c4, c5])
        ]
        glossary = [
            {"src": "お兄ちゃん", "dst": "哥哥"},
            {"src": "魔導書", "dst": "魔导书"},
            {"src": "魔法陣", "dst": "魔法阵"},
        ]

        # Fragment c0 must score significantly lower than representative dialogue chunks c1/c4
        s0 = self.engine._score_chunk_for_pilot(chunks[0], glossary, target_chars=300)
        s1 = self.engine._score_chunk_for_pilot(chunks[1], glossary, target_chars=300)
        s2 = self.engine._score_chunk_for_pilot(chunks[2], glossary, target_chars=300)
        self.assertLess(s0, s2)
        self.assertGreater(s1, s2)

        # Stratified representative selection across 2 buckets picks both #1 and #4
        rep_2 = self.engine._select_pilot_chunks(chunks, glossary, target_chars=300, mode="representative", count=2)
        self.assertEqual([c["chunk_id"] for c in rep_2], ["1", "4"])

        # Backward-compatible alias 'high_dialogue' behaves identically to 'representative'
        hd_2 = self.engine._select_pilot_chunks(chunks, glossary, target_chars=300, mode="high_dialogue", count=2)
        self.assertEqual([c["chunk_id"] for c in hd_2], ["1", "4"])

        # Sequential picks from #0
        seq_2 = self.engine._select_pilot_chunks(chunks, glossary, target_chars=300, mode="sequential", count=2)
        self.assertEqual([c["chunk_id"] for c in seq_2], ["0", "1"])

    def test_agent_exemplar_lifecycle_reset_and_first_turn_injection(self):
        # 1. Multi-chunk file (> 1400 chars in each chunk so exemplar truncation by line alignment is exercised)
        para_dlg = (
            "【妃愛】\n「お兄ちゃん、今日こそ学園祭の買い出しに行く約束だよ！」\n"
            "【華乃】\n「先輩、予算表と買い物リストを預かってきました。」\n"
        )
        long_chunk_a = "静かな朝の廊下。\n" + (para_dlg * 20)
        long_chunk_b = "放課後の教室。\n" + (para_dlg * 20)
        src_file = self.src_dir / "long_novel.txt"
        src_file.write_text("\n\n".join([long_chunk_a, long_chunk_b, long_chunk_a, long_chunk_b]), encoding="utf-8")

        self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_ex_life",
            guide_text="# 权威规范\n妃愛称主角为哥哥。",
            target_chars=1800,
            max_chars=2600,
            chunks_per_volume=10,
        )

        # Single pilot -> approve_pilot defaults to single_pilot
        p0 = self.engine.pilot_step("job_ex_life", mode="sequential", count=1)
        cid0 = p0["chunk_id"]
        tr0 = p0["source_text"].replace("お兄ちゃん", "哥哥").replace("先輩", "学长")
        self.engine.pilot_step("job_ex_life", chunk_id=cid0, translated_text=tr0)
        app1 = self.engine.approve_pilot("job_ex_life")
        self.assertEqual(app1["exemplar_chunk_id"], cid0)
        self.assertEqual(app1["exemplar_selection_source"], "single_pilot")
        self.assertTrue(self.engine._paths("job_ex_life")["exemplar_preview"].exists())

        # Reset pilot -> clears old exemplar_chunk_id, exemplar_manual, and removes old exemplar_preview.txt
        p_reset = self.engine.pilot_step("job_ex_life", mode="representative", count=2, reset=True)
        cp_after_reset = translator_engine.read_json(self.engine._paths("job_ex_life")["checkpoint"])
        self.assertEqual(cp_after_reset.get("exemplar_chunk_id"), "")
        self.assertFalse(cp_after_reset.get("exemplar_manual"))
        self.assertFalse(self.engine._paths("job_ex_life")["exemplar_preview"].exists())

        # Complete 2 pilot chunks, then test manual set_exemplar_chunk priority
        pilot_ids = list(p_reset["pilot_chunk_ids"])
        self.assertEqual(len(pilot_ids), 2)
        cur = p_reset
        while cur.get("next_action") == "translate_pilot":
            cur_cid = cur["chunk_id"]
            cur = self.engine.pilot_step(
                "job_ex_life",
                chunk_id=cur_cid,
                translated_text=cur["source_text"].replace("お兄ちゃん", "哥哥").replace("先輩", "学长"),
            )
        self.assertEqual(cur["next_action"], "pilot_ready_for_review")

        # Auto-scored path (before manual lock) vs manual set_exemplar_chunk
        set_res = self.engine.set_exemplar_chunk("job_ex_life", pilot_ids[1])
        self.assertTrue(set_res["saved"])
        self.assertEqual(set_res["exemplar_chunk_id"], pilot_ids[1])

        app2 = self.engine.approve_pilot("job_ex_life")
        self.assertEqual(app2["exemplar_chunk_id"], pilot_ids[1])
        self.assertEqual(app2["exemplar_selection_source"], "manual")

        # Auto-scored fallback on 2 pilots when manual flag is false
        p_auto_src = self.src_dir / "auto_scored.txt"
        p_auto_src.write_text("\n\n".join([long_chunk_a, long_chunk_b, long_chunk_a, long_chunk_b]), encoding="utf-8")
        self.engine.init_sample(
            source_path=str(p_auto_src),
            project_id="job_ex_auto",
            guide_text="# 规范\n自然口语。",
            target_chars=1800,
            max_chars=2600,
        )
        cur_a = self.engine.pilot_step("job_ex_auto", mode="sequential", count=2)
        while cur_a.get("next_action") == "translate_pilot":
            cur_a = self.engine.pilot_step(
                "job_ex_auto",
                chunk_id=cur_a["chunk_id"],
                translated_text=cur_a["source_text"].replace("お兄ちゃん", "哥哥").replace("先輩", "学长"),
            )
        app_auto = self.engine.approve_pilot("job_ex_auto")
        self.assertEqual(app_auto["exemplar_selection_source"], "auto_scored")
        self.assertIn(app_auto["exemplar_chunk_id"], ["0", "1"])

        # First-turn translate_step injects compact line-aligned exemplar <= 1400 chars; 2nd call omits exemplar
        st0 = self.engine.translate_step("job_ex_life", volume_index=0)
        self.assertEqual(st0["next_action"], "translate")
        self.assertIn("exemplar", st0)
        ex_block = st0["exemplar"]
        self.assertEqual(ex_block["chunk_id"], pilot_ids[1])
        self.assertTrue(ex_block["truncated"])
        self.assertLessEqual(len(ex_block["source_excerpt"]), 1400)
        self.assertLessEqual(len(ex_block["translated_excerpt"]), 1400)
        self.assertGreater(len(ex_block["source_excerpt"]), 100)

        st1 = self.engine.translate_step(
            "job_ex_life",
            volume_index=0,
            chunk_id=st0["chunk_id"],
            translated_text=st0["source_text"].replace("お兄ちゃん", "哥哥").replace("先輩", "学长"),
        )
        if st1.get("next_action") == "translate":
            self.assertNotIn("exemplar", st1)

    def test_hybrid_agent_audit_scheme_a_and_local_ledger_upgrade(self):
        src_file = self.src_dir / "audit_novel.txt"
        part = "【妃愛】\n「お兄ちゃん、これから図書館へ行くよ。」\n" * 6
        src_file.write_text("\n\n".join([part] * 6), encoding="utf-8")

        pid = "job_audit_123456789"
        self.engine.init_sample(
            source_path=str(src_file),
            project_id=pid,
            guide_text="# 规范\n自然流畅。",
            target_chars=220,
            max_chars=360,
            chunks_per_volume=3,
        )

        # Run Scheme-A translate_step across volume 0 and volume 1
        s0 = self.engine.translate_step(pid, volume_index=0)
        self.assertEqual(s0["next_action"], "translate")
        s1 = self.engine.translate_step(
            pid,
            volume_index=0,
            chunk_id=s0["chunk_id"],
            translated_text=s0["source_text"].replace("お兄ちゃん", "哥哥"),
        )
        self.engine.translate_step(
            pid,
            volume_index=1,
            chunk_id=None,
        )

        # Without ledger dir -> Scheme-A estimated fallback
        missing_root = Path(self.tmp.name) / "nonexistent_agy"
        self.engine._agy_root_override = missing_root
        detail_est = self.engine.get_job_detail(pid)
        audit_est = detail_est["agent_audit"]
        self.assertEqual(audit_est["source"], "estimated")
        self.assertEqual(len(audit_est["volumes"]), 2)
        self.assertGreater(audit_est["totals"]["call_count"], 0)
        self.assertGreater(audit_est["totals"]["peak_context_tokens"], 0)

        # Construct mock Antigravity ledger & subagent descriptors
        mock_agy = Path(self.tmp.name) / "mock_agy"
        sub_dir = mock_agy / "brain" / "parent_conv_1" / ".system_generated" / "subagents"
        sub_dir.mkdir(parents=True, exist_ok=True)
        ledger_dir = mock_agy / "account_ledgers"
        ledger_dir.mkdir(parents=True, exist_ok=True)

        # Tagged subagent for Volume 0 + untagged time-window-matched subagent for Volume 1 + unrelated job Volume 0
        (sub_dir / "sub_vol0_target.json").write_text(
            json.dumps({
                "conversationId": "sub_vol0_target",
                "subagentDescriptor": {"role": f"Volume 0 Translator [{pid[:12]}]"},
            }),
            encoding="utf-8",
        )
        (sub_dir / "sub_vol1_untagged.json").write_text(
            json.dumps({
                "conversationId": "sub_vol1_untagged",
                "subagentDescriptor": {"role": "Volume 1 Translator"},
            }),
            encoding="utf-8",
        )
        (sub_dir / "sub_vol0_other.json").write_text(
            json.dumps({
                "conversationId": "sub_vol0_other",
                "subagentDescriptor": {"role": "Volume 0 Translator [other_job_99]"},
            }),
            encoding="utf-8",
        )

        cp = translator_engine.read_json(self.engine._paths(pid)["checkpoint"])
        v1_start = cp["agent_audit"]["volumes"]["1"]["started_at"]
        (ledger_dir / "acct_mock.json").write_text(
            json.dumps({
                "version": 1,
                "accountScopeKey": "acct_secret_hash_must_not_leak",
                "calls": {
                    "sub_vol0_target#1": {
                        "cascadeId": "sub_vol0_target",
                        "responseId": "resp_secret_0",
                        "modelLabel": "Gemini 4 Hydrogen (Medium)",
                        "inputTokens": 12000,
                        "cacheReadTokens": 0,
                        "outputTokens": 400,
                        "thinkingTokens": 50,
                        "totalTokens": 12450,
                        "costUSD": 0.025,
                        "durationSec": 3.2,
                        "isEstimated": False,
                        "timestamp": (v1_start - 10) * 1000,
                    },
                    "sub_vol0_target#2": {
                        "cascadeId": "sub_vol0_target",
                        "responseId": "resp_secret_1",
                        "modelLabel": "Gemini 4 Hydrogen (Medium)",
                        "inputTokens": 2000,
                        "cacheReadTokens": 15000,
                        "outputTokens": 600,
                        "thinkingTokens": 0,
                        "totalTokens": 17600,
                        "costUSD": 0.015,
                        "durationSec": 4.0,
                        "isEstimated": False,
                        "timestamp": (v1_start - 4) * 1000,
                    },
                    "sub_vol1_untagged#1": {
                        "cascadeId": "sub_vol1_untagged",
                        "modelLabel": "Gemini 4 Hydrogen (Low)",
                        "inputTokens": 8000,
                        "cacheReadTokens": 8000,
                        "outputTokens": 500,
                        "thinkingTokens": 0,
                        "totalTokens": 16500,
                        "costUSD": 0.012,
                        "durationSec": 2.5,
                        "isEstimated": False,
                        "timestamp": v1_start * 1000,
                    },
                    "sub_vol0_other#1": {
                        "cascadeId": "sub_vol0_other",
                        "modelLabel": "Other Model",
                        "inputTokens": 999999,
                        "cacheReadTokens": 0,
                        "outputTokens": 1,
                        "totalTokens": 1000000,
                        "costUSD": 99.0,
                        "durationSec": 1.0,
                        "isEstimated": False,
                        "timestamp": v1_start * 1000,
                    },
                },
            }),
            encoding="utf-8",
        )

        self.engine._agy_root_override = mock_agy
        detail_led = self.engine.get_job_detail(pid)
        audit_led = detail_led["agent_audit"]
        self.assertEqual(audit_led["source"], "ledger")
        v0 = next(v for v in audit_led["volumes"] if v["volume_index"] == 0)
        self.assertEqual(v0["source"], "ledger")
        self.assertEqual(v0["call_count"], 2)
        self.assertEqual(v0["peak_context_tokens"], 17000)
        self.assertAlmostEqual(v0["cache_hit_rate"], round(15000 / 29000, 4))
        self.assertAlmostEqual(v0["cost_usd"], 0.04)
        self.assertEqual(audit_led["totals"]["call_count"], 3)
        # Sensitive fields must never leak
        serialized = json.dumps(audit_led, ensure_ascii=False)
        self.assertNotIn("acct_secret_hash_must_not_leak", serialized)
        self.assertNotIn("resp_secret_0", serialized)
        self.assertNotIn("sub_vol0_target", serialized)

        # Corrupted ledger JSON silently falls back to Scheme-A estimated
        (ledger_dir / "acct_mock.json").write_text("{corrupted json", encoding="utf-8")
        detail_corrupt = self.engine.get_job_detail(pid)
        self.assertEqual(detail_corrupt["agent_audit"]["source"], "estimated")

    def test_v150_seal_pilot_count_quota_dual_cols_and_agent_defaults(self):
        # 1. Quota table splits 5H window and 7D weekly quota columns
        q = self.engine.estimate_gemini4_quota(100_000, output_ratio=1.0)
        md = q["markdown_table"]
        self.assertIn("预估 5H 窗口", md)
        self.assertIn("预估 7D 周额度", md)
        self.assertIn("2.1% / 0.35%", md)
        self.assertIn("7.2% / 1.2%", md)
        self.assertIn("16.0% / 2.7%", md)

        # 2. Agent vs External default chunking parameters in init_sample
        src_file = self.src_dir / "defaults_check.txt"
        src_file.write_text("「テスト」\n\n" * 40, encoding="utf-8")
        self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_agent_def",
            guide_text="# 规范\n自然。",
            job_mode="agent",
        )
        ag_chunks_doc = translator_engine.read_json(self.engine._paths("job_agent_def")["chunks"])
        self.assertEqual(ag_chunks_doc["target_chars"], 2400)
        self.assertEqual(ag_chunks_doc["max_chars"], 3000)
        self.assertEqual(ag_chunks_doc["chunks_per_volume"], 18)

        self.engine.init_sample(
            source_path=str(src_file),
            project_id="job_ext_def",
            guide_text="# 规范\n自然。",
            job_mode="external",
        )
        ext_chunks_doc = translator_engine.read_json(self.engine._paths("job_ext_def")["chunks"])
        self.assertEqual(ext_chunks_doc["target_chars"], 3000)
        self.assertEqual(ext_chunks_doc["max_chars"], 4200)
        self.assertEqual(ext_chunks_doc["chunks_per_volume"], 18)

        # 3. pilot_pending is counted under counts['pilot_pending'] and excluded from counts['pending']
        multi_file = self.src_dir / "pilot_cnt.txt"
        multi_file.write_text("\n\n".join([("【A】\n「こんにちは。」\n" * 8) for _ in range(4)]), encoding="utf-8")
        self.engine.init_sample(
            source_path=str(multi_file),
            project_id="job_pilot_cnt",
            guide_text="# 规范\n自然。",
            target_chars=200,
            max_chars=300,
        )
        p0 = self.engine.pilot_step("job_pilot_cnt", count=1, mode="sequential")
        self.assertEqual(p0["chunk_id"], "0")
        self.assertEqual(p0["display_index"], 1)
        self.assertEqual(p0["pilot_display_indices"], [1])
        p_done = self.engine.pilot_step("job_pilot_cnt", chunk_id=p0["chunk_id"], translated_text=p0["source_text"].replace("こんにちは", "你好"))
        self.assertEqual(p_done["pilot_display_indices"], [1])
        preview_txt = Path(p_done["pilot_preview_path"]).read_text(encoding="utf-8")
        self.assertIn("## Chunk #1 (id: 0,", preview_txt)
        page_pilot = self.engine.get_chunk_page("job_pilot_cnt", page=1, page_size=100)
        self.assertEqual(page_pilot["counts"]["pilot_pending"], 1)
        self.assertEqual(page_pilot["counts"]["pending"], page_pilot["total_chunks"] - 1)
        app = self.engine.approve_pilot("job_pilot_cnt", fetch_next=True)
        self.assertEqual(app["exemplar_chunk_id"], "0")
        self.assertEqual(app["exemplar_display_index"], 1)
        if app.get("next_action") == "translate":
            self.assertEqual(app["display_index"], 2)
        page = self.engine.get_chunk_page("job_pilot_cnt", page=1, page_size=100)
        self.assertEqual(page["counts"]["pilot_pending"], 0)
        self.assertEqual(page["counts"]["done"], 1)
        detail = self.engine.get_job_detail("job_pilot_cnt")
        self.assertEqual(detail["exemplar_display_index"], 1)
        self.assertEqual(detail["chunks"][0]["index"], 1)

    def test_api_enabled_and_main_lead_roles_defaults_and_legacy_compat(self):
        # 1. Legacy config missing enabled/roles -> defaults to enabled=True, roles=["main", "lead"]
        cfg = self.engine.load_config()
        cfg["external_apis"] = [
            {
                "id": "legacy_node",
                "name": "Legacy Node",
                "protocol": "openai_compatible",
                "base_url": "https://example.com/v1",
                "model": "legacy-model",
                "api_key": "sk-legacy",
                "is_default": True,
            }
        ]
        translator_engine.atomic_write_json(self.engine.config_path, cfg)
        loaded = self.engine.get_api_configs()
        self.assertEqual(len(loaded), 1)
        self.assertTrue(loaded[0]["enabled"])
        self.assertEqual(loaded[0]["roles"], ["main", "lead"])

        # 2. Brand-new API without roles -> defaults to enabled=True, roles=["main"]
        saved_new = self.engine.save_api_config(
            {
                "id": "new_main",
                "name": "New Main",
                "base_url": "https://example.com/v1",
                "model": "main-model",
                "api_key": "sk-main",
            }
        )
        self.assertTrue(saved_new["enabled"])
        self.assertEqual(saved_new["roles"], ["main"])

        # 3. Lead-only node cannot hold is_default; disabling legacy_node promotes new_main to default
        saved_lead = self.engine.save_api_config(
            {
                "id": "lead_only",
                "name": "Lead Only",
                "base_url": "https://example.com/v1",
                "model": "lead-model",
                "api_key": "sk-lead",
                "roles": ["lead"],
                "is_default": True,
            }
        )
        self.assertEqual(saved_lead["roles"], ["lead"])
        self.assertFalse(saved_lead["is_default"])

        self.engine.save_api_config({**loaded[0], "enabled": False})
        after_map = {a["id"]: a for a in self.engine.get_api_configs()}
        self.assertFalse(after_map["legacy_node"]["enabled"])
        self.assertFalse(after_map["legacy_node"]["is_default"])
        self.assertTrue(after_map["new_main"]["is_default"])
        self.assertEqual(self.engine._find_api_profile(None)["id"], "new_main")

    def test_external_chunk_reasoning_audit_fields_and_detail_exposure(self):
        class _AuditMockHandler(http.server.BaseHTTPRequestHandler):
            last_req_body = {}
            resp_payload = {}

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                _AuditMockHandler.last_req_body = json.loads(raw)
                body = json.dumps(_AuditMockHandler.resp_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = _ThreadingHTTPServer(("127.0.0.1", 0), _AuditMockHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            src_file = self.src_dir / "audit_src.txt"
            src_file.write_text("【妃愛】\n「お兄ちゃん、テストだよ！」\n", encoding="utf-8")
            pid = "ext_audit_test"
            init_res = self.engine.init_sample(
                source_path=str(src_file),
                project_id=pid,
                guide_text="# Style\n保持妹妹撒娇口吻。\n",
                job_mode="external",
            )
            pid = init_res["project_id"]

            # Case 1: explicit reasoning_effort=low + provider + reasoning_tokens
            _AuditMockHandler.resp_payload = {
                "provider": "Google AI Studio",
                "choices": [{"message": {"content": "【妃爱】\n「哥哥，这是测试哦！」"}}],
                "usage": {"completion_tokens_details": {"reasoning_tokens": 128}},
            }
            prof_low = {
                "id": "audit_low",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "model": "mock-model",
                "api_key": "sk-test",
                "timeout_sec": 10,
                "temperature": 0.3,
                "reasoning_effort": "low",
            }
            ev_cancel = threading.Event()
            out = self.engine._call_external_completion_with_retry(
                profile=prof_low,
                messages=[{"role": "user", "content": "hi"}],
                cancel_event=ev_cancel,
            )
            meta = self.engine._pop_last_external_meta()
            self.assertEqual(meta["reasoning_effort_req"], "low")
            self.assertEqual(meta["reasoning_tokens"], 128)
            self.assertEqual(meta["upstream_provider"], "Google AI Studio")
            self.assertEqual(_AuditMockHandler.last_req_body.get("reasoning_effort"), "low")

            self.engine._record_external_chunk_result(
                project_id=pid,
                task_state={"completed": [], "failed": {}, "abnormal_chunk_ids": []},
                chunk_id="0",
                src_text="【妃愛】\n「お兄ちゃん、テストだよ！」\n",
                cleaned_text=out,
                active_profile=prof_low,
                translated_by="lead_exemplar",
                request_meta=meta,
            )
            detail = self.engine.get_chunk_detail(pid, "0")
            self.assertEqual(detail["reasoning_effort_req"], "low")
            self.assertEqual(detail["reasoning_tokens"], 128)
            self.assertEqual(detail["upstream_provider"], "Google AI Studio")

            # Case 2: omitted reasoning_effort -> empty string in request_meta
            _AuditMockHandler.resp_payload = {
                "choices": [{"message": {"content": "【妃爱】\n「哥哥，这是默认测试哦！」"}}],
            }
            prof_def = {**prof_low, "reasoning_effort": ""}
            self.engine._call_external_completion_with_retry(
                profile=prof_def,
                messages=[{"role": "user", "content": "hi"}],
                cancel_event=ev_cancel,
            )
            meta2 = self.engine._pop_last_external_meta()
            self.assertNotIn("reasoning_effort", _AuditMockHandler.last_req_body)
            self.assertEqual(meta2["reasoning_effort_req"], "")
            self.assertIsNone(meta2["reasoning_tokens"])
            self.assertEqual(meta2["upstream_provider"], "")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
