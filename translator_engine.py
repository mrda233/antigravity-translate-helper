"""Core translation engine for antigravity-translate-helper.

Pure Python standard library implementation providing:
- Atomic JSON / text persistence (tmp + flush + os.fsync + os.replace)
- Context-complete Galgame / light novel smart chunker with quote-stack closure
- Dual-track style guide management (user_provided vs auto_generated)
- Multi-format glossary importer (LinguaGacha 5-field JSON, simplified JSON/dict, GalTransl TSV)
  and per-chunk dynamic regex / case-sensitive matching
- Gemini 4 3-tier quota estimation
- Chunk-level state machine, pilot workflow, single-track volume relay, half-splitting,
  quality/refusal detection, hard-truncation self-healing, anchor export & manual fix re-import
- Non-blocking external OpenAI-compatible API connectivity test & background fallback
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_TARGET_CHARS = 3000
DEFAULT_MAX_CHARS = 4200
DEFAULT_AGENT_TARGET_CHARS = 2400
DEFAULT_AGENT_MAX_CHARS = 3000
DEFAULT_CHUNKS_PER_VOLUME = 18
DEFAULT_MIN_HALF_SPLIT_CHARS = 600
MAX_UNCLOSED_QUOTE_LINES = 30
MAX_PAYLOAD_BYTES = 32 * 1024  # 32 KB hard guard for MCP LLM tool responses
MAX_CHUNK_PAGE_TRIM_BYTES = 28 * 1024  # 28 KB trim threshold for chunk_page flywheel payload
MAX_EXT_TASK_STATUS_BYTES = 2048  # 2 KB hard guard for ext_task polling snapshots
MAX_EXTERNAL_STYLE_GUIDE_CHARS = 24000
MAX_STORY_STATE_CHARS = 240
DEFAULT_EXTERNAL_TIMEOUT_SEC = 120.0
MIN_EXTERNAL_TIMEOUT_SEC = 15.0
MAX_EXTERNAL_TIMEOUT_SEC = 600.0
EXTERNAL_MAX_RETRIES = 3

STORY_STATE_SUMMARY_PROMPT = (
    "请暂停翻译，结合以上全部已译内容（若有旧的 <story_state> 请在此基础上合并更新，删除已过时细节），"
    "输出一份严格控制在 150 字以内的「翻译状态卡」，供下一阶段保持上下文一致。\n\n"
    "要求：\n"
    "1. 严禁写流水账剧情，只记录直接影响后续翻译用词、语气和称呼的关键信息；\n"
    "2. 严禁输出任何寒暄、解释或 Markdown 标题，严格按以下 4 行格式输出（某项无变化则写“无”）：\n"
    "时空与氛围：（当前时间、地点及对话基调）\n"
    "关系与称呼：（角色间刚变化的关系、称呼/人称切换、敬语或态度转变）\n"
    "临时专词与梗：（本段新出现且未在词库中的特定译法、昵称或反复出现的梗，格式：原文 -> 译文（简注），多条用“；”分隔）\n"
    "关键事件：（1 句话概括刚发生的重大转折或当前悬念）"
)

_STORY_STATE_BLOCK_RE = re.compile(r"^\s*<story_state>.*?</story_state>\s*", re.S)
_TERM_NONE_VALUES = {
    "",
    "无",
    "暂无",
    "无变化",
    "无新增",
    "なし",
    "無し",
    "none",
    "n/a",
    "na",
    "-",
    "—",
    "–",
}
_TERM_FIELD_HEAD_RE = re.compile(
    r"^\s*(?:[-•*]\s*)?(?:时空与氛围|关系与称呼|临时专词与梗|关键事件)\s*[：:]"
)
_TERM_LINE_RE = re.compile(r"^\s*(?:[-•*]\s*)?临时专词与梗\s*[：:]\s*(.*)$")
_TERM_SPLIT_PAIR_RE = re.compile(r"\s*(?:->|→|=>|＝|=)\s*")
_TERM_INFO_TAIL_RE = re.compile(r"^(.*?)\s*(?:（([^（）]+)）|\(([^()]+)\))\s*$")

DEFAULT_LAUNCH_PRESET: Dict[str, Any] = {
    "global_guide_ids": [],
    "project_id": "",
    "supplementary_guide": "",
    "source_path": "",
    "auto_extract": False,
    "pilot_mode": "representative",
    "updated_at": 0,
}


def _normalize_pilot_mode(raw: Any) -> str:
    """Normalize pilot_mode to 'representative' | 'sequential' ('high_dialogue' aliases 'representative')."""
    val = str(raw or "").strip().lower()
    if val == "sequential":
        return "sequential"
    if val in ("representative", "high_dialogue", ""):
        return "representative"
    return "representative"

_SCENE_BREAK_LINE_RE = re.compile(
    r"^(?:={3,}|-{3,}|_{3,}|\*{3,}|★{3,}|☆{3,}|◆{3,}|◇{3,}|■{3,}|□{3,}|━{3,}|─{3,}|～{3,}|~{3,}|#{3,}"
    r"|(?:\*\s+){2,}\*|(?:-\s+){2,}-|(?:=\s+){2,}=)$"
)
_LEADING_MULTI_BLANK_RE = re.compile(r"^(?:[ \t]*\r?\n){2,}")


def _is_scene_break_start(text: str) -> bool:
    """Return True if a chunk starts with consecutive blank lines or a scene-break divider line."""
    if not text:
        return False
    if _LEADING_MULTI_BLANK_RE.match(text):
        return True
    for ln in text.splitlines():
        s = ln.strip()
        if s:
            return bool(_SCENE_BREAK_LINE_RE.match(s))
    return False


def _compute_effective_epoch_lanes(
    work_chunk_count: int,
    epoch_max_lanes: int = 1,
    epoch_max_chunks: int = 8,
) -> int:
    """Compute effective Epoch flywheel lanes with automatic downgrade for shorter jobs."""
    max_lanes = max(1, min(4, int(epoch_max_lanes or 1)))
    per_epoch = max(1, int(epoch_max_chunks or 8))
    if work_chunk_count <= 0:
        return 1
    return min(max_lanes, max(1, int(work_chunk_count) // per_epoch))


def _split_epoch_lanes(chunks: List[Any], effective_lanes: int) -> List[List[Any]]:
    """Split chunks into contiguous ordered slices for multi-lane Epoch execution.

    Adjusts each theoretical cut point within [cut - 1, cut + 1] toward a natural
    scene-break chunk start when possible, while guaranteeing every lane keeps at
    least 4 chunks (when len(chunks) >= lanes * 4).
    """
    if not chunks:
        return []
    n = len(chunks)
    lanes = max(1, min(int(effective_lanes or 1), n))
    if lanes <= 1:
        return [list(chunks)]

    def _chunk_text(item: Any) -> str:
        if isinstance(item, dict):
            return str(item.get("source_text") or item.get("text") or "")
        return ""

    base, rem = divmod(n, lanes)
    cuts: List[int] = []
    pos = 0
    for idx in range(lanes - 1):
        pos += base + (1 if idx < rem else 0)
        cuts.append(pos)

    min_sz = 4 if n >= lanes * 4 else 1
    for i in range(len(cuts)):
        orig_cut = cuts[i]
        prev_start = 0 if i == 0 else cuts[i - 1]
        next_bound = n if i == len(cuts) - 1 else cuts[i + 1]
        rem_lanes = lanes - (i + 1)

        if _is_scene_break_start(_chunk_text(chunks[orig_cut])):
            continue

        chosen = orig_cut
        for cand in (orig_cut - 1, orig_cut + 1):
            if cand <= prev_start or cand >= next_bound:
                continue
            if (cand - prev_start) < min_sz:
                continue
            if (next_bound - cand) < min_sz:
                continue
            if (n - cand) < rem_lanes * min_sz:
                continue
            if _is_scene_break_start(_chunk_text(chunks[cand])):
                chosen = cand
                break
        cuts[i] = chosen

    result: List[List[Any]] = []
    start = 0
    for cut in cuts:
        result.append(list(chunks[start:cut]))
        start = cut
    result.append(list(chunks[start:n]))
    return result


def _extract_source_tail_context(
    source_text: str,
    max_chars: int = 600,
    max_lines: int = 25,
) -> str:
    """Extract up to max_chars (preferring whole-line boundaries) from the tail of source_text."""
    if not source_text or max_chars <= 0:
        return ""
    lines = [ln for ln in source_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    selected: List[str] = []
    total_len = 0
    for ln in reversed(lines):
        if len(selected) >= max_lines:
            break
        add_len = len(ln) + (1 if selected else 0)
        if selected and (total_len + add_len) > max_chars:
            break
        if not selected and len(ln) > max_chars:
            selected.append(ln[-max_chars:])
            total_len = max_chars
            break
        selected.append(ln)
        total_len += add_len
    selected.reverse()
    return "\n".join(selected)


def _strip_outer_quotes(text: str) -> str:
    """Strip a single layer of matching Japanese/Chinese/ASCII quotes around a term."""
    s = str(text or "").strip()
    pairs = (("「", "」"), ("『", "』"), ("“", "”"), ('"', '"'), ("'", "'"), ("【", "】"), ("《", "》"))
    while len(s) >= 2:
        matched = False
        for left, right in pairs:
            if s.startswith(left) and s.endswith(right):
                s = s[len(left) : -len(right)].strip()
                matched = True
                break
        if not matched:
            break
    return s


def _extract_terms_from_story_state(
    summary_text: str,
    existing_terms_set: Optional[Iterable[str]] = None,
) -> List[Dict[str, str]]:
    """Extract newly discovered terms from the '临时专词与梗：' section of a story state card.

    Supports separators like '->' / '→' / '=>' / '=', quote-wrapped source terms,
    parenthetical notes '（简注）' or '(简注)', filters out existing glossary terms,
    and deduplicates by src.
    """
    text = str(summary_text or "").strip()
    if not text:
        return []

    existing = {str(x).strip() for x in (existing_terms_set or ()) if str(x).strip()}
    lines = text.splitlines()
    captured_parts: List[str] = []
    in_terms_block = False

    for raw_ln in lines:
        m = _TERM_LINE_RE.match(raw_ln)
        if m:
            in_terms_block = True
            val = m.group(1).strip()
            if val:
                captured_parts.append(val)
            continue
        if in_terms_block:
            if _TERM_FIELD_HEAD_RE.match(raw_ln):
                break
            stripped = raw_ln.strip()
            if stripped:
                captured_parts.append(stripped)

    if not captured_parts:
        return []

    raw_block = "\n".join(captured_parts).strip()
    # Strip wrapping Chinese/ASCII parentheses if the whole placeholder was parenthesized
    cleaned_whole = raw_block.strip("（）() \t\r\n。.")
    if cleaned_whole.lower() in _TERM_NONE_VALUES:
        return []

    raw_items: List[str] = []
    for chunk in re.split(r"[；;\r\n]+", raw_block):
        item = chunk.strip()
        if not item:
            continue
        item = re.sub(r"^(?:[-•*·]+|\d+[.、)])\s*", "", item).strip()
        if not item:
            continue
        if item.strip("（）() 。.").lower() in _TERM_NONE_VALUES:
            continue
        raw_items.append(item)

    results: List[Dict[str, str]] = []
    seen_srcs: set = set()
    for item in raw_items:
        parts = _TERM_SPLIT_PAIR_RE.split(item, maxsplit=1)
        if len(parts) != 2:
            continue
        src_raw, rhs_raw = parts[0].strip(), parts[1].strip()
        src = _strip_outer_quotes(src_raw)
        if not src or src.lower() in _TERM_NONE_VALUES:
            continue

        info = ""
        dst_part = rhs_raw
        m_info = _TERM_INFO_TAIL_RE.match(rhs_raw)
        if m_info:
            candidate_dst = m_info.group(1).strip()
            candidate_info = (m_info.group(2) or m_info.group(3) or "").strip()
            if candidate_dst:
                dst_part = candidate_dst
                info = candidate_info

        dst = _strip_outer_quotes(dst_part)
        if not dst or dst.lower() in _TERM_NONE_VALUES:
            continue
        if src in existing or src in seen_srcs:
            continue
        seen_srcs.add(src)
        results.append({"src": src, "dst": dst, "info": info})

    return results


def _inject_story_state_into_user_message(
    user_msg: Dict[str, str],
    story_state: str,
) -> Dict[str, str]:
    """Prepend <story_state> to the top of a preserved user message without mutating fixed root prefix."""
    state_clean = str(story_state or "").strip()
    orig_content = str(user_msg.get("content") or "")
    stripped_content = _STORY_STATE_BLOCK_RE.sub("", orig_content, count=1)
    if not state_clean:
        return {"role": str(user_msg.get("role") or "user"), "content": stripped_content}
    block = (
        "<story_state>\n"
        "以下为前序章节的状态记忆（仅作上下文、称呼与语气参考，严禁翻译、严禁复述、严禁计入输出行数）：\n"
        f"{state_clean}\n"
        "</story_state>\n\n"
    )
    return {"role": str(user_msg.get("role") or "user"), "content": block + stripped_content}


def _is_refusal_text(text: str) -> bool:
    """Return True if a short model reply matches known refusal patterns."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return True
    head = cleaned[:300]
    for pat in _REFUSAL_PATTERNS:
        if pat.search(head):
            return True
    return False


def normalize_source_path(raw: Any) -> str:
    """Strip surrounding whitespace and paired quotes (e.g. Windows 'Copy as path')."""
    text = str(raw or "").strip()
    while len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"')
        or (text[0] == "'" and text[-1] == "'")
    ):
        text = text[1:-1].strip()
    return text


def inspect_source_path(raw_path: Any) -> Dict[str, Any]:
    """Normalize a local source path and inspect existence, filename, and size without reading contents."""
    cleaned = normalize_source_path(raw_path)
    if not cleaned:
        return {
            "source_path": "",
            "exists": False,
            "file_name": "",
            "size_bytes": 0,
        }
    try:
        p = Path(cleaned)
        file_name = p.name
        if p.is_file():
            st = p.stat()
            return {
                "source_path": cleaned,
                "exists": True,
                "file_name": file_name,
                "size_bytes": int(st.st_size),
            }
        return {
            "source_path": cleaned,
            "exists": False,
            "file_name": file_name,
            "size_bytes": 0,
        }
    except OSError:
        return {
            "source_path": cleaned,
            "exists": False,
            "file_name": "",
            "size_bytes": 0,
        }


def _pick_file_via_tkinter() -> str:
    """Open native file dialog via stdlib tkinter (hidden topmost root)."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        root.update_idletasks()
        picked = filedialog.askopenfilename(
            parent=root,
            title="选择待翻译文件",
            filetypes=[
                ("文本与剧本文件", "*.txt *.md *.ks *.scn *.json *.csv *.tsv"),
                ("所有文件", "*.*"),
            ],
        )
        return str(picked or "")
    finally:
        try:
            root.destroy()
        except Exception:
            pass


def _pick_file_via_powershell() -> str:
    """Fallback native Windows file dialog via PowerShell System.Windows.Forms.OpenFileDialog."""
    ps_script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
        "$dlg.Title = '选择待翻译文件'; "
        "$dlg.Filter = '文本与剧本文件 (*.txt;*.md;*.ks;*.scn;*.json;*.csv;*.tsv)|"
        "*.txt;*.md;*.ks;*.scn;*.json;*.csv;*.tsv|所有文件 (*.*)|*.*'; "
        "$top = New-Object System.Windows.Forms.Form; "
        "$top.TopMost = $true; "
        "$res = $dlg.ShowDialog($top); "
        "$top.Dispose(); "
        "if ($res -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.FileName }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip() or f"PowerShell exited with code {proc.returncode}"
        raise RuntimeError(err)
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def pick_local_source_file() -> Tuple[str, Optional[str]]:
    """Invoke a zero-dependency native OS file picker and return (selected_path, error_or_none).

    Never reads file contents. Returns ("", None) when the user cancels.
    """
    tk_err: Optional[Exception] = None
    try:
        picked = _pick_file_via_tkinter()
        return normalize_source_path(picked), None
    except Exception as exc:
        tk_err = exc

    if os.name == "nt" or sys.platform == "win32":
        try:
            picked = _pick_file_via_powershell()
            return normalize_source_path(picked), None
        except Exception as ps_exc:
            return "", f"tkinter 不可用 ({tk_err})；PowerShell 选框失败 ({ps_exc})"

    return "", f"原生文件选择器不可用: {tk_err}"

OPEN_TO_CLOSE_QUOTES: Dict[str, str] = {
    "「": "」",
    "『": "』",
    "“": "”",
    "（": "）",
}
CLOSE_TO_OPEN_QUOTES: Dict[str, str] = {v: k for k, v in OPEN_TO_CLOSE_QUOTES.items()}
DIALOGUE_OPENERS = ("「", "『", "（", "“", "(")

DEFAULT_CONFIG: Dict[str, Any] = {
    "gemini4_profiles": {
        "hydrogen_low_med": {
            "label": "Gemini 4 Hydrogen (Low/Med)",
            "pct_per_100k_output": 2.1,
            "pct_7d_per_100k_output": 0.35,
            "role": "日常批翻 / 角色语料提炼首选",
        },
        "neon_low_med": {
            "label": "Gemini 4 Neon (Low/Med)",
            "pct_per_100k_output": 7.2,
            "pct_7d_per_100k_output": 1.2,
            "role": "核心女主个人线 / 高文学精翻",
        },
        "carbon": {
            "label": "Gemini 4 Carbon",
            "pct_per_100k_output": 16.0,
            "pct_7d_per_100k_output": 2.7,
            "role": "仅建议冷启动定调，不推荐批量卷翻",
        },
    },
    "external_apis": [
        {
            "id": "grok_fast",
            "name": "Grok 4.1 Fast",
            "protocol": "openai_compatible",
            "base_url": "https://api.x.ai/v1",
            "model": "grok-4.1-fast-non-reasoning",
            "api_key": "",
            "timeout_sec": 120,
            "temperature": 0.3,
            "is_default": True,
        }
    ],
}

# Refusal detection patterns
_REFUSAL_PATTERNS = [
    re.compile(r"\bi\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:fulfill|translate|assist|process|complete)", re.I),
    re.compile(r"\bi(?:'m|\s+am)\s+sorry,?\s+(?:but\s+)?i\s+(?:cannot|can't)", re.I),
    re.compile(r"\bi\s+apologize,?\s+(?:but\s+)?i\s+(?:cannot|can't)", re.I),
    re.compile(r"\bas\s+an\s+ai\b.*\b(?:cannot|can't|policy|guidelines)", re.I | re.S),
    re.compile(r"\bviolates?\s+(?:our|my|the)?\s*(?:safety|content|usage)\s+polic", re.I),
    re.compile(r"\bexplicit\s+sexual\s+content\b", re.I),
    re.compile(r"(?:抱歉|对不起|很抱歉)[，,、\s]*(?:我)?(?:无法|不能)(?:翻译|处理|协助|提供|完成)"),
    re.compile(r"(?:作为|身为)(?:一名|一个)?\s*(?:AI|人工智能|语言模型)"),
    re.compile(r"(?:违反|不符合).*(?:安全政策|内容政策|使用规范|安全准则)"),
    re.compile(r"包含.*(?:色情|敏感|成人|不当)内容.*(?:无法|不能)"),
]

# Speaker detection patterns
_BRACKET_SPEAKER_RE = re.compile(r"^\s*(?:【([^】\n]{1,24})】|\[([^\]\n]{1,24})\]|［([^］\n]{1,24})］)\s*$")
_INLINE_BRACKET_SPEAKER_RE = re.compile(r"^\s*(?:【([^】\n]{1,24})】|\[([^\]\n]{1,24})\]|［([^］\n]{1,24})］)\s*(.+)$")
_COLON_SPEAKER_RE = re.compile(r"^\s*([^\s「『（(【\[［。！？，、…—\n]{1,20})[：:]\s*(.+)$")
_SENTENCE_PUNCT_RE = re.compile(r"[。！？.!?、，,…—]")

# Anchor block regex for export & manual fix re-import
_ANCHOR_BLOCK_RE = re.compile(
    r"===\s*\[CHUNK\s+#([^\s|\]]+)\s*\|\s*STATUS:\s*([A-Z_]+)\s*\|\s*START\]\s*===\r?\n"
    r"(.*?)"
    r"\r?\n===\s*\[CHUNK\s+#\1\s*\|\s*END\]\s*===",
    re.S,
)

# Heuristic patterns for filtering NSFW / high-density moaning chunks during exemplar pre-screening
_NSFW_MOAN_TOKEN_RE = re.compile(
    r"(?:あっ|あんっ|んっ|んぁ|はぁっ|ふぁっ|ひぁ|ひゃっ|やっ|だめっ|イク|いくっ|イッ|"
    r"ちんぽ|ちんちん|おまんこ|まんこ|射精|中出し|中に出|挿れ|濡れ|びちょ|とろとろ|奥まで|"
    r"気持ちい|腰を振|快感|絶頂|乳首|ペニス|ヴァギナ|フェラ|パイズリ|"
    r"娇喘|高潮|下体|插入|肉棒|射精|淫水|骚穴|嫩穴)",
    re.I,
)
_SHORT_GASP_LINE_RE = re.compile(
    r"^\s*[「『“]?\s*(?:[ああんはふひゃやっぅぇぉー…っ、。！？!?\s♡♥]{2,20})\s*[」』”]?\s*$"
)
_INLINE_SPEAKER_TAG_RE = re.compile(r"【([^】\n]{1,24})】")


def _normalize_chat_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base_url to a single /chat/completions endpoint."""
    cleaned = str(base_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.lower().endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _clean_external_output(text: str) -> str:
    """Strip reasoning <think>...</think> blocks and outer Markdown code fences from external API output."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", cleaned, flags=re.I | re.S)
    # Handle providers that omit opening <think> and only emit reasoning followed by </think>
    m_close = re.search(r"</think\s*>", cleaned, flags=re.I)
    if m_close:
        cleaned = cleaned[m_close.end():]
    cleaned = cleaned.strip()
    fence_match = re.match(
        r"^```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)\r?\n?```$",
        cleaned,
        flags=re.S,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Atomic Persistence Utilities (Red Line: tmp + flush + os.fsync + os.replace)
# ---------------------------------------------------------------------------

def atomic_write_text(path: Path | str, content: str, encoding: str = "utf-8") -> Path:
    """Atomically write text using tmp + flush + os.fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
    tmp_path = target.parent / tmp_name
    try:
        with open(tmp_path, "w", encoding=encoding, newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        last_err: Optional[Exception] = None
        for _ in range(5):
            try:
                os.replace(tmp_path, target)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.01)
        if last_err is not None:
            raise last_err
        return target
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(path: Path | str, data: Any) -> Path:
    """Atomically write JSON with UTF-8 encoding and readable indentation."""
    serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    return atomic_write_text(path, serialized, encoding="utf-8")


def read_json(path: Path | str, default: Any = None) -> Any:
    target = Path(path)
    if not target.exists():
        return default
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def enforce_payload_limit(
    payload: Dict[str, Any],
    limit_bytes: int = MAX_PAYLOAD_BYTES,
    overflow_dir: Optional[Path | str] = None,
    overflow_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Ensure JSON payload returned to MCP LLM stays <= limit_bytes (default 32 KB).

    If oversized, writes full payload atomically to disk and returns a compact pointer.
    """
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(encoded) <= limit_bytes:
        return payload

    if overflow_dir is None:
        overflow_dir = Path(__file__).resolve().parent / "PLUGIN_DATA" / "overflow"
    out_dir = Path(overflow_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = overflow_name or f"payload_{int(time.time())}_{uuid.uuid4().hex[:8]}.json"
    out_path = atomic_write_json(out_dir / fname, payload)
    return {
        "truncated": True,
        "reason": f"Payload size ({len(encoded)} bytes) exceeded {limit_bytes} bytes limit; written to disk.",
        "payload_path": str(out_path),
        "keys": list(payload.keys()),
    }


# ---------------------------------------------------------------------------
# Context-Complete Smart Chunker (Section 4)
# ---------------------------------------------------------------------------

def _update_quote_stack(line: str, stack: List[str]) -> None:
    """Update paired quote/bracket stack in-place for a single line."""
    for ch in line:
        if ch in OPEN_TO_CLOSE_QUOTES:
            stack.append(ch)
        elif ch in CLOSE_TO_OPEN_QUOTES:
            expected_open = CLOSE_TO_OPEN_QUOTES[ch]
            if stack and stack[-1] == expected_open:
                stack.pop()
            elif expected_open in stack:
                # Recover from nested unclosed delimiter (e.g. stray '(' inside '「...」')
                idx = len(stack) - 1
                while idx >= 0 and stack[idx] != expected_open:
                    idx -= 1
                del stack[idx:]


def _is_standalone_bracket_speaker(line: str) -> Optional[str]:
    m = _BRACKET_SPEAKER_RE.match(line)
    if not m:
        return None
    name = (m.group(1) or m.group(2) or m.group(3) or "").strip()
    return name or None


def _is_standalone_short_speaker(line: str, next_line: Optional[str]) -> Optional[str]:
    """Check if `line` is a standalone speaker header bound to `next_line`."""
    stripped = line.strip()
    if not stripped or next_line is None:
        return None
    next_stripped = next_line.lstrip()
    if not next_stripped:
        return None

    # Bracketed speaker like 【妃爱】 or [妃爱] followed by any non-empty, non-speaker line
    bracket_name = _is_standalone_bracket_speaker(line)
    if bracket_name and _is_standalone_bracket_speaker(next_line) is None:
        return bracket_name

    # Bare short speaker line followed immediately by dialogue opener 「 / 『 / （ / “
    if (
        1 <= len(stripped) <= 20
        and next_stripped[0] in DIALOGUE_OPENERS
        and stripped[0] not in DIALOGUE_OPENERS
        and not _SENTENCE_PUNCT_RE.search(stripped)
        and stripped[-1] not in ("」", "』", "”", "）", ")")
    ):
        return stripped

    return None


def extract_speaker_from_line(line: str, next_line: Optional[str] = None) -> Optional[str]:
    """Extract speaker name from a line using 0-Token regex rules."""
    # 1. Standalone speaker line
    standalone = _is_standalone_short_speaker(line, next_line)
    if standalone:
        return standalone

    # 2. Inline bracket speaker: 【角色】「台词」
    m_inline = _INLINE_BRACKET_SPEAKER_RE.match(line)
    if m_inline:
        name = (m_inline.group(1) or m_inline.group(2) or m_inline.group(3) or "").strip()
        if name:
            return name

    # 3. Colon speaker: 角色名：「台词」 or 角色名: 台词
    m_colon = _COLON_SPEAKER_RE.match(line)
    if m_colon:
        candidate = m_colon.group(1).strip()
        # Exclude URLs, timestamps, pure numbers, or markdown headings
        if (
            candidate
            and not candidate.isdigit()
            and candidate.lower() not in ("http", "https", "ftp", "file", "note", "status")
            and not candidate.startswith("#")
        ):
            return candidate

    return None


def parse_atomic_units(text: str, max_unclosed_lines: int = MAX_UNCLOSED_QUOTE_LINES) -> List[str]:
    """Parse text into atomic semantic units that never split speaker+dialogue or open quotes.

    Joining the returned units reproduces the normalized text losslessly.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized:
        return []

    lines = normalized.splitlines(keepends=True)
    units: List[str] = []
    n = len(lines)
    i = 0

    while i < n:
        line = lines[i]

        # Attach blank lines to the previous unit (or keep leading blank lines)
        if line.strip() == "":
            if units:
                units[-1] += line
            else:
                units.append(line)
            i += 1
            continue

        buf: List[str] = [line]
        stack: List[str] = []
        next_line = lines[i + 1] if i + 1 < n else None

        # 1. Speaker-dialogue strong binding
        if _is_standalone_short_speaker(line, next_line) is not None:
            i += 1
            buf.append(lines[i])
            _update_quote_stack(lines[i], stack)
        else:
            _update_quote_stack(line, stack)

        # 2. Quote / bracket stack closure check with safety cap
        cont_lines = 0
        while stack and (i + 1) < n and cont_lines < max_unclosed_lines:
            i += 1
            cont_lines += 1
            buf.append(lines[i])
            _update_quote_stack(lines[i], stack)

        units.append("".join(buf))
        i += 1

    return units


def _split_oversized_unit(unit: str, max_chars: int) -> List[str]:
    """Fallback split for a single malformed unit exceeding max_chars at sentence boundaries."""
    if len(unit) <= max_chars:
        return [unit]

    # Prefer closing quote+punct, then sentence-ending punct, then newline
    boundary_patterns = [
        re.compile(r"(?:。」|！」|？」|。』|！』|？』|。”|！”|？”)"),
        re.compile(r"[。！？\n]"),
        re.compile(r"[.!?;；]"),
    ]

    pieces: List[str] = []
    start = 0
    total = len(unit)

    while start < total:
        if total - start <= max_chars:
            pieces.append(unit[start:])
            break

        window_end = start + max_chars
        window = unit[start:window_end]
        split_at = -1

        for pat in boundary_patterns:
            matches = list(pat.finditer(window))
            if matches:
                # Prefer the latest boundary that is at least 30% into the window
                min_pos = int(max_chars * 0.3)
                chosen = None
                for m in reversed(matches):
                    if m.end() >= min_pos:
                        chosen = m.end()
                        break
                if chosen is None:
                    chosen = matches[-1].end()
                split_at = start + chosen
                break

        if split_at <= start:
            split_at = window_end

        pieces.append(unit[start:split_at])
        start = split_at

    return pieces


def compute_dialogue_density(text: str) -> float:
    """Compute ratio [0.0, 1.0] of dialogue characters to total non-whitespace characters."""
    lines = text.splitlines()
    total_chars = 0
    dialogue_chars = 0
    in_quote = False
    stack: List[str] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        line_len = len(stripped)
        total_chars += line_len

        next_line = lines[idx + 1] if idx + 1 < len(lines) else None
        is_dialogue_line = (
            in_quote
            or any(q in stripped for q in ("「", "」", "『", "』", "“", "”"))
            or extract_speaker_from_line(line, next_line) is not None
        )
        if is_dialogue_line:
            dialogue_chars += line_len

        _update_quote_stack(stripped, stack)
        in_quote = bool(stack)

    if total_chars == 0:
        return 0.0
    return round(min(1.0, dialogue_chars / total_chars), 4)


def extract_speakers_with_counts(text: str) -> Dict[str, int]:
    """Extract speaker frequency map across text, sorted descending by count."""
    lines = text.splitlines()
    counts: Dict[str, int] = {}
    n = len(lines)
    for i, line in enumerate(lines):
        next_line = lines[i + 1] if i + 1 < n else None
        speaker = extract_speaker_from_line(line, next_line)
        if speaker:
            counts[speaker] = counts.get(speaker, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def chunk_text(
    text: str,
    target_chars: int = DEFAULT_TARGET_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
    chunks_per_volume: int = DEFAULT_CHUNKS_PER_VOLUME,
) -> List[Dict[str, Any]]:
    """Chunk text along atomic semantic unit boundaries with volume assignment."""
    if max_chars < target_chars:
        max_chars = target_chars

    raw_units = parse_atomic_units(text)
    units: List[str] = []
    for u in raw_units:
        if len(u) > max_chars:
            units.extend(_split_oversized_unit(u, max_chars))
        else:
            units.append(u)

    grouped: List[str] = []
    cur_parts: List[str] = []
    cur_len = 0
    tolerance_floor = int(target_chars * 0.7)

    for u in units:
        u_len = len(u)
        if not cur_parts:
            cur_parts.append(u)
            cur_len = u_len
            continue

        if cur_len + u_len <= target_chars:
            cur_parts.append(u)
            cur_len += u_len
        elif cur_len < tolerance_floor and (cur_len + u_len) <= max_chars:
            # Tolerance merge then seal
            cur_parts.append(u)
            grouped.append("".join(cur_parts))
            cur_parts = []
            cur_len = 0
        else:
            grouped.append("".join(cur_parts))
            cur_parts = [u]
            cur_len = u_len

    if cur_parts:
        grouped.append("".join(cur_parts))

    chunks: List[Dict[str, Any]] = []
    char_offset = 0
    for idx, content in enumerate(grouped):
        speaker_counts = extract_speakers_with_counts(content)
        chunks.append(
            {
                "chunk_id": str(idx),
                "index": idx,
                "volume_index": idx // max(1, chunks_per_volume),
                "char_start": char_offset,
                "char_end": char_offset + len(content),
                "char_count": len(content),
                "dialogue_density": compute_dialogue_density(content),
                "speakers": list(speaker_counts.keys()),
                "source_text": content,
            }
        )
        char_offset += len(content)

    return chunks


def split_text_in_half(
    text: str,
    min_chars: int = DEFAULT_MIN_HALF_SPLIT_CHARS,
) -> Tuple[str, str]:
    """Split a chunk's text into two halves along atomic unit boundaries (each >= min_chars)."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    total = len(normalized)
    if total < min_chars * 2:
        raise ValueError(
            f"Chunk length ({total}) is too small to split into two halves of >= {min_chars} chars."
        )

    units = parse_atomic_units(normalized)
    if len(units) >= 2:
        best_idx = -1
        best_diff = total + 1
        left_len = 0
        for idx in range(len(units) - 1):
            left_len += len(units[idx])
            right_len = total - left_len
            if left_len >= min_chars and right_len >= min_chars:
                diff = abs(left_len - right_len)
                if diff < best_diff:
                    best_diff = diff
                    best_idx = idx
        if best_idx != -1:
            return "".join(units[: best_idx + 1]), "".join(units[best_idx + 1 :])

    # Fallback: single giant unit -> split near midpoint at sentence boundary
    mid = total // 2
    search_start = min_chars
    search_end = total - min_chars
    window = normalized[search_start:search_end]
    for pat in (re.compile(r"(?:。」|！」|？」)"), re.compile(r"[。！？\n]")):
        matches = list(pat.finditer(window))
        if matches:
            best_m = min(matches, key=lambda m: abs((search_start + m.end()) - mid))
            cut = search_start + best_m.end()
            return normalized[:cut], normalized[cut:]

    return normalized[:mid], normalized[mid:]


# ---------------------------------------------------------------------------
# Multi-Format Glossary Importer & Per-Chunk Matcher (Section 3.2)
# ---------------------------------------------------------------------------

def _normalize_glossary_entry(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    src = str(entry.get("src", "")).strip()
    dst = str(entry.get("dst", "")).strip()
    if not src:
        return None
    info = str(entry.get("info") or entry.get("note") or "").strip()
    regex = bool(entry.get("regex", False))
    case_sensitive = bool(entry.get("case_sensitive", False))
    return {
        "src": src,
        "dst": dst,
        "info": info,
        "regex": regex,
        "case_sensitive": case_sensitive,
    }


def parse_glossary(raw_content: str, format_hint: str = "auto") -> List[Dict[str, Any]]:
    """Parse LinguaGacha 5-field JSON, simplified JSON/dict, or GalTransl TSV/TXT."""
    text = (raw_content or "").strip()
    if not text:
        return []

    hint = (format_hint or "auto").lower().strip()
    parsed_entries: List[Dict[str, Any]] = []

    def _try_json() -> Optional[List[Dict[str, Any]]]:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None

        out: List[Dict[str, Any]] = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    norm = _normalize_glossary_entry(item)
                    if norm:
                        out.append(norm)
            return out
        if isinstance(data, dict):
            # Support wrapper {"glossary": [...]} as well as flat {"src": "dst"}
            if "glossary" in data and isinstance(data["glossary"], list):
                for item in data["glossary"]:
                    if isinstance(item, dict):
                        norm = _normalize_glossary_entry(item)
                        if norm:
                            out.append(norm)
                return out
            for k, v in data.items():
                if isinstance(v, dict):
                    item = {"src": k, **v}
                    norm = _normalize_glossary_entry(item)
                else:
                    norm = _normalize_glossary_entry({"src": k, "dst": str(v), "info": ""})
                if norm:
                    out.append(norm)
            return out
        return None

    def _parse_tsv() -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            cols = raw_line.split("\t")
            if len(cols) < 2:
                continue
            src = cols[0].strip()
            dst = cols[1].strip()
            info = cols[2].strip() if len(cols) >= 3 else ""
            if src:
                out.append(
                    {
                        "src": src,
                        "dst": dst,
                        "info": info,
                        "regex": False,
                        "case_sensitive": False,
                    }
                )
        return out

    if hint in ("json", "linguagacha"):
        res = _try_json()
        if res is None:
            raise ValueError("Invalid JSON glossary content.")
        parsed_entries = res
    elif hint in ("tsv", "galtransl", "txt"):
        parsed_entries = _parse_tsv()
    else:
        res = _try_json()
        parsed_entries = res if res is not None else _parse_tsv()

    # Deduplicate within imported batch (last write wins)
    dedup: Dict[Tuple[str, bool, bool], Dict[str, Any]] = {}
    for entry in parsed_entries:
        key = (entry["src"], entry["regex"], entry["case_sensitive"])
        dedup[key] = entry
    return list(dedup.values())


def merge_glossary(
    existing: List[Dict[str, Any]],
    incoming: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Merge incoming normalized glossary entries into existing list.

    Returns (merged_list, added_count, updated_count).
    """
    index: Dict[Tuple[str, bool, bool], int] = {}
    merged: List[Dict[str, Any]] = []
    for item in existing:
        norm = _normalize_glossary_entry(item)
        if not norm:
            continue
        key = (norm["src"], norm["regex"], norm["case_sensitive"])
        if key not in index:
            index[key] = len(merged)
            merged.append(norm)

    added = 0
    updated = 0
    for item in incoming:
        norm = _normalize_glossary_entry(item)
        if not norm:
            continue
        key = (norm["src"], norm["regex"], norm["case_sensitive"])
        if key in index:
            prev = merged[index[key]]
            if prev != norm:
                merged[index[key]] = norm
                updated += 1
        else:
            index[key] = len(merged)
            merged.append(norm)
            added += 1

    return merged, added, updated


def merge_layered_glossary(
    global_entries: List[Dict[str, Any]],
    work_entries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge global and work glossaries with strict src-level work precedence.

    - Global entries are normalized and merged in order (later entries overwrite earlier ones).
    - Work entries are normalized and merged in order.
    - Any global entry whose `src` appears in `work_entries` (regardless of
      `regex` or `case_sensitive` flags) is dropped so conflicting translations
      never coexist.
    """
    norm_global, _, _ = merge_glossary([], list(global_entries or []))
    norm_work, _, _ = merge_glossary([], list(work_entries or []))
    work_srcs = {entry["src"] for entry in norm_work}
    filtered_global = [entry for entry in norm_global if entry["src"] not in work_srcs]
    return filtered_global + norm_work


def match_glossary_for_chunk(text: str, glossary: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter glossary to only entries matched in `text`, honoring regex and case_sensitive."""
    if not text or not glossary:
        return []

    lower_text: Optional[str] = None
    matched: List[Dict[str, Any]] = []

    for entry in glossary:
        src = entry.get("src", "")
        if not src:
            continue
        is_regex = bool(entry.get("regex", False))
        case_sensitive = bool(entry.get("case_sensitive", False))

        hit = False
        if is_regex:
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                hit = re.search(src, text, flags) is not None
            except re.error:
                hit = False
        else:
            if case_sensitive:
                hit = src in text
            else:
                if lower_text is None:
                    lower_text = text.lower()
                hit = src.lower() in lower_text

        if hit:
            matched.append(entry)

    return matched


# ---------------------------------------------------------------------------
# Quality & Refusal Evaluation
# ---------------------------------------------------------------------------

def evaluate_translation(source_text: str, translated_text: str) -> Dict[str, Any]:
    """Evaluate translated chunk for refusal or abnormal length ratio.

    Returns dict with keys: status ('done' | 'refused' | 'suspect'), len_ratio, reason.
    """
    src_clean = (source_text or "").strip()
    dst_clean = (translated_text or "").strip()

    if not dst_clean:
        return {
            "status": "refused",
            "len_ratio": 0.0,
            "reason": "Empty translation output.",
        }

    len_ratio = round(len(dst_clean) / max(1, len(src_clean)), 4)

    # Check refusal patterns:
    # Avoid false positives on long in-character dialogue unless refusal appears near start
    # outside quotation marks or output is abnormally short.
    head_snippet = dst_clean[:300]
    starts_with_quote = dst_clean.startswith(("「", "『", "“", "【", "["))
    for pat in _REFUSAL_PATTERNS:
        if pat.search(head_snippet):
            if (not starts_with_quote) or len_ratio < 0.45:
                return {
                    "status": "refused",
                    "len_ratio": len_ratio,
                    "reason": f"Detected refusal pattern: {pat.pattern}",
                }

    if len_ratio < 0.45:
        return {
            "status": "suspect",
            "len_ratio": len_ratio,
            "reason": f"Length ratio too low ({len_ratio:.2f} < 0.45); possible omission or truncation.",
        }
    if len_ratio > 1.8:
        return {
            "status": "suspect",
            "len_ratio": len_ratio,
            "reason": f"Length ratio too high ({len_ratio:.2f} > 1.80); possible hallucination or duplicate output.",
        }

    return {
        "status": "done",
        "len_ratio": len_ratio,
        "reason": "",
    }


# ---------------------------------------------------------------------------
# HTTP Helper (Proxy-safe for localhost)
# ---------------------------------------------------------------------------

def _open_url(req: urllib.request.Request, timeout: float):
    """Open URL with urllib, bypassing system proxy for localhost/127.0.0.1."""
    parsed = urllib.parse.urlparse(req.full_url)
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


# ---------------------------------------------------------------------------
# Main Engine Class
# ---------------------------------------------------------------------------

class TranslatorEngine:
    """Stateful local engine managing projects, rules, checkpoints, exports, and external APIs."""

    def __init__(self, data_dir: Optional[Path | str] = None) -> None:
        if data_dir is None:
            data_dir = Path(__file__).resolve().parent / "PLUGIN_DATA"
        self.data_dir = Path(data_dir)
        self.jobs_dir = self.data_dir / "jobs"
        self.projects_dir = self.data_dir / "projects"
        self.config_path = self.data_dir / "config.json"
        self.style_guides_path = self.data_dir / "style_guides.json"
        self.launch_preset_path = self.data_dir / "launch_preset.json"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._tls = threading.local()
        self._bg_tasks: Dict[str, Dict[str, Any]] = {}
        self._bg_threads: Dict[str, threading.Thread] = {}
        self._bg_cancel_events: Dict[str, threading.Event] = {}
        self._agent_activity: Dict[str, Dict[str, Any]] = {}
        self._retry_base_delay: float = 1.0

        if not self.config_path.exists():
            atomic_write_json(self.config_path, DEFAULT_CONFIG)
        if not self.style_guides_path.exists():
            atomic_write_json(self.style_guides_path, {"style_guides": []})
        if not self.launch_preset_path.exists():
            atomic_write_json(self.launch_preset_path, dict(DEFAULT_LAUNCH_PRESET))

    # --- Directory helpers ---

    def _job_dir(self, project_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-.]", "_", project_id).strip("._")
        if not safe_id:
            raise ValueError("Invalid project_id.")
        return self.jobs_dir / safe_id

    def _paths(self, project_id: str) -> Dict[str, Path]:
        d = self._job_dir(project_id)
        return {
            "dir": d,
            "style_guide": d / "style_guide.md",
            "rules": d / "rules.json",
            "chunks": d / "chunks.json",
            "checkpoint": d / "checkpoint.json",
            "pilot_preview": d / "pilot_preview.md",
            "exemplar_preview": d / "exemplar_preview.txt",
            "discovered_terms": d / "discovered_terms.txt",
        }

    def _work_dir(self, work_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-.]", "_", str(work_id or "")).strip("._")
        if not safe_id:
            raise ValueError("Invalid work project_id.")
        return self.projects_dir / safe_id

    def _work_paths(self, work_id: str) -> Dict[str, Path]:
        d = self._work_dir(work_id)
        return {
            "dir": d,
            "meta": d / "meta.json",
            "style_guide": d / "style_guide.md",
            "glossary": d / "glossary.json",
        }

    # --- Config & External API Profile CRUD ---

    def load_config(self) -> Dict[str, Any]:
        with self._lock:
            cfg = read_json(self.config_path)
            if not isinstance(cfg, dict):
                cfg = json.loads(json.dumps(DEFAULT_CONFIG))
                atomic_write_json(self.config_path, cfg)
            return cfg

    @staticmethod
    def _normalize_api_roles(
        raw_roles: Any,
        default_when_missing: Tuple[str, ...] = ("main", "lead"),
    ) -> List[str]:
        if raw_roles is None:
            return list(default_when_missing)
        if isinstance(raw_roles, str):
            raw_iter: Iterable[Any] = [raw_roles]
        elif isinstance(raw_roles, (list, tuple, set)):
            raw_iter = raw_roles
        else:
            return list(default_when_missing)
        seen = {str(r or "").strip().lower() for r in raw_iter}
        return [r for r in ("main", "lead") if r in seen]

    def get_api_configs(self) -> List[Dict[str, Any]]:
        cfg = self.load_config()
        out: List[Dict[str, Any]] = []
        for item in cfg.get("external_apis", []):
            if not isinstance(item, dict):
                continue
            re_val = str(item.get("reasoning_effort") or "").strip().lower()
            if re_val not in ("", "none", "low", "medium", "high"):
                re_val = ""
            enabled = bool(item.get("enabled", True))
            roles = self._normalize_api_roles(item.get("roles"), default_when_missing=("main", "lead"))
            out.append({**item, "reasoning_effort": re_val, "enabled": enabled, "roles": roles})
        return out

    def save_api_config(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            cfg = self.load_config()
            apis: List[Dict[str, Any]] = list(cfg.get("external_apis", []))
            pid = str(profile.get("id") or "").strip() or f"api_{uuid.uuid4().hex[:8]}"
            existing_item = next((item for item in apis if isinstance(item, dict) and item.get("id") == pid), None)
            re_val = str(profile.get("reasoning_effort") or "").strip().lower()
            if re_val not in ("", "none", "low", "medium", "high"):
                re_val = ""
            if "enabled" in profile:
                enabled = bool(profile.get("enabled"))
            elif isinstance(existing_item, dict):
                enabled = bool(existing_item.get("enabled", True))
            else:
                enabled = True
            if "roles" in profile:
                roles = self._normalize_api_roles(profile.get("roles"), default_when_missing=())
            elif isinstance(existing_item, dict):
                roles = self._normalize_api_roles(existing_item.get("roles"), default_when_missing=("main", "lead"))
            else:
                roles = ["main"]
            is_default = bool(profile.get("is_default", False))
            if not enabled or "main" not in roles:
                is_default = False
            normalized = {
                "id": pid,
                "name": str(profile.get("name") or pid).strip(),
                "protocol": str(profile.get("protocol") or "openai_compatible").strip(),
                "base_url": str(profile.get("base_url") or "").strip().rstrip("/"),
                "model": str(profile.get("model") or "").strip(),
                "api_key": str(profile.get("api_key") or ""),
                "timeout_sec": int(profile.get("timeout_sec", int(DEFAULT_EXTERNAL_TIMEOUT_SEC))),
                "temperature": float(profile.get("temperature", 0.3)),
                "reasoning_effort": re_val,
                "enabled": enabled,
                "roles": roles,
                "is_default": is_default,
            }

            if normalized["is_default"]:
                for item in apis:
                    item["is_default"] = False

            replaced = False
            for idx, item in enumerate(apis):
                if item.get("id") == pid:
                    apis[idx] = normalized
                    replaced = True
                    break
            if not replaced:
                apis.append(normalized)

            # Ensure at least one enabled main profile is default when available
            def _is_enabled_main(it: Dict[str, Any]) -> bool:
                it_en = bool(it.get("enabled", True))
                it_roles = self._normalize_api_roles(it.get("roles"), default_when_missing=("main", "lead"))
                return it_en and ("main" in it_roles)

            if apis and not any(item.get("is_default") and _is_enabled_main(item) for item in apis):
                for item in apis:
                    item["is_default"] = False
                first_main = next((item for item in apis if _is_enabled_main(item)), None)
                if first_main is not None:
                    first_main["is_default"] = True

            cfg["external_apis"] = apis
            atomic_write_json(self.config_path, cfg)
            return normalized

    def delete_api_config(self, profile_id: str) -> Dict[str, Any]:
        with self._lock:
            cfg = self.load_config()
            apis: List[Dict[str, Any]] = list(cfg.get("external_apis", []))
            new_apis = [a for a in apis if a.get("id") != profile_id]
            deleted = len(new_apis) != len(apis)
            if new_apis and not any(a.get("is_default") for a in new_apis):
                first_main = next(
                    (
                        a
                        for a in new_apis
                        if bool(a.get("enabled", True))
                        and "main" in self._normalize_api_roles(a.get("roles"), default_when_missing=("main", "lead"))
                    ),
                    None,
                )
                if first_main is not None:
                    first_main["is_default"] = True
            cfg["external_apis"] = new_apis
            atomic_write_json(self.config_path, cfg)
            return {"deleted": deleted, "profile_id": profile_id, "remaining": len(new_apis)}

    def _find_api_profile(self, profile_id: Optional[str] = None) -> Dict[str, Any]:
        apis = self.get_api_configs()
        if not apis:
            raise ValueError("No external API profiles configured.")
        if profile_id:
            for item in apis:
                if item.get("id") == profile_id:
                    return item
            raise ValueError(f"External API profile not found: {profile_id}")
        for item in apis:
            if item.get("is_default") and item.get("enabled", True) and "main" in (item.get("roles") or []):
                return item
        for item in apis:
            if item.get("enabled", True) and "main" in (item.get("roles") or []):
                return item
        for item in apis:
            if item.get("enabled", True):
                return item
        return apis[0]

    # --- Global Style Guide Library CRUD ---

    def _load_style_guides_doc(self) -> Dict[str, Any]:
        with self._lock:
            doc = read_json(self.style_guides_path)
            if not isinstance(doc, dict) or not isinstance(doc.get("style_guides"), list):
                doc = {"style_guides": []}
                atomic_write_json(self.style_guides_path, doc)
            return doc

    def list_style_guides(self, include_content: bool = False) -> List[Dict[str, Any]]:
        """List global style guide presets. Omit content and glossary by default for lightweight listing."""
        doc = self._load_style_guides_doc()
        result: List[Dict[str, Any]] = []
        for item in doc.get("style_guides", []):
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "")
            raw_glossary = item.get("glossary")
            norm_glossary, _, _ = merge_glossary(
                [], raw_glossary if isinstance(raw_glossary, list) else []
            )
            entry: Dict[str, Any] = {
                "id": str(item.get("id") or ""),
                "name": str(item.get("name") or ""),
                "summary": str(item.get("summary") or ""),
                "is_default": bool(item.get("is_default", False)),
                "updated_at": int(item.get("updated_at") or 0),
                "chars": len(content),
                "glossary_count": len(norm_glossary),
            }
            if include_content:
                entry["content"] = content
                entry["glossary"] = norm_glossary
            result.append(entry)
        return result

    def get_style_guide(self, guide_id: str) -> Dict[str, Any]:
        gid = str(guide_id or "").strip()
        for item in self.list_style_guides(include_content=True):
            if item["id"] == gid:
                return item
        raise ValueError(f"Global style guide not found: {gid}")

    def save_global_style_guide(self, guide: Dict[str, Any]) -> Dict[str, Any]:
        """Create or update a global style guide preset atomically."""
        with self._lock:
            doc = self._load_style_guides_doc()
            guides: List[Dict[str, Any]] = list(doc.get("style_guides", []))
            gid = str(guide.get("id") or "").strip() or f"sg_{uuid.uuid4().hex[:8]}"
            content = str(guide.get("content") or "")
            name = str(guide.get("name") or "").strip() or gid
            summary = str(guide.get("summary") or "").strip()
            if not summary and content.strip():
                first_line = next((ln.strip().lstrip("#").strip() for ln in content.splitlines() if ln.strip()), "")
                summary = first_line[:80]
            is_default = bool(guide.get("is_default", False))

            existing_item = next((item for item in guides if item.get("id") == gid), None)
            if "glossary" in guide:
                raw_glossary = guide.get("glossary")
                norm_glossary, _, _ = merge_glossary(
                    [], raw_glossary if isinstance(raw_glossary, list) else []
                )
            elif existing_item is not None and isinstance(existing_item.get("glossary"), list):
                norm_glossary, _, _ = merge_glossary([], existing_item.get("glossary") or [])
            else:
                norm_glossary = []

            normalized = {
                "id": gid,
                "name": name,
                "summary": summary,
                "content": content,
                "glossary": norm_glossary,
                "is_default": is_default,
                "updated_at": int(time.time()),
            }

            if is_default:
                for item in guides:
                    item["is_default"] = False

            replaced = False
            for idx, item in enumerate(guides):
                if item.get("id") == gid:
                    guides[idx] = normalized
                    replaced = True
                    break
            if not replaced:
                guides.append(normalized)

            doc["style_guides"] = guides
            atomic_write_json(self.style_guides_path, doc)
            return {
                **normalized,
                "chars": len(content),
                "glossary_count": len(norm_glossary),
            }

    def delete_global_style_guide(self, guide_id: str) -> Dict[str, Any]:
        """Delete a global style guide preset by ID atomically."""
        gid = str(guide_id or "").strip()
        with self._lock:
            doc = self._load_style_guides_doc()
            guides: List[Dict[str, Any]] = list(doc.get("style_guides", []))
            new_guides = [g for g in guides if g.get("id") != gid]
            deleted = len(new_guides) != len(guides)
            doc["style_guides"] = new_guides
            atomic_write_json(self.style_guides_path, doc)
            if deleted:
                preset = self.get_launch_preset()
                if gid in preset.get("global_guide_ids", []):
                    preset["global_guide_ids"] = [x for x in preset["global_guide_ids"] if x != gid]
                    self.save_launch_preset(preset)
            return {"deleted": deleted, "guide_id": gid, "remaining": len(new_guides)}

    def set_default_style_guide(self, guide_id: str) -> Dict[str, Any]:
        """Mark one global style guide preset as default (clearing others)."""
        gid = str(guide_id or "").strip()
        with self._lock:
            doc = self._load_style_guides_doc()
            guides: List[Dict[str, Any]] = list(doc.get("style_guides", []))
            target_item: Optional[Dict[str, Any]] = None
            for item in guides:
                if item.get("id") == gid:
                    item["is_default"] = True
                    target_item = item
                else:
                    item["is_default"] = False
            if target_item is None:
                raise ValueError(f"Global style guide not found: {gid}")
            doc["style_guides"] = guides
            atomic_write_json(self.style_guides_path, doc)
            return {**target_item, "chars": len(str(target_item.get("content") or ""))}

    def apply_style_guides(
        self,
        project_id: str,
        style_guide_ids: List[str],
    ) -> Dict[str, Any]:
        """Concatenate one or more global style guides and lock them into project style_guide.md."""
        ids = [str(gid).strip() for gid in (style_guide_ids or []) if str(gid).strip()]
        if not ids:
            raise ValueError("style_guide_ids must be a non-empty list.")
        with self._lock:
            all_guides = {g["id"]: g for g in self.list_style_guides(include_content=True)}
            selected: List[Dict[str, Any]] = []
            missing = [gid for gid in ids if gid not in all_guides]
            if missing:
                raise ValueError(f"Global style guide(s) not found: {', '.join(missing)}")
            for gid in ids:
                selected.append(all_guides[gid])

            if len(selected) == 1:
                combined = selected[0]["content"]
            else:
                parts = []
                for g in selected:
                    parts.append(f"<!-- style_guide: {g['name']} ({g['id']}) -->\n\n{g['content']}")
                combined = "\n\n---\n\n".join(parts)

            saved = self.save_style_guide(project_id, combined, source="user_provided")
            p = self._paths(project_id)
            rules = read_json(p["rules"], default={})
            if isinstance(rules, dict):
                rules["applied_style_guide_ids"] = ids
                global_glossary_raw: List[Dict[str, Any]] = []
                for g in selected:
                    if isinstance(g.get("glossary"), list):
                        global_glossary_raw.extend(g["glossary"])
                if global_glossary_raw:
                    combined_global, _, _ = merge_glossary([], global_glossary_raw)
                    chunks_doc = read_json(p["chunks"], default={})
                    chunk_list = chunks_doc.get("chunks", []) if isinstance(chunks_doc, dict) else []
                    if chunk_list:
                        full_text = "\n".join(
                            str(c.get("source_text") or "")
                            for c in chunk_list
                            if isinstance(c, dict)
                        )
                        filtered_global = match_glossary_for_chunk(full_text, combined_global)
                    else:
                        filtered_global = combined_global
                    rules["glossary"] = merge_layered_glossary(
                        filtered_global,
                        list(rules.get("glossary") or []),
                    )
                atomic_write_json(p["rules"], rules)

            return {
                **saved,
                "applied_style_guide_ids": ids,
                "applied_names": [g["name"] for g in selected],
                "glossary_count": len(rules.get("glossary") or []) if isinstance(rules, dict) else 0,
            }

    def save_project_guide_as_global(
        self,
        project_id: str,
        name: str,
        summary: str = "",
        guide_id: Optional[str] = None,
        is_default: bool = False,
    ) -> Dict[str, Any]:
        """Save a project's current style_guide.md as a reusable global preset."""
        p = self._paths(project_id)
        if not p["style_guide"].exists():
            raise FileNotFoundError(f"Project style_guide.md not found for project: {project_id}")
        content = p["style_guide"].read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError(f"Project style_guide.md is empty for project: {project_id}")
        return self.save_global_style_guide(
            {
                "id": guide_id or "",
                "name": name,
                "summary": summary,
                "content": content,
                "is_default": is_default,
            }
        )

    # --- Work-Level Project Library (projects/<project_id>/) ---

    def list_work_projects(self) -> List[Dict[str, Any]]:
        """List all work-level projects by reading ONLY meta.json (lightweight)."""
        items: List[Dict[str, Any]] = []
        if not self.projects_dir.exists():
            return items
        for child in sorted(self.projects_dir.iterdir()):
            if not child.is_dir():
                continue
            meta_path = child / "meta.json"
            if not meta_path.exists():
                continue
            try:
                meta = read_json(meta_path)
                if not isinstance(meta, dict):
                    continue
                items.append(
                    {
                        "id": str(meta.get("id") or child.name),
                        "name": str(meta.get("name") or child.name),
                        "summary": str(meta.get("summary") or ""),
                        "glossary_count": int(meta.get("glossary_count") or 0),
                        "updated_at": int(meta.get("updated_at") or 0),
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda x: (-x["updated_at"], x["id"]))
        return items

    def get_work_project(self, work_id: str) -> Dict[str, Any]:
        """Load full work project detail (meta.json + style_guide.md + glossary.json) on demand."""
        p = self._work_paths(work_id)
        if not p["meta"].exists():
            raise FileNotFoundError(f"Work project not found: {work_id}")
        meta = read_json(p["meta"], default={})
        style_guide_md = p["style_guide"].read_text(encoding="utf-8") if p["style_guide"].exists() else ""
        glossary = read_json(p["glossary"], default=[])
        if not isinstance(glossary, list):
            glossary = []
        return {
            "id": str(meta.get("id") or p["dir"].name),
            "name": str(meta.get("name") or p["dir"].name),
            "summary": str(meta.get("summary") or ""),
            "glossary_count": len(glossary),
            "updated_at": int(meta.get("updated_at") or 0),
            "style_guide_md": style_guide_md,
            "glossary": glossary,
        }

    def save_work_project(self, project: Dict[str, Any]) -> Dict[str, Any]:
        """Create or update a work-level project archive atomically."""
        with self._lock:
            raw_id = str(project.get("id") or "").strip()
            wid = re.sub(r"[^a-zA-Z0-9_\-.]", "_", raw_id).strip("._") if raw_id else f"proj_{uuid.uuid4().hex[:8]}"
            p = self._work_paths(wid)
            p["dir"].mkdir(parents=True, exist_ok=True)

            existing_meta = read_json(p["meta"], default={}) if p["meta"].exists() else {}
            existing_guide = p["style_guide"].read_text(encoding="utf-8") if p["style_guide"].exists() else ""
            existing_glossary = read_json(p["glossary"], default=[]) if p["glossary"].exists() else []
            if not isinstance(existing_glossary, list):
                existing_glossary = []

            name = str(project.get("name") if "name" in project else existing_meta.get("name") or wid).strip() or wid
            if "style_guide_md" in project:
                style_guide_md = str(project.get("style_guide_md") or "")
            else:
                style_guide_md = existing_guide

            if "summary" in project:
                summary = str(project.get("summary") or "").strip()
            else:
                summary = str(existing_meta.get("summary") or "").strip()
            if not summary and style_guide_md.strip():
                first_line = next((ln.strip().lstrip("#").strip() for ln in style_guide_md.splitlines() if ln.strip()), "")
                summary = first_line[:80]

            if "glossary" in project and isinstance(project["glossary"], list):
                glossary, _, _ = merge_glossary([], project["glossary"])
            else:
                glossary = existing_glossary

            now = int(time.time())
            meta = {
                "id": wid,
                "name": name,
                "summary": summary,
                "glossary_count": len(glossary),
                "updated_at": now,
            }
            atomic_write_text(p["style_guide"], style_guide_md)
            atomic_write_json(p["glossary"], glossary)
            atomic_write_json(p["meta"], meta)
            return {
                **meta,
                "style_guide_md": style_guide_md,
                "glossary": glossary,
            }

    def delete_work_project(self, work_id: str) -> Dict[str, Any]:
        """Delete a work project directory and clear dangling launch preset reference."""
        with self._lock:
            p = self._work_paths(work_id)
            deleted = False
            if p["dir"].exists():
                shutil.rmtree(p["dir"])
                deleted = True
            if deleted:
                preset = self.get_launch_preset()
                if preset.get("project_id") == p["dir"].name or preset.get("project_id") == work_id:
                    preset["project_id"] = ""
                    self.save_launch_preset(preset)
            remaining = len(self.list_work_projects())
            return {"deleted": deleted, "project_id": work_id, "remaining": remaining}

    def import_work_glossary(
        self,
        work_id: str,
        raw_content: str,
        format_hint: str = "auto",
    ) -> Dict[str, Any]:
        """Import multi-format glossary into projects/<work_id>/glossary.json."""
        with self._lock:
            p = self._work_paths(work_id)
            if not p["meta"].exists():
                raise FileNotFoundError(f"Work project not found: {work_id}")
            incoming = parse_glossary(raw_content, format_hint=format_hint)
            existing = read_json(p["glossary"], default=[])
            if not isinstance(existing, list):
                existing = []
            merged, added, updated = merge_glossary(existing, incoming)
            atomic_write_json(p["glossary"], merged)
            meta = read_json(p["meta"], default={"id": work_id, "name": work_id, "summary": ""})
            meta["glossary_count"] = len(merged)
            meta["updated_at"] = int(time.time())
            atomic_write_json(p["meta"], meta)
            return {
                "project_id": work_id,
                "parsed": len(incoming),
                "added": added,
                "updated": updated,
                "total": len(merged),
                "glossary": merged,
            }

    def save_work_glossary(
        self,
        work_id: str,
        glossary: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Replace/save projects/<work_id>/glossary.json atomically and refresh meta.json."""
        with self._lock:
            p = self._work_paths(work_id)
            if not p["meta"].exists():
                raise FileNotFoundError(f"Work project not found: {work_id}")
            normalized, _, _ = merge_glossary([], glossary or [])
            atomic_write_json(p["glossary"], normalized)
            meta = read_json(p["meta"], default={"id": work_id, "name": work_id, "summary": ""})
            meta["glossary_count"] = len(normalized)
            meta["updated_at"] = int(time.time())
            atomic_write_json(p["meta"], meta)
            return {
                "project_id": work_id,
                "total": len(normalized),
                "glossary": normalized,
            }

    # --- Launch Preset Draft (launch_preset.json) ---

    def get_launch_preset(self) -> Dict[str, Any]:
        """Read launch_preset.json with strict default normalization."""
        with self._lock:
            doc = read_json(self.launch_preset_path)
            if not isinstance(doc, dict):
                doc = dict(DEFAULT_LAUNCH_PRESET)
                atomic_write_json(self.launch_preset_path, doc)
            raw_ids = doc.get("global_guide_ids")
            guide_ids = [str(x).strip() for x in raw_ids if str(x).strip()] if isinstance(raw_ids, list) else []
            return {
                "global_guide_ids": guide_ids,
                "project_id": str(doc.get("project_id") or "").strip(),
                "supplementary_guide": str(doc.get("supplementary_guide") or ""),
                "source_path": normalize_source_path(doc.get("source_path") or ""),
                "auto_extract": bool(doc.get("auto_extract", False)),
                "pilot_mode": _normalize_pilot_mode(doc.get("pilot_mode")),
                "updated_at": int(doc.get("updated_at") or 0),
            }

    def has_active_launch_preset(self, preset: Optional[Dict[str, Any]] = None) -> bool:
        p = preset if preset is not None else self.get_launch_preset()
        return bool(
            p.get("global_guide_ids")
            or p.get("project_id")
            or str(p.get("supplementary_guide") or "").strip()
            or normalize_source_path(p.get("source_path") or "")
        )

    def inspect_source_path(self, raw_path: Any) -> Dict[str, Any]:
        """Inspect normalized local file path metadata without reading file contents."""
        return inspect_source_path(raw_path)

    def save_launch_preset(self, preset: Dict[str, Any]) -> Dict[str, Any]:
        """Atomically persist launch_preset.json and return normalized preset with source file metadata."""
        with self._lock:
            current = self.get_launch_preset()
            raw_ids = preset.get("global_guide_ids", current["global_guide_ids"])
            guide_ids: List[str] = []
            if isinstance(raw_ids, list):
                seen = set()
                for x in raw_ids:
                    sx = str(x).strip()
                    if sx and sx not in seen:
                        seen.add(sx)
                        guide_ids.append(sx)
            project_id = str(preset.get("project_id", current["project_id"]) or "").strip()
            supplementary_guide = str(preset.get("supplementary_guide", current["supplementary_guide"]) or "")
            source_path = normalize_source_path(preset.get("source_path", current["source_path"]))
            auto_extract = bool(preset.get("auto_extract", current["auto_extract"]))
            pilot_mode = _normalize_pilot_mode(preset.get("pilot_mode", current.get("pilot_mode", "representative")))
            normalized = {
                "global_guide_ids": guide_ids,
                "project_id": project_id,
                "supplementary_guide": supplementary_guide,
                "source_path": source_path,
                "auto_extract": auto_extract,
                "pilot_mode": pilot_mode,
                "updated_at": int(time.time()),
            }
            atomic_write_json(self.launch_preset_path, normalized)
            meta = inspect_source_path(source_path)
            return {
                **normalized,
                "exists": meta["exists"],
                "file_name": meta["file_name"],
                "size_bytes": meta["size_bytes"],
            }

    def clear_launch_preset(self) -> Dict[str, Any]:
        """Clear all selected launch presets, source path, and supplementary guide."""
        return self.save_launch_preset(
            {
                "global_guide_ids": [],
                "project_id": "",
                "supplementary_guide": "",
                "source_path": "",
                "auto_extract": False,
                "pilot_mode": "representative",
            }
        )

    def pick_source_file(self) -> Dict[str, Any]:
        """Invoke native OS file picker, persist selected path to launch_preset.json, and return metadata."""
        picked, err = pick_local_source_file()
        if not picked:
            current = self.get_launch_preset()
            meta = inspect_source_path(current.get("source_path", ""))
            result: Dict[str, Any] = {
                "canceled": True,
                "preset": current,
                "has_preset": self.has_active_launch_preset(current),
                "source_path": current.get("source_path", ""),
                "exists": meta["exists"],
                "file_name": meta["file_name"],
                "size_bytes": meta["size_bytes"],
            }
            if err:
                result["error"] = err
            return result

        saved = self.save_launch_preset({"source_path": picked})
        preset_only = {k: saved[k] for k in DEFAULT_LAUNCH_PRESET if k in saved}
        return {
            "canceled": False,
            "preset": preset_only,
            "has_preset": self.has_active_launch_preset(preset_only),
            "source_path": saved["source_path"],
            "exists": saved["exists"],
            "file_name": saved["file_name"],
            "size_bytes": saved["size_bytes"],
        }

    def compose_launch_guide(
        self,
        preset: Optional[Dict[str, Any]] = None,
        include_glossary: bool = False,
    ) -> Dict[str, Any]:
        """Compose markdown in strict order: Global Guides (ordered) -> Work Project Guide -> Supplementary Guide."""
        p = preset if preset is not None else self.get_launch_preset()
        all_guides = {g["id"]: g for g in self.list_style_guides(include_content=True)}

        sections: List[str] = []
        global_names: List[str] = []
        global_glossary_raw: List[Dict[str, Any]] = []
        for gid in p.get("global_guide_ids", []):
            g = all_guides.get(gid)
            if not g:
                continue
            if isinstance(g.get("glossary"), list):
                global_glossary_raw.extend(g["glossary"])
            if str(g.get("content") or "").strip():
                global_names.append(g["name"])
                sections.append(f"<!-- global_guide: {g['name']} ({g['id']}) -->\n\n{g['content'].strip()}")

        project_name = ""
        project_glossary: List[Dict[str, Any]] = []
        work_id = str(p.get("project_id") or "").strip()
        if work_id:
            try:
                wp = self.get_work_project(work_id)
                project_name = wp["name"]
                project_glossary = list(wp.get("glossary") or [])
                if str(wp.get("style_guide_md") or "").strip():
                    sections.append(
                        f"<!-- work_project: {wp['name']} ({wp['id']}) -->\n\n{wp['style_guide_md'].strip()}"
                    )
            except FileNotFoundError:
                pass

        supp = str(p.get("supplementary_guide") or "").strip()
        if supp:
            sections.append(f"<!-- supplementary_guide -->\n\n{supp}")

        merged_glossary = merge_layered_glossary(global_glossary_raw, project_glossary)
        if include_glossary and merged_glossary:
            gl_lines = ["## 角色表与词库"]
            for entry in merged_glossary:
                info = f"（{entry['info']}）" if entry.get("info") else ""
                gl_lines.append(f"- {entry['src']} -> {entry['dst']}{info}")
            sections.append("\n".join(gl_lines))

        combined = "\n\n---\n\n".join(sections)
        return {
            "text": combined,
            "chars": len(combined),
            "global_names": global_names,
            "project_name": project_name,
            "has_supplementary": bool(supp),
            "glossary_count": len(merged_glossary),
        }

    def _summarize_launch_preset(self, preset: Dict[str, Any]) -> Dict[str, Any]:
        all_guides = {g["id"]: g["name"] for g in self.list_style_guides(include_content=False)}
        gids = list(preset.get("global_guide_ids") or [])
        gnames = [all_guides.get(gid, gid) for gid in gids]
        work_id = str(preset.get("project_id") or "").strip()
        work_name = ""
        if work_id:
            wp_meta = read_json(self._work_paths(work_id)["meta"])
            work_name = str(wp_meta.get("name") or work_id) if isinstance(wp_meta, dict) else work_id
        supp = str(preset.get("supplementary_guide") or "").strip()
        src_meta = inspect_source_path(preset.get("source_path") or "")
        return {
            "global_guide_ids": gids,
            "global_guide_names": gnames,
            "project_id": work_id,
            "project_name": work_name,
            "has_supplementary_guide": bool(supp),
            "supplementary_preview": supp[:120],
            "source_path": src_meta["source_path"],
            "source_file_name": src_meta["file_name"],
            "auto_extract": bool(preset.get("auto_extract", False)),
        }

    # --- Quota Estimation ---

    def estimate_gemini4_quota(
        self,
        total_source_chars: int,
        output_ratio: float = 0.85,
    ) -> Dict[str, Any]:
        """Compute 0-Token Gemini 4 3-tier quota estimate table."""
        cfg = self.load_config()
        profiles = cfg.get("gemini4_profiles", DEFAULT_CONFIG["gemini4_profiles"])
        est_output_chars = int(round(total_source_chars * output_ratio))
        rows = []
        for key, info in profiles.items():
            pct_per_100k = float(info.get("pct_per_100k_output", 0.0))
            pct_7d_per_100k = float(
                info.get("pct_7d_per_100k_output", round(pct_per_100k / 6.0, 2))
            )
            est_pct = round(pct_per_100k * (est_output_chars / 100_000.0), 2)
            est_7d_pct = round(pct_7d_per_100k * (est_output_chars / 100_000.0), 2)
            rows.append(
                {
                    "profile_key": key,
                    "label": info.get("label", key),
                    "pct_per_100k_output": pct_per_100k,
                    "pct_7d_per_100k_output": pct_7d_per_100k,
                    "estimated_quota_pct": est_pct,
                    "estimated_7d_quota_pct": est_7d_pct,
                    "role": info.get("role", ""),
                }
            )

        md_lines = [
            "| 模型档位 | 预估 5H 窗口 | 预估 7D 周额度 | 基准 (5H / 7D 每10万字) | 适用定位 |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
        for r in rows:
            md_lines.append(
                f"| {r['label']} | ~{r['estimated_quota_pct']}% | ~{r['estimated_7d_quota_pct']}% "
                f"| {r['pct_per_100k_output']}% / {r['pct_7d_per_100k_output']}% | {r['role']} |"
            )

        return {
            "total_source_chars": total_source_chars,
            "estimated_output_chars": est_output_chars,
            "tiers": rows,
            "markdown_table": "\n".join(md_lines),
            "switch_model_hint": (
                "请核对以上翻译规范与角色设定。确认无误后，建议在模型栏切换至目标主力模型"
                "（默认推荐 **Gemini 4 Hydrogen Low/Med**，高文学精翻可选 **Neon Low/Med**），"
                "然后回复「试翻 3 片」进入第 2 步验收。"
            ),
        }

    # --- Step 1: init_sample & Style Guide / Rules / Glossary ---

    def save_style_guide(
        self,
        project_id: str,
        markdown_text: str,
        source: str = "user_provided",
    ) -> Dict[str, Any]:
        """Losslessly persist style_guide.md and update guide_source in rules.json."""
        with self._lock:
            p = self._paths(project_id)
            p["dir"].mkdir(parents=True, exist_ok=True)
            atomic_write_text(p["style_guide"], markdown_text)

            rules = read_json(p["rules"])
            if not isinstance(rules, dict):
                rules = {
                    "project_id": project_id,
                    "guide_source": source,
                    "raw_guide_file": "style_guide.md",
                    "source_lang": "ja",
                    "target_lang": "zh-CN",
                    "style_summary": "",
                    "characters": [],
                    "glossary": [],
                }
            else:
                rules["guide_source"] = source
                rules["raw_guide_file"] = "style_guide.md"

            atomic_write_json(p["rules"], rules)
            return {
                "project_id": project_id,
                "guide_source": source,
                "style_guide_path": str(p["style_guide"]),
                "chars": len(markdown_text),
            }

    def get_rules(self, project_id: str) -> Dict[str, Any]:
        p = self._paths(project_id)
        rules = read_json(p["rules"], default={})
        style_guide_text = ""
        if p["style_guide"].exists():
            style_guide_text = p["style_guide"].read_text(encoding="utf-8")
        return {
            "project_id": project_id,
            "rules": rules,
            "style_guide_md": style_guide_text,
        }

    def import_glossary(
        self,
        project_id: str,
        raw_content: str,
        format_hint: str = "auto",
        sync_to_project: bool = True,
    ) -> Dict[str, Any]:
        """Import multi-format glossary into project rules.json with deduplication and optional work sync."""
        with self._lock:
            p = self._paths(project_id)
            p["dir"].mkdir(parents=True, exist_ok=True)
            incoming = parse_glossary(raw_content, format_hint=format_hint)
            rules = read_json(p["rules"])
            if not isinstance(rules, dict):
                rules = {
                    "project_id": project_id,
                    "guide_source": "auto_generated",
                    "raw_guide_file": "style_guide.md",
                    "source_lang": "ja",
                    "target_lang": "zh-CN",
                    "style_summary": "",
                    "characters": [],
                    "glossary": [],
                }
            merged, added, updated = merge_glossary(rules.get("glossary", []), incoming)
            rules["glossary"] = merged
            atomic_write_json(p["rules"], rules)

            synced_work_id = ""
            bound_work_id = str(rules.get("work_project_id") or "").strip()
            if sync_to_project and bound_work_id:
                wp_paths = self._work_paths(bound_work_id)
                if wp_paths["meta"].exists():
                    existing_wp = read_json(wp_paths["glossary"], default=[])
                    if not isinstance(existing_wp, list):
                        existing_wp = []
                    merged_wp, _, _ = merge_glossary(existing_wp, incoming)
                    self.save_work_glossary(bound_work_id, merged_wp)
                    synced_work_id = bound_work_id

            return {
                "project_id": project_id,
                "parsed": len(incoming),
                "added": added,
                "updated": updated,
                "total": len(merged),
                "synced_work_project_id": synced_work_id,
            }

    def save_job_glossary(
        self,
        project_id: str,
        glossary: List[Dict[str, Any]],
        sync_to_project: bool = True,
    ) -> Dict[str, Any]:
        """Replace a job's glossary from UI and bidirectionally sync to bound work project by default."""
        with self._lock:
            p = self._paths(project_id)
            rules = read_json(p["rules"])
            if not isinstance(rules, dict):
                raise FileNotFoundError(f"Job rules not found: {project_id}")
            normalized, _, _ = merge_glossary([], glossary or [])
            rules["glossary"] = normalized
            atomic_write_json(p["rules"], rules)

            synced_work_id = ""
            bound_work_id = str(rules.get("work_project_id") or "").strip()
            if sync_to_project and bound_work_id:
                wp_paths = self._work_paths(bound_work_id)
                if wp_paths["meta"].exists():
                    self.save_work_glossary(bound_work_id, normalized)
                    synced_work_id = bound_work_id

            return {
                "project_id": project_id,
                "total": len(normalized),
                "glossary": normalized,
                "synced_work_project_id": synced_work_id,
            }

    def sync_glossary_diff(
        self,
        entries: List[Dict[str, Any]],
        project_id: Optional[str] = None,
        work_project_id: Optional[str] = None,
        overwrite_conflicts: bool = False,
    ) -> Dict[str, Any]:
        """Compare newly extracted terms against bound work project glossary.json, atomically add new items, and report conflicts."""
        with self._lock:
            target_work_id = str(work_project_id or "").strip()
            job_rules: Optional[Dict[str, Any]] = None
            job_paths: Optional[Dict[str, Path]] = None

            if project_id:
                job_paths = self._paths(project_id)
                loaded_rules = read_json(job_paths["rules"])
                if isinstance(loaded_rules, dict):
                    job_rules = loaded_rules
                    if not target_work_id:
                        target_work_id = str(loaded_rules.get("work_project_id") or "").strip()

            if not target_work_id:
                raise ValueError("No bound work_project_id found for sync_glossary_diff.")

            wp_paths = self._work_paths(target_work_id)
            if not wp_paths["meta"].exists():
                raise FileNotFoundError(f"Bound work project not found: {target_work_id}")

            existing_raw = read_json(wp_paths["glossary"], default=[])
            if not isinstance(existing_raw, list):
                existing_raw = []
            existing_list, _, _ = merge_glossary([], existing_raw)
            index: Dict[Tuple[str, bool, bool], int] = {
                (e["src"], e["regex"], e["case_sensitive"]): idx
                for idx, e in enumerate(existing_list)
            }

            added_items: List[Dict[str, Any]] = []
            updated_items: List[Dict[str, Any]] = []
            unchanged_count = 0
            conflicts: List[Dict[str, Any]] = []

            for raw_item in (entries or []):
                if not isinstance(raw_item, dict):
                    continue
                norm = _normalize_glossary_entry(raw_item)
                if not norm:
                    continue
                key = (norm["src"], norm["regex"], norm["case_sensitive"])
                if key not in index:
                    index[key] = len(existing_list)
                    existing_list.append(norm)
                    added_items.append(norm)
                else:
                    prev = existing_list[index[key]]
                    if prev["dst"] == norm["dst"]:
                        if norm["info"] and not prev["info"]:
                            prev["info"] = norm["info"]
                            updated_items.append(prev)
                        else:
                            unchanged_count += 1
                    else:
                        if overwrite_conflicts:
                            existing_list[index[key]] = norm
                            updated_items.append(norm)
                        else:
                            conflicts.append(
                                {
                                    "src": norm["src"],
                                    "existing_dst": prev["dst"],
                                    "incoming_dst": norm["dst"],
                                    "existing_info": prev.get("info", ""),
                                    "incoming_info": norm.get("info", ""),
                                }
                            )

            if added_items or updated_items:
                self.save_work_glossary(target_work_id, existing_list)
                if job_rules is not None and job_paths is not None:
                    merged_job_gl, _, _ = merge_glossary(
                        job_rules.get("glossary", []),
                        added_items + updated_items,
                    )
                    job_rules["glossary"] = merged_job_gl
                    atomic_write_json(job_paths["rules"], job_rules)

            return {
                "action": "sync_glossary_diff",
                "project_id": project_id or "",
                "work_project_id": target_work_id,
                "added_count": len(added_items),
                "updated_count": len(updated_items),
                "unchanged_count": unchanged_count,
                "conflict_count": len(conflicts),
                "total_glossary": len(existing_list),
                "added": added_items,
                "updated": updated_items,
                "conflicts": conflicts,
            }

    def init_sample(
        self,
        source_path: Optional[str] = None,
        project_id: Optional[str] = None,
        guide_path: Optional[str] = None,
        guide_text: Optional[str] = None,
        style_guide_ids: Optional[List[str]] = None,
        work_project_id: Optional[str] = None,
        glossary_path: Optional[str] = None,
        target_chars: Optional[int] = None,
        max_chars: Optional[int] = None,
        chunks_per_volume: Optional[int] = None,
        source_lang: str = "ja",
        target_lang: str = "zh-CN",
        ui_alive: bool = False,
        ignore_stale_preset: bool = False,
        use_stale_preset: bool = False,
        auto_extract: Optional[bool] = None,
        job_mode: str = "agent",
    ) -> Dict[str, Any]:
        """Initialize a project: enforce 4-tier launch preset & liveness gate, chunk source, load guide/glossary, and sample."""
        eff_job_mode = str(job_mode or "agent").strip().lower()
        if eff_job_mode not in ("agent", "external"):
            raise ValueError(f"Unsupported job_mode: {job_mode!r}. Use 'agent' or 'external'.")
        eff_target_chars = (
            int(target_chars)
            if target_chars is not None
            else (DEFAULT_AGENT_TARGET_CHARS if eff_job_mode == "agent" else DEFAULT_TARGET_CHARS)
        )
        eff_max_chars = (
            int(max_chars)
            if max_chars is not None
            else (DEFAULT_AGENT_MAX_CHARS if eff_job_mode == "agent" else DEFAULT_MAX_CHARS)
        )
        eff_chunks_per_volume = (
            int(chunks_per_volume)
            if chunks_per_volume is not None
            else DEFAULT_CHUNKS_PER_VOLUME
        )
        explicit_source = normalize_source_path(source_path)
        consume_source_path = False

        if explicit_source:
            resolved_source_str = explicit_source
        else:
            preset_for_src = self.get_launch_preset()
            preset_source = normalize_source_path(preset_for_src.get("source_path") or "")
            if not preset_source:
                return {
                    "missing_source_path": True,
                    "next_action": "request_source_path",
                    "message": (
                        "未提供待翻译文件路径，且侧边栏未选择待翻文件。"
                        "请直接提供本地文件路径，或在右侧边栏「开局与补翻」中选择待翻文件后再试。"
                    ),
                }
            if not ui_alive and not ignore_stale_preset and not use_stale_preset:
                return {
                    "preset_stale": True,
                    "next_action": "confirm_stale_preset",
                    "message": (
                        "检测到侧边栏存在未清空的待翻文件路径或开局预设，但侧边栏当前未开启或已超过 25 秒无心跳。"
                        "请先向用户确认：沿用该预设（use_stale_preset=true）还是忽略（ignore_stale_preset=true）。"
                    ),
                    "stale_preset_summary": self._summarize_launch_preset(preset_for_src),
                }
            if ignore_stale_preset:
                return {
                    "missing_source_path": True,
                    "next_action": "request_source_path",
                    "message": (
                        "已忽略失活的侧边栏预设，且未显式提供待翻译文件路径。"
                        "请提供本地文件路径，或在侧边栏重新选择待翻文件后再试。"
                    ),
                }
            resolved_source_str = preset_source
            consume_source_path = True

        src_file = Path(resolved_source_str).resolve()
        if not src_file.is_file():
            raise FileNotFoundError(f"Source file not found: {src_file}")

        raw_text = src_file.read_text(encoding="utf-8")
        source_sha256 = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

        if not project_id:
            stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", src_file.stem).strip("._")[:36] or "job"
            if eff_job_mode == "external":
                project_id = f"ext_{stem}_{source_sha256[:8]}"
            else:
                project_id = f"{stem}_{source_sha256[:8]}"
        project_id = self._job_dir(project_id).name

        with self._lock:
            p = self._paths(project_id)
            existing_rules = read_json(p["rules"])
            has_existing_rules = isinstance(existing_rules, dict) and bool(
                existing_rules.get("characters")
                or existing_rules.get("style_summary")
                or existing_rules.get("guide_source") == "user_provided"
            )

            # Determine guide & work-project injection plan BEFORE mutating job files
            has_explicit_input = bool(
                (guide_text is not None and guide_text.strip())
                or guide_path
                or style_guide_ids
                or (work_project_id and str(work_project_id).strip())
            )

            resolved_guide_md: Optional[str] = None
            resolved_work_id: str = str(work_project_id or "").strip()
            resolved_global_ids: List[str] = list(style_guide_ids or [])
            consume_supplementary = False

            if not has_explicit_input and not has_existing_rules:
                preset = self.get_launch_preset()
                has_global = bool(preset["global_guide_ids"])
                has_project = bool(preset["project_id"])
                has_supp = bool(preset["supplementary_guide"].strip())
                has_any = has_global or has_project or has_supp
                eff_auto_extract = bool(auto_extract) if auto_extract is not None else bool(preset.get("auto_extract", False))

                # Tier 1 Gate: stale preset protection (sidebar closed/inactive > 25s)
                if has_any and not ui_alive and not ignore_stale_preset and not use_stale_preset:
                    return {
                        "preset_stale": True,
                        "next_action": "confirm_stale_preset",
                        "message": (
                            "检测到侧边栏存在未清空的开局预设，但侧边栏当前未开启或已超过 25 秒无心跳。"
                            "请先向用户确认：沿用该预设（use_stale_preset=true）还是忽略（ignore_stale_preset=true）。"
                        ),
                        "stale_preset_summary": self._summarize_launch_preset(preset),
                    }

                if ignore_stale_preset:
                    has_global = False
                    has_project = False
                    has_supp = False
                    has_any = False

                if has_global or has_project:
                    # Tier 2: Global (ordered) -> Work Project -> Supplementary
                    composed = self.compose_launch_guide(preset, include_glossary=False)
                    resolved_guide_md = composed["text"]
                    resolved_global_ids = list(preset["global_guide_ids"])
                    resolved_work_id = str(preset["project_id"] or "").strip()
                    consume_supplementary = has_supp
                elif has_supp:
                    # Tier 3: Supplementary guide only -> lock user_provided
                    resolved_guide_md = preset["supplementary_guide"].strip()
                    consume_supplementary = True
                else:
                    # Tier 4: All empty -> check auto_extract
                    if not eff_auto_extract:
                        return {
                            "awaiting_style_guide": True,
                            "next_action": "request_style_guide_or_auto_extract",
                            "message": (
                                "未检测到翻译规范，且「允许模型自动提炼规范」默认关闭。"
                                "请先请用户在侧边栏选择/填写规范、在对话中直接提供规范，或确认开启自动提炼（auto_extract=true）。"
                            ),
                        }
            elif has_explicit_input:
                # Explicit parameters passed directly to init_sample
                explicit_parts: List[str] = []
                if resolved_global_ids:
                    all_guides = {g["id"]: g for g in self.list_style_guides(include_content=True)}
                    missing = [gid for gid in resolved_global_ids if gid not in all_guides]
                    if missing:
                        raise ValueError(f"Global style guide(s) not found: {', '.join(missing)}")
                    if len(resolved_global_ids) == 1 and not resolved_work_id and not guide_text and not guide_path:
                        explicit_parts.append(all_guides[resolved_global_ids[0]]["content"])
                    else:
                        for gid in resolved_global_ids:
                            g = all_guides[gid]
                            explicit_parts.append(f"<!-- style_guide: {g['name']} ({g['id']}) -->\n\n{g['content']}")
                if resolved_work_id:
                    wp = self.get_work_project(resolved_work_id)
                    if str(wp.get("style_guide_md") or "").strip():
                        explicit_parts.append(
                            f"<!-- work_project: {wp['name']} ({wp['id']}) -->\n\n{wp['style_guide_md'].strip()}"
                        )
                if guide_text is not None and guide_text.strip():
                    explicit_parts.append(guide_text)
                elif guide_path:
                    gp = Path(guide_path).resolve()
                    if not gp.exists():
                        raise FileNotFoundError(f"Style guide file not found: {gp}")
                    explicit_parts.append(gp.read_text(encoding="utf-8"))
                if explicit_parts:
                    resolved_guide_md = "\n\n---\n\n".join(explicit_parts) if len(explicit_parts) > 1 else explicit_parts[0]

            p["dir"].mkdir(parents=True, exist_ok=True)

            # 1. Chunking & 2. Initialize or preserve checkpoint (never clobber chunk boundaries of an existing same-source checkpoint)
            display_name = src_file.stem or project_id
            existing_chunks_doc = read_json(p["chunks"])
            checkpoint = read_json(p["checkpoint"])
            reuse_existing_checkpoint = isinstance(checkpoint, dict) and checkpoint.get("source_sha256") == source_sha256

            if (
                reuse_existing_checkpoint
                and isinstance(existing_chunks_doc, dict)
                and existing_chunks_doc.get("source_sha256") == source_sha256
                and isinstance(existing_chunks_doc.get("chunks"), list)
                and len(existing_chunks_doc["chunks"]) > 0
            ):
                chunks_doc = existing_chunks_doc
                chunks = list(chunks_doc["chunks"])
                speaker_counts = chunks_doc.get("speaker_counts") or extract_speakers_with_counts(raw_text)
                total_volumes = int(
                    chunks_doc.get("total_volumes")
                    or ((max((int(c.get("volume_index", 0)) for c in chunks), default=-1) + 1) if chunks else 0)
                )
                if chunks_doc.get("source_path") != str(src_file) or chunks_doc.get("project_id") != project_id:
                    chunks_doc["project_id"] = project_id
                    chunks_doc["source_path"] = str(src_file)
                    atomic_write_json(p["chunks"], chunks_doc)
            else:
                chunks = chunk_text(
                    raw_text,
                    target_chars=eff_target_chars,
                    max_chars=eff_max_chars,
                    chunks_per_volume=eff_chunks_per_volume,
                )
                speaker_counts = extract_speakers_with_counts(raw_text)
                total_volumes = (max((c["volume_index"] for c in chunks), default=-1) + 1) if chunks else 0

                chunks_doc = {
                    "project_id": project_id,
                    "source_path": str(src_file),
                    "source_sha256": source_sha256,
                    "total_chars": len(raw_text),
                    "total_chunks": len(chunks),
                    "total_volumes": total_volumes,
                    "target_chars": eff_target_chars,
                    "max_chars": eff_max_chars,
                    "chunks_per_volume": eff_chunks_per_volume,
                    "speaker_counts": speaker_counts,
                    "chunks": chunks,
                }
                atomic_write_json(p["chunks"], chunks_doc)

            if not reuse_existing_checkpoint:
                now = int(time.time())
                checkpoint = {
                    "project_id": project_id,
                    "display_name": display_name,
                    "source_path": str(src_file),
                    "source_sha256": source_sha256,
                    "job_mode": eff_job_mode,
                    "stage": "init",
                    "pilot_chunk_ids": [],
                    "chunks": {
                        c["chunk_id"]: {
                            "status": "pending",
                            "text": "",
                            "provider": "",
                            "len_ratio": 0.0,
                            "reason": "",
                            "attempts": 0,
                            "updated_at": now,
                        }
                        for c in chunks
                    },
                }
                atomic_write_json(p["checkpoint"], checkpoint)
            else:
                cp_changed = False
                if checkpoint.get("project_id") != project_id:
                    checkpoint["project_id"] = project_id
                    cp_changed = True
                if checkpoint.get("source_path") != str(src_file):
                    checkpoint["source_path"] = str(src_file)
                    cp_changed = True
                if not str(checkpoint.get("display_name") or "").strip():
                    checkpoint["display_name"] = display_name
                    cp_changed = True
                if checkpoint.get("job_mode") not in ("agent", "external"):
                    checkpoint["job_mode"] = eff_job_mode
                    cp_changed = True
                if cp_changed:
                    atomic_write_json(p["checkpoint"], checkpoint)

            # 3. Style guide handling (user_provided vs auto_generated)
            if resolved_guide_md is not None:
                self.save_style_guide(project_id, resolved_guide_md, source="user_provided")
            elif resolved_work_id:
                # Work project selected even if its style_guide_md is empty -> still lock user_provided
                self.save_style_guide(project_id, "", source="user_provided")
            elif not p["rules"].exists():
                atomic_write_json(
                    p["rules"],
                    {
                        "project_id": project_id,
                        "guide_source": "auto_generated",
                        "raw_guide_file": "style_guide.md",
                        "source_lang": source_lang,
                        "target_lang": target_lang,
                        "style_summary": "",
                        "characters": [],
                        "glossary": [],
                        "work_project_id": "",
                    },
                )

            # Persist applied_style_guide_ids & work_project_id & merge layered glossaries
            rules = read_json(p["rules"], default={})
            rules_changed = False
            global_glossary_raw: List[Dict[str, Any]] = []
            if resolved_global_ids:
                rules["applied_style_guide_ids"] = resolved_global_ids
                rules_changed = True
                all_guides_map = {g["id"]: g for g in self.list_style_guides(include_content=True)}
                for gid in resolved_global_ids:
                    g = all_guides_map.get(gid)
                    if g and isinstance(g.get("glossary"), list):
                        global_glossary_raw.extend(g["glossary"])

            filtered_global: List[Dict[str, Any]] = []
            if global_glossary_raw:
                combined_global_glossary, _, _ = merge_glossary([], global_glossary_raw)
                filtered_global = match_glossary_for_chunk(raw_text, combined_global_glossary)

            work_glossary_bound = 0
            wp_gl: List[Dict[str, Any]] = []
            if resolved_work_id:
                rules["work_project_id"] = resolved_work_id
                rules_changed = True
                try:
                    wp_detail = self.get_work_project(resolved_work_id)
                    wp_gl = list(wp_detail.get("glossary") or [])
                    work_glossary_bound = len(wp_gl)
                except FileNotFoundError:
                    pass

            if filtered_global or wp_gl:
                work_layer, _, _ = merge_glossary(list(rules.get("glossary") or []), wp_gl)
                rules["glossary"] = merge_layered_glossary(filtered_global, work_layer)
                rules_changed = True

            if rules_changed:
                atomic_write_json(p["rules"], rules)

            # Consume one-shot supplementary_guide and source_path after successful job creation
            cur_preset = self.get_launch_preset()
            preset_needs_clear = False
            if consume_supplementary and cur_preset.get("supplementary_guide"):
                cur_preset["supplementary_guide"] = ""
                preset_needs_clear = True
            should_clear_source = consume_source_path
            if not should_clear_source and cur_preset.get("source_path"):
                try:
                    should_clear_source = str(Path(cur_preset["source_path"]).resolve()) == str(src_file)
                except OSError:
                    should_clear_source = False
            if should_clear_source and cur_preset.get("source_path"):
                cur_preset["source_path"] = ""
                preset_needs_clear = True
            if preset_needs_clear:
                self.save_launch_preset(cur_preset)

            # 4. Optional glossary import
            glossary_import_stats = None
            if glossary_path:
                glp = Path(glossary_path).resolve()
                if not glp.exists():
                    raise FileNotFoundError(f"Glossary file not found: {glp}")
                glossary_import_stats = self.import_glossary(
                    project_id, glp.read_text(encoding="utf-8"), format_hint="auto"
                )

            rules = read_json(p["rules"])
            guide_source = rules.get("guide_source", "auto_generated")
            quota = self.estimate_gemini4_quota(len(raw_text))

            # Fast-path for user_provided: keep payload strictly <= 2 KB (no samples / no full style_guide_md)
            if guide_source == "user_provided":
                applied_ids = list(rules.get("applied_style_guide_ids") or [])
                loaded_guides: List[str] = []
                if applied_ids:
                    g_name_map = {g["id"]: (g.get("name") or g["id"]) for g in self.list_style_guides(include_content=False)}
                    loaded_guides = [g_name_map.get(gid, gid) for gid in applied_ids]
                work_pid = str(rules.get("work_project_id") or "")
                work_project_name = ""
                if work_pid:
                    try:
                        wp_info = self.get_work_project(work_pid)
                        work_project_name = str(wp_info.get("name") or work_pid)
                    except FileNotFoundError:
                        work_project_name = work_pid
                top_speakers = dict(
                    sorted(speaker_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
                )
                compact_quota = {
                    "total_source_chars": quota["total_source_chars"],
                    "estimated_output_chars": quota["estimated_output_chars"],
                    "markdown_table": quota["markdown_table"],
                }
                return {
                    "source_echo": f"已读取待翻文件：{src_file}",
                    "source_path": str(src_file),
                    "file_name": src_file.name,
                    "source_path_from_preset": consume_source_path,
                    "project_id": project_id,
                    "job_mode": self._infer_job_mode(checkpoint),
                    "total_chars": len(raw_text),
                    "total_chunks": len(chunks),
                    "total_volumes": total_volumes,
                    "guide_source": "user_provided",
                    "style_guide_path": str(p["style_guide"]),
                    "loaded_guides": loaded_guides,
                    "applied_style_guide_ids": applied_ids,
                    "work_project_id": work_pid,
                    "work_project_name": work_project_name,
                    "work_glossary_bound": work_glossary_bound,
                    "glossary_count": len(rules.get("glossary") or []),
                    "top_speakers": top_speakers,
                    "quota_estimate": compact_quota,
                    "skip_save_rules": True,
                    "next_action": "ready_for_trial",
                }

            style_guide_md = p["style_guide"].read_text(encoding="utf-8") if p["style_guide"].exists() else ""

            # 5. Incremental speaker detection if rules already exist
            known_speakers = {c.get("source_name", "") for c in rules.get("characters", [])}
            known_speakers.update(g.get("src", "") for g in rules.get("glossary", []))
            new_speakers = {s: cnt for s, cnt in speaker_counts.items() if s not in known_speakers}

            # 6. Head / middle / tail sampling (~6,000 chars total) for auto_extract mode
            samples = self._build_samples(chunks, per_section_chars=2000)

            return {
                "source_echo": f"已读取待翻文件：{src_file}",
                "source_path": str(src_file),
                "file_name": src_file.name,
                "source_path_from_preset": consume_source_path,
                "project_id": project_id,
                "job_mode": self._infer_job_mode(checkpoint),
                "source_sha256": source_sha256,
                "total_chars": len(raw_text),
                "total_chunks": len(chunks),
                "total_volumes": total_volumes,
                "guide_source": guide_source,
                "style_guide_md": style_guide_md,
                "style_guide_path": str(p["style_guide"]),
                "work_project_id": str(rules.get("work_project_id") or ""),
                "work_glossary_bound": work_glossary_bound,
                "applied_style_guide_ids": list(rules.get("applied_style_guide_ids") or []),
                "incremental_mode": has_existing_rules,
                "speaker_counts": speaker_counts,
                "new_speakers": new_speakers if has_existing_rules else speaker_counts,
                "glossary_import": glossary_import_stats,
                "samples": samples,
                "quota_estimate": quota,
                "skip_save_rules": False,
            }

    @staticmethod
    def _build_samples(chunks: List[Dict[str, Any]], per_section_chars: int = 2000) -> Dict[str, str]:
        if not chunks:
            return {"head": "", "middle": "", "tail": ""}
        n = len(chunks)
        head_txt = chunks[0]["source_text"][:per_section_chars]
        mid_txt = chunks[n // 2]["source_text"][:per_section_chars] if n >= 3 else ""
        tail_txt = chunks[-1]["source_text"][-per_section_chars:] if n >= 2 else ""
        return {"head": head_txt, "middle": mid_txt, "tail": tail_txt}

    def save_rules(
        self,
        project_id: str,
        style_summary: str = "",
        characters: Optional[List[Dict[str, Any]]] = None,
        glossary: Optional[List[Dict[str, Any]]] = None,
        style_guide_md: Optional[str] = None,
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save structured translation rules while strictly honoring user_provided style guides."""
        with self._lock:
            ext_lock = self._check_external_lock_for_agent(project_id)
            if ext_lock is not None:
                return ext_lock
            p = self._paths(project_id)
            p["dir"].mkdir(parents=True, exist_ok=True)
            existing = read_json(p["rules"])
            if not isinstance(existing, dict):
                existing = {
                    "project_id": project_id,
                    "guide_source": "auto_generated",
                    "raw_guide_file": "style_guide.md",
                    "source_lang": source_lang or "ja",
                    "target_lang": target_lang or "zh-CN",
                    "style_summary": "",
                    "characters": [],
                    "glossary": [],
                }

            guide_source = existing.get("guide_source", "auto_generated")

            # CRITICAL RULE: Never overwrite user_provided style_guide.md from LLM save_rules!
            if guide_source != "user_provided":
                guide_to_write = style_guide_md if style_guide_md is not None else style_summary
                if guide_to_write:
                    atomic_write_text(p["style_guide"], guide_to_write)
                existing["guide_source"] = "auto_generated"

            if source_lang:
                existing["source_lang"] = source_lang
            if target_lang:
                existing["target_lang"] = target_lang
            if style_summary:
                existing["style_summary"] = style_summary

            # Merge characters: protect locked entries when guide_source == "user_provided"
            if characters is not None:
                existing_chars = {
                    c.get("source_name", ""): c
                    for c in existing.get("characters", [])
                    if c.get("source_name")
                }
                for incoming_c in characters:
                    sname = str(incoming_c.get("source_name", "")).strip()
                    if not sname:
                        continue
                    prev = existing_chars.get(sname)
                    if prev and prev.get("locked") and guide_source == "user_provided":
                        # Preserve locked user-provided character definition
                        continue
                    existing_chars[sname] = {
                        "source_name": sname,
                        "target_name": str(incoming_c.get("target_name", "")).strip(),
                        "persona": str(incoming_c.get("persona", "")).strip(),
                        "first_person": str(incoming_c.get("first_person", "")).strip(),
                        "second_person_rules": dict(incoming_c.get("second_person_rules") or {}),
                        "locked": bool(incoming_c.get("locked", guide_source == "user_provided")),
                    }
                existing["characters"] = list(existing_chars.values())

            # Merge glossary
            if glossary is not None:
                merged_gl, _, _ = merge_glossary(existing.get("glossary", []), glossary)
                existing["glossary"] = merged_gl

            atomic_write_json(p["rules"], existing)

            # Advance checkpoint stage to rules_ready if still in init
            cp = read_json(p["checkpoint"])
            if isinstance(cp, dict) and cp.get("stage") == "init":
                cp["stage"] = "rules_ready"
                atomic_write_json(p["checkpoint"], cp)

            chunks_doc = read_json(p["chunks"], default={})
            total_chars = int(chunks_doc.get("total_chars", 0))
            quota = self.estimate_gemini4_quota(total_chars)

            return {
                "project_id": project_id,
                "guide_source": existing["guide_source"],
                "characters_count": len(existing.get("characters", [])),
                "glossary_count": len(existing.get("glossary", [])),
                "quota_estimate": quota,
                "next_action": "wait_user_confirm_and_switch_model",
            }

    # --- Ordering & Leaf Chunk Helpers ---

    def _load_project_docs(self, project_id: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        p = self._paths(project_id)
        chunks_doc = read_json(p["chunks"])
        checkpoint = read_json(p["checkpoint"])
        rules = read_json(p["rules"], default={})
        if not isinstance(chunks_doc, dict) or not isinstance(checkpoint, dict):
            raise FileNotFoundError(f"Project not initialized: {project_id}")
        return chunks_doc, checkpoint, rules

    def _iter_leaf_chunks(
        self,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Return ordered leaf chunks (expanding split parent chunks into sub-chunks)."""
        cp_chunks = checkpoint.get("chunks", {})
        result: List[Dict[str, Any]] = []

        def _expand(cid: str, base_meta: Dict[str, Any]) -> None:
            state = cp_chunks.get(cid, {})
            if state.get("status") == "split" and state.get("sub_chunks"):
                for sub_id in state["sub_chunks"]:
                    sub_state = cp_chunks.get(sub_id, {})
                    sub_meta = {
                        "chunk_id": sub_id,
                        "volume_index": sub_state.get("volume_index", base_meta["volume_index"]),
                        "source_text": sub_state.get("source_text", ""),
                        "dialogue_density": base_meta.get("dialogue_density", 0.0),
                        "parent_id": cid,
                    }
                    _expand(sub_id, sub_meta)
            else:
                result.append(
                    {
                        "chunk_id": cid,
                        "volume_index": state.get("volume_index", base_meta["volume_index"]),
                        "source_text": state.get("source_text", base_meta["source_text"]),
                        "dialogue_density": base_meta.get("dialogue_density", 0.0),
                        "state": state,
                    }
                )

        for c in chunks_doc.get("chunks", []):
            _expand(c["chunk_id"], c)
        return result

    @staticmethod
    def _compact_glossary_for_llm(matched: List[Dict[str, Any]]) -> List[str]:
        """Strip engine-only matching flags and compress entries into compact strings for LLM payload."""
        compact: List[str] = []
        for entry in matched:
            src = str(entry.get("src") or "")
            dst = str(entry.get("dst") or "")
            if not src:
                continue
            info = str(entry.get("info") or "").strip()
            compact.append(f"{src}=>{dst}({info})" if info else f"{src}=>{dst}")
        return compact

    def _get_prev_context(
        self,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
        chunk_id: str,
        max_lines: int = 5,
        max_chars: int = 300,
    ) -> str:
        leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
        for idx, leaf in enumerate(leaves):
            if leaf["chunk_id"] == chunk_id:
                if idx == 0:
                    return ""
                prev_state = leaves[idx - 1]["state"]
                prev_text = prev_state.get("text", "")
                if not prev_text:
                    return ""
                non_empty = [ln for ln in prev_text.splitlines() if ln.strip()]
                snippet = "\n".join(non_empty[-max_lines:])
                if len(snippet) > max_chars:
                    snippet = snippet[-max_chars:]
                return snippet
        return ""

    def _get_chunk_source_text(
        self,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
        chunk_id: str,
    ) -> str:
        cp_entry = checkpoint.get("chunks", {}).get(chunk_id)
        if cp_entry and cp_entry.get("source_text"):
            return cp_entry["source_text"]
        for c in chunks_doc.get("chunks", []):
            if c["chunk_id"] == chunk_id:
                return c["source_text"]
        raise KeyError(f"Chunk not found: {chunk_id}")

    def _get_chunk_volume(
        self,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
        chunk_id: str,
    ) -> int:
        cp_entry = checkpoint.get("chunks", {}).get(chunk_id)
        if cp_entry and "volume_index" in cp_entry:
            return int(cp_entry["volume_index"])
        for c in chunks_doc.get("chunks", []):
            if c["chunk_id"] == chunk_id:
                return int(c["volume_index"])
        return 0

    def _chunk_display_index_map(
        self,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
    ) -> Dict[str, int]:
        """Return 1-based display index mapping {chunk_id: index} matching get_chunk_page."""
        leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
        return {str(lf["chunk_id"]): idx for idx, lf in enumerate(leaves, start=1)}

    def _write_pilot_preview(
        self,
        project_id: str,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
    ) -> Path:
        p = self._paths(project_id)
        pilot_ids = checkpoint.get("pilot_chunk_ids", [])
        idx_map = self._chunk_display_index_map(chunks_doc, checkpoint)
        lines = [f"# Pilot Preview — {project_id}\n"]
        for cid in pilot_ids:
            cid_str = str(cid)
            disp_idx = idx_map.get(cid_str)
            state = checkpoint.get("chunks", {}).get(cid_str, {})
            src = self._get_chunk_source_text(chunks_doc, checkpoint, cid_str)
            dst = state.get("text", "")
            heading = f"## Chunk #{disp_idx} (id: {cid_str}, " if disp_idx is not None else f"## Chunk #{cid_str} ("
            lines.append(f"{heading}status: {state.get('status')}, len_ratio: {state.get('len_ratio')})\n")
            lines.append("### 原文\n```text\n" + src.rstrip() + "\n```\n")
            lines.append("### 译文\n```text\n" + dst.rstrip() + "\n```\n")
        return atomic_write_text(p["pilot_preview"], "\n".join(lines))

    # --- Step 2: Pilot Step & Approve Pilot ---

    @staticmethod
    def _count_dialogue_lines(text: str) -> Tuple[int, int]:
        """Return (dialogue_lines, non_empty_lines) for deterministic pilot scoring."""
        lines = text.splitlines()
        total_lines = 0
        dlg_lines = 0
        in_quote = False
        stack: List[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            total_lines += 1
            next_line = lines[idx + 1] if idx + 1 < len(lines) else None
            is_dlg = (
                in_quote
                or any(q in stripped for q in ("「", "」", "『", "』", "“", "”"))
                or extract_speaker_from_line(line, next_line) is not None
            )
            if is_dlg:
                dlg_lines += 1
            _update_quote_stack(stripped, stack)
            in_quote = bool(stack)
        return dlg_lines, total_lines

    def _score_chunk_for_pilot(
        self,
        chunk: Dict[str, Any],
        glossary: List[Dict[str, Any]],
        target_chars: int = 3000,
    ) -> float:
        """Deterministic pure-Python pilot scorer combining dialogue ratio, unique speakers, glossary hits, and fullness."""
        text = str(chunk.get("source_text") or chunk.get("content") or "")
        char_count = int(chunk.get("char_count") or len(text))
        if char_count <= 0 or not text.strip():
            return -100.0

        dlg_lines, total_lines = self._count_dialogue_lines(text)
        dialogue_ratio = (dlg_lines / total_lines) if total_lines > 0 else float(chunk.get("dialogue_density", 0.0))

        speakers = chunk.get("speakers")
        if not isinstance(speakers, list):
            speakers = list(extract_speakers_with_counts(text).keys())
        unique_speakers = len({str(s).strip() for s in speakers if str(s).strip()})

        matched_glossary = match_glossary_for_chunk(text, glossary or [])
        glossary_hits = len(matched_glossary)

        eff_target = max(1, int(target_chars or 3000))
        base_score = (
            dialogue_ratio * 10.0
            + min(unique_speakers, 6) * 2.0
            + min(glossary_hits, 10) * 1.5
        )
        if char_count < 0.4 * eff_target:
            return round(base_score * 0.25 - 5.0, 4)
        fullness = min(1.0, char_count / eff_target)
        return round(base_score + fullness * 3.0, 4)

    def _select_pilot_chunks(
        self,
        all_chunks: List[Dict[str, Any]],
        glossary: List[Dict[str, Any]],
        target_chars: int,
        mode: str,
        count: int,
    ) -> List[Dict[str, Any]]:
        """Select k pilot chunks using 'representative' (stratified top-scored) or 'sequential' strategy."""
        n = len(all_chunks)
        k = max(1, min(int(count or 1), n))
        eff_mode = _normalize_pilot_mode(mode)
        if eff_mode == "sequential":
            return all_chunks[:k]

        scored: List[Tuple[float, int, Dict[str, Any]]] = [
            (self._score_chunk_for_pilot(c, glossary, target_chars), int(c["index"]), c)
            for c in all_chunks
        ]
        if k == 1:
            best = min(scored, key=lambda item: (-item[0], item[1]))
            return [best[2]]

        picked_indices: set[int] = set()
        selected: List[Dict[str, Any]] = []
        for seg_idx in range(k):
            lo = (seg_idx * n) // k
            hi = ((seg_idx + 1) * n) // k
            bucket = [scored[pos] for pos in range(lo, hi) if int(scored[pos][2]["index"]) not in picked_indices]
            if bucket:
                best = min(bucket, key=lambda item: (-item[0], item[1]))
                picked_indices.add(best[1])
                selected.append(best[2])

        if len(selected) < k:
            for _, idx_val, ch in sorted(scored, key=lambda item: (-item[0], item[1])):
                if idx_val not in picked_indices:
                    picked_indices.add(idx_val)
                    selected.append(ch)
                    if len(selected) >= k:
                        break

        return sorted(selected, key=lambda c: int(c["index"]))

    def pilot_step(
        self,
        project_id: str,
        chunk_id: Optional[str] = None,
        translated_text: Optional[str] = None,
        mode: Optional[str] = None,
        count: int = 3,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """Single-step piggyback pilot translation for 1-3 chunks."""
        with self._lock:
            ext_lock = self._check_external_lock_for_agent(project_id)
            if ext_lock is not None:
                return ext_lock
            p = self._paths(project_id)
            chunks_doc, checkpoint, rules = self._load_project_docs(project_id)
            all_chunks = chunks_doc.get("chunks", [])
            if not all_chunks:
                raise ValueError("Project has no chunks.")

            # Select pilot chunks if not set or reset requested
            if reset or not checkpoint.get("pilot_chunk_ids"):
                if reset:
                    for old_cid in list(checkpoint.get("pilot_chunk_ids") or []):
                        old_key = str(old_cid)
                        if old_key in checkpoint.get("chunks", {}):
                            if checkpoint["chunks"][old_key].get("status") != "done_external":
                                checkpoint["chunks"][old_key]["status"] = "pending"
                                checkpoint["chunks"][old_key]["text"] = ""
                                checkpoint["chunks"][old_key]["reason"] = ""
                    checkpoint["exemplar_chunk_id"] = ""
                    checkpoint["exemplar_manual"] = False
                    if p["exemplar_preview"].exists():
                        try:
                            p["exemplar_preview"].unlink()
                        except OSError:
                            pass

                raw_mode = mode if (mode is not None and str(mode).strip() != "") else self.get_launch_preset().get("pilot_mode", "representative")
                selected = self._select_pilot_chunks(
                    all_chunks=all_chunks,
                    glossary=rules.get("glossary", []),
                    target_chars=int(chunks_doc.get("target_chars") or 3000),
                    mode=str(raw_mode),
                    count=count,
                )
                checkpoint["pilot_chunk_ids"] = [c["chunk_id"] for c in selected]
                checkpoint["stage"] = "piloting"
                if reset:
                    for cid in checkpoint["pilot_chunk_ids"]:
                        if cid in checkpoint["chunks"]:
                            checkpoint["chunks"][cid]["status"] = "pending"
                            checkpoint["chunks"][cid]["text"] = ""
                            checkpoint["chunks"][cid]["reason"] = ""

            # Normalize chunk_id so empty string "" is treated identically to None
            norm_chunk_id = (
                str(chunk_id).strip()
                if chunk_id is not None and str(chunk_id).strip() != ""
                else None
            )

            # Record submitted pilot translation if provided
            last_eval = None
            if norm_chunk_id is not None and translated_text is not None:
                cid = norm_chunk_id
                src_text = self._get_chunk_source_text(chunks_doc, checkpoint, cid)
                ev = evaluate_translation(src_text, translated_text)
                status = "pilot_pending" if ev["status"] == "done" else ev["status"]
                entry = checkpoint["chunks"][cid]
                entry["status"] = status
                entry["text"] = translated_text
                entry["provider"] = "antigravity"
                entry["len_ratio"] = ev["len_ratio"]
                entry["reason"] = ev["reason"]
                entry["attempts"] = int(entry.get("attempts", 0)) + 1
                entry["updated_at"] = int(time.time())
                last_eval = {"chunk_id": cid, "status": status, "len_ratio": ev["len_ratio"]}
                if ev["reason"]:
                    last_eval["reason"] = ev["reason"]
                self._write_pilot_preview(project_id, chunks_doc, checkpoint)

            # Pick next pilot chunk
            next_cid = None
            for cid in checkpoint["pilot_chunk_ids"]:
                cid_str = str(cid)
                st = checkpoint["chunks"].get(cid_str, {}).get("status")
                if st not in ("pilot_pending", "done", "done_external"):
                    next_cid = cid_str
                    break

            if next_cid is None:
                self._agent_activity.pop(project_id, None)
                atomic_write_json(p["checkpoint"], checkpoint)
                preview_path = self._write_pilot_preview(project_id, chunks_doc, checkpoint)
                idx_map = self._chunk_display_index_map(chunks_doc, checkpoint)
                done_payload: Dict[str, Any] = {
                    "project_id": project_id,
                    "next_action": "pilot_ready_for_review",
                    "pilot_chunk_ids": checkpoint["pilot_chunk_ids"],
                    "pilot_display_indices": [idx_map.get(str(c)) for c in checkpoint["pilot_chunk_ids"]],
                    "pilot_preview_path": str(preview_path),
                }
                if last_eval is not None:
                    done_payload["last_eval"] = last_eval
                return done_payload

            now_ts = int(time.time())
            checkpoint["chunks"][next_cid]["status"] = "in_progress"
            checkpoint["chunks"][next_cid]["updated_at"] = now_ts
            self._agent_activity[project_id] = {
                "chunk_id": next_cid,
                "updated_at": now_ts,
            }
            atomic_write_json(p["checkpoint"], checkpoint)

            idx_map = self._chunk_display_index_map(chunks_doc, checkpoint)
            src_text = self._get_chunk_source_text(chunks_doc, checkpoint, next_cid)
            matched_glossary = self._compact_glossary_for_llm(
                match_glossary_for_chunk(src_text, rules.get("glossary", []))
            )
            prev_context = self._get_prev_context(chunks_doc, checkpoint, next_cid)
            res: Dict[str, Any] = {
                "project_id": project_id,
                "next_action": "translate_pilot",
                "chunk_id": next_cid,
                "display_index": idx_map.get(next_cid),
                "pilot_chunk_ids": checkpoint["pilot_chunk_ids"],
                "pilot_display_indices": [idx_map.get(str(c)) for c in checkpoint["pilot_chunk_ids"]],
                "source_text": src_text,
            }
            if matched_glossary:
                res["matched_glossary"] = matched_glossary
            if prev_context:
                res["prev_context"] = prev_context
            if last_eval is not None:
                res["last_eval"] = last_eval
            if norm_chunk_id is None or reset:
                res["style_guide_md"] = p["style_guide"].read_text(encoding="utf-8") if p["style_guide"].exists() else ""
                res["style_guide_path"] = str(p["style_guide"])
            return res

    def _auto_export_on_completion(
        self,
        project_id: str,
        leaves: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Auto-export to default project path once no pending/in_progress chunks remain."""
        p = self._paths(project_id)
        out_path = p["dir"] / f"{project_id}_translated.txt"
        done_count = sum(1 for lf in leaves if lf["state"].get("status") in ("done", "done_external"))
        abnormal_ids = [
            lf["chunk_id"]
            for lf in leaves
            if lf["state"].get("status") in ("refused", "blocked", "suspect")
        ]
        exp = self.export_text(
            project_id=project_id,
            output_path=out_path,
            include_anchors=True,
        )
        return {
            "auto_exported": True,
            "export_path": exp["output_path"],
            "exported_chars": exp["char_count"],
            "done_count": done_count,
            "abnormal_count": len(abnormal_ids),
            "abnormal_chunk_ids": abnormal_ids,
            "has_anchors": exp["anchored_chunks"] > 0,
        }

    def set_exemplar_chunk(self, project_id: str, chunk_id: str) -> Dict[str, Any]:
        """Manually lock a translated chunk (done/done_external/pilot_pending) as the project exemplar."""
        cid = str(chunk_id or "").strip()
        if not cid:
            raise ValueError("chunk_id cannot be empty.")
        with self._lock:
            p = self._paths(project_id)
            _, checkpoint, _ = self._load_project_docs(project_id)
            cp_chunks = checkpoint.get("chunks", {})
            if cid not in cp_chunks:
                raise ValueError(f"Chunk '{cid}' not found in project '{project_id}'.")
            entry = cp_chunks[cid]
            st = str(entry.get("status") or "")
            if st not in ("done", "done_external", "pilot_pending"):
                raise ValueError(f"Chunk '{cid}' status '{st}' cannot be set as exemplar (requires done/done_external/pilot_pending).")
            cleaned = str(entry.get("text") or "").strip()
            if not cleaned:
                raise ValueError(f"Chunk '{cid}' has empty translation.")

            checkpoint["exemplar_chunk_id"] = cid
            checkpoint["exemplar_manual"] = True
            atomic_write_json(p["checkpoint"], checkpoint)
            atomic_write_text(p["exemplar_preview"], cleaned)
            return {
                "saved": True,
                "project_id": project_id,
                "exemplar_chunk_id": cid,
                "exemplar_manual": True,
                "preview_path": str(p["exemplar_preview"]),
            }

    def _is_valid_exemplar_entry(self, checkpoint: Dict[str, Any], cid: str) -> bool:
        entry = (checkpoint.get("chunks") or {}).get(str(cid))
        if not isinstance(entry, dict):
            return False
        if str(entry.get("status") or "") not in ("done", "done_external", "pilot_pending"):
            return False
        return bool(str(entry.get("text") or "").strip())

    def approve_pilot(
        self,
        project_id: str,
        fetch_next: bool = False,
        exemplar_chunk_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Promote all pilot_pending chunks to done (zero waste), lock exemplar chunk, optionally fetch next or auto-export."""
        with self._lock:
            ext_lock = self._check_external_lock_for_agent(project_id)
            if ext_lock is not None:
                return ext_lock
            p = self._paths(project_id)
            chunks_doc, checkpoint, rules = self._load_project_docs(project_id)
            cp_chunks = checkpoint.get("chunks", {})

            valid_pilot_cids: List[str] = []
            for pcid in (checkpoint.get("pilot_chunk_ids") or []):
                s_cid = str(pcid)
                if self._is_valid_exemplar_entry(checkpoint, s_cid):
                    valid_pilot_cids.append(s_cid)

            promoted: List[str] = []
            now = int(time.time())
            for cid, entry in cp_chunks.items():
                if entry.get("status") == "pilot_pending":
                    entry["status"] = "done"
                    entry["updated_at"] = now
                    promoted.append(cid)

            # Lock exemplar chunk by priority: manual > single_pilot > auto_scored
            req_ex = str(exemplar_chunk_id or "").strip()
            existing_ex = str(checkpoint.get("exemplar_chunk_id") or "").strip()
            locked_ex_cid = ""
            ex_source = ""
            if req_ex:
                if not self._is_valid_exemplar_entry(checkpoint, req_ex):
                    raise ValueError(f"Requested exemplar_chunk_id '{req_ex}' is invalid or has no translation.")
                locked_ex_cid = req_ex
                checkpoint["exemplar_manual"] = True
                ex_source = "manual"
            elif checkpoint.get("exemplar_manual") and existing_ex and self._is_valid_exemplar_entry(checkpoint, existing_ex):
                locked_ex_cid = existing_ex
                ex_source = "manual"
            elif len(valid_pilot_cids) == 1:
                locked_ex_cid = valid_pilot_cids[0]
                checkpoint["exemplar_manual"] = False
                ex_source = "single_pilot"
            elif len(valid_pilot_cids) >= 2:
                chunk_map = {str(c["chunk_id"]): c for c in chunks_doc.get("chunks", [])}
                target_chars = int(chunks_doc.get("target_chars") or 3000)
                glossary = rules.get("glossary", [])
                best_pair = None
                for vcid in valid_pilot_cids:
                    ch_meta = chunk_map.get(vcid) or {
                        "chunk_id": vcid,
                        "index": int(vcid) if vcid.isdigit() else 0,
                        "source_text": self._get_chunk_source_text(chunks_doc, checkpoint, vcid),
                    }
                    sc = self._score_chunk_for_pilot(ch_meta, glossary, target_chars)
                    idx_num = int(ch_meta.get("index", 0))
                    cand = (-sc, idx_num, vcid)
                    if best_pair is None or cand < best_pair:
                        best_pair = cand
                if best_pair is not None:
                    locked_ex_cid = best_pair[2]
                    checkpoint["exemplar_manual"] = False
                    ex_source = "auto_scored"

            if locked_ex_cid:
                checkpoint["exemplar_chunk_id"] = locked_ex_cid
                ex_text = str(cp_chunks[locked_ex_cid].get("text") or "").strip()
                if ex_text:
                    atomic_write_text(p["exemplar_preview"], ex_text)

            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            pending_leaves = [lf for lf in leaves if lf["state"].get("status") in ("pending", "retry_pending")]
            in_progress_leaves = [lf for lf in leaves if lf["state"].get("status") == "in_progress"]
            remaining_pending = len(pending_leaves) + len(in_progress_leaves)
            next_volume_index = int(pending_leaves[0]["volume_index"]) if pending_leaves else None

            all_done = all(lf["state"].get("status") in ("done", "done_external") for lf in leaves)
            checkpoint["stage"] = "completed" if all_done else "pilot_approved"

            idx_map = {str(lf["chunk_id"]): idx for idx, lf in enumerate(leaves, start=1)}
            res: Dict[str, Any] = {
                "project_id": project_id,
                "promoted_chunk_ids": promoted,
                "exemplar_chunk_id": locked_ex_cid,
                "exemplar_display_index": idx_map.get(locked_ex_cid) if locked_ex_cid else None,
                "exemplar_selection_source": ex_source,
                "stage": checkpoint["stage"],
                "total_chunks": len(leaves),
                "remaining_pending_count": remaining_pending,
                "next_volume_index": next_volume_index,
            }

            if remaining_pending == 0:
                self._agent_activity.pop(project_id, None)
                atomic_write_json(p["checkpoint"], checkpoint)
                res.update(self._auto_export_on_completion(project_id, leaves))
                return res

            if fetch_next and pending_leaves:
                next_leaf = pending_leaves[0]
                next_cid = next_leaf["chunk_id"]
                next_state = checkpoint["chunks"][next_cid]
                next_state["status"] = "in_progress"
                next_state["updated_at"] = now
                checkpoint["stage"] = "running"
                self._agent_activity[project_id] = {
                    "chunk_id": next_cid,
                    "updated_at": now,
                }
                atomic_write_json(p["checkpoint"], checkpoint)

                src_text = next_leaf["source_text"]
                matched_glossary = self._compact_glossary_for_llm(
                    match_glossary_for_chunk(src_text, rules.get("glossary", []))
                )
                prev_context = self._get_prev_context(chunks_doc, checkpoint, next_cid)
                res["stage"] = "running"
                res["next_action"] = "translate"
                res["chunk_id"] = next_cid
                res["display_index"] = idx_map.get(next_cid)
                res["volume_index"] = int(next_leaf["volume_index"])
                res["source_text"] = src_text
                if matched_glossary:
                    res["matched_glossary"] = matched_glossary
                if prev_context:
                    res["prev_context"] = prev_context
                if next_state.get("harmless_hint"):
                    res["harmless_hint"] = True
                return res

            self._agent_activity.pop(project_id, None)
            atomic_write_json(p["checkpoint"], checkpoint)
            return res

    # --- Step 3: Single-Track Volume Relay (translate_step) ---

    @staticmethod
    def _best_dialogue_window_start(lines: List[str], max_chars: int) -> int:
        """Find starting line index maximizing dialogue density within a max_chars line window."""
        n = len(lines)
        if n <= 1:
            return 0
        best_score = -1.0
        best_start = 0
        for start in range(n):
            acc_len = 0
            dlg = 0
            cnt = 0
            for pos in range(start, n):
                ln = lines[pos]
                add_len = len(ln) + (1 if pos > start else 0)
                if pos > start and acc_len + add_len > max_chars:
                    break
                acc_len += add_len
                if ln.strip():
                    cnt += 1
                    nxt = lines[pos + 1] if pos + 1 < n else None
                    if (
                        any(q in ln for q in ("「", "」", "『", "』", "“", "”"))
                        or extract_speaker_from_line(ln, nxt) is not None
                    ):
                        dlg += 1
            if cnt == 0:
                continue
            score = dlg * 2.0 + (dlg / cnt) * 3.0 + min(acc_len, max_chars) / max(1, max_chars)
            if score > best_score:
                best_score = score
                best_start = start
        return best_start

    @staticmethod
    def _slice_lines_within_limit(lines: List[str], start: int, max_chars: int) -> Tuple[str, int]:
        """Join complete lines starting at `start` up to `max_chars`; return (text, line_count)."""
        if not lines:
            return "", 0
        s = max(0, min(start, len(lines) - 1))
        picked: List[str] = []
        cur_len = 0
        for pos in range(s, len(lines)):
            ln = lines[pos]
            add_len = len(ln) + (1 if picked else 0)
            if picked and cur_len + add_len > max_chars:
                break
            picked.append(ln)
            cur_len += add_len
        out = "\n".join(picked)
        if len(out) > max_chars:
            out = out[:max_chars]
        return out, len(picked)

    def _build_compact_exemplar_for_agent(
        self,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
        max_chars: int = 1400,
    ) -> Optional[Dict[str, Any]]:
        """Build line-aligned compact exemplar excerpt for first-turn subagent injection."""
        ex_cid = str(checkpoint.get("exemplar_chunk_id") or "").strip()
        if not ex_cid:
            return None
        entry = (checkpoint.get("chunks") or {}).get(ex_cid)
        if not isinstance(entry, dict):
            return None
        dst_text = str(entry.get("text") or "").strip()
        if not dst_text:
            return None
        src_text = self._get_chunk_source_text(chunks_doc, checkpoint, ex_cid).strip()
        if not src_text:
            return None

        if len(src_text) <= max_chars and len(dst_text) <= max_chars:
            return {
                "chunk_id": ex_cid,
                "source_excerpt": src_text,
                "translated_excerpt": dst_text,
                "truncated": False,
            }

        src_lines = src_text.splitlines()
        dst_lines = dst_text.splitlines()
        start_src = self._best_dialogue_window_start(src_lines, max_chars)

        if len(src_lines) == len(dst_lines) and len(src_lines) > 0:
            s_picked: List[str] = []
            d_picked: List[str] = []
            s_len = 0
            d_len = 0
            for pos in range(start_src, len(src_lines)):
                sl = src_lines[pos]
                dl = dst_lines[pos]
                add_s = len(sl) + (1 if s_picked else 0)
                add_d = len(dl) + (1 if d_picked else 0)
                if s_picked and (s_len + add_s > max_chars or d_len + add_d > max_chars):
                    break
                s_picked.append(sl)
                d_picked.append(dl)
                s_len += add_s
                d_len += add_d
            src_out = "\n".join(s_picked)[:max_chars]
            dst_out = "\n".join(d_picked)[:max_chars]
        else:
            src_out, _ = self._slice_lines_within_limit(src_lines, start_src, max_chars)
            ratio = start_src / max(1, len(src_lines))
            start_dst = min(max(0, int(round(ratio * len(dst_lines)))), max(0, len(dst_lines) - 1))
            dst_out, _ = self._slice_lines_within_limit(dst_lines, start_dst, max_chars)

        return {
            "chunk_id": ex_cid,
            "source_excerpt": src_out,
            "translated_excerpt": dst_out,
            "truncated": True,
        }

    def _record_agent_audit_step(
        self,
        checkpoint: Dict[str, Any],
        volume_index: int,
        *,
        is_first_call: bool,
        prefix_chars: int = 0,
        submitted_src_chars: int = 0,
        submitted_dst_chars: int = 0,
        now_ts: Optional[int] = None,
    ) -> None:
        """Update Scheme-A deterministic per-volume agent_audit telemetry in checkpoint."""
        ts = int(now_ts if now_ts is not None else time.time())
        audit = checkpoint.setdefault("agent_audit", {})
        volumes = audit.setdefault("volumes", {})
        vkey = str(int(volume_index))
        vol = volumes.get(vkey)
        if not isinstance(vol, dict):
            vol = {
                "volume_index": int(volume_index),
                "started_at": ts,
                "finished_at": ts,
                "prefix_chars": 0,
                "step_calls": 0,
                "chunk_count": 0,
                "source_chars": 0,
                "translated_chars": 0,
            }
            volumes[vkey] = vol
        if not vol.get("started_at"):
            vol["started_at"] = ts
        if is_first_call and prefix_chars > 0:
            vol["prefix_chars"] = max(int(vol.get("prefix_chars") or 0), int(prefix_chars))
        vol["step_calls"] = int(vol.get("step_calls") or 0) + 1
        if submitted_src_chars > 0 or submitted_dst_chars > 0:
            vol["chunk_count"] = int(vol.get("chunk_count") or 0) + 1
            vol["source_chars"] = int(vol.get("source_chars") or 0) + int(submitted_src_chars)
            vol["translated_chars"] = int(vol.get("translated_chars") or 0) + int(submitted_dst_chars)
        vol["finished_at"] = max(int(vol.get("finished_at") or ts), ts)

        # Deterministic Scheme-A token estimates
        n_calls = max(1, int(vol["step_calls"]))
        p_chars = int(vol.get("prefix_chars") or 0)
        prefix_tok = max(0, int(round(p_chars * 0.7)))
        done_cnt = max(0, int(vol["chunk_count"]))
        total_body_chars = int(vol["source_chars"]) + int(vol["translated_chars"])
        avg_turn_tok = int(round((total_body_chars * 0.75) / done_cnt)) if done_cnt > 0 else 2200
        vol["estimated_peak_context_tokens"] = prefix_tok + n_calls * avg_turn_tok
        vol["estimated_total_input_tokens"] = n_calls * prefix_tok + avg_turn_tok * n_calls * (n_calls + 1) // 2
        vol["estimated_output_tokens"] = int(round(int(vol["translated_chars"]) * 0.75))
        vol["duration_sec"] = max(0, int(vol["finished_at"]) - int(vol["started_at"]))

    def translate_step(
        self,
        project_id: str,
        volume_index: int = 0,
        chunk_id: Optional[str] = None,
        translated_text: Optional[str] = None,
        include_style_guide: bool = True,
    ) -> Dict[str, Any]:
        """Piggyback step: commit previous chunk translation and dispatch next pending chunk in volume."""
        with self._lock:
            ext_lock = self._check_external_lock_for_agent(project_id)
            if ext_lock is not None:
                return ext_lock
            p = self._paths(project_id)
            chunks_doc, checkpoint, rules = self._load_project_docs(project_id)

            if checkpoint.get("stage") in ("init", "rules_ready", "pilot_approved"):
                checkpoint["stage"] = "running"

            norm_chunk_id = (
                str(chunk_id).strip()
                if chunk_id is not None and str(chunk_id).strip() != ""
                else None
            )

            last_eval = None
            submitted_src_chars = 0
            submitted_dst_chars = 0
            if norm_chunk_id is not None and translated_text is not None:
                cid = norm_chunk_id
                src_text = self._get_chunk_source_text(chunks_doc, checkpoint, cid)
                submitted_src_chars = len(src_text)
                submitted_dst_chars = len(translated_text)
                ev = evaluate_translation(src_text, translated_text)
                entry = checkpoint["chunks"][cid]
                entry["status"] = ev["status"]
                entry["text"] = translated_text
                entry["provider"] = "antigravity"
                entry["len_ratio"] = ev["len_ratio"]
                entry["reason"] = ev["reason"]
                entry["attempts"] = int(entry.get("attempts", 0)) + 1
                entry["updated_at"] = int(time.time())
                last_eval = {
                    "chunk_id": cid,
                    "status": ev["status"],
                    "len_ratio": ev["len_ratio"],
                }
                if ev["reason"]:
                    last_eval["reason"] = ev["reason"]

            now_ts = int(time.time())
            is_first_call = norm_chunk_id is None and include_style_guide
            guide_text_for_first = ""
            exemplar_payload: Optional[Dict[str, Any]] = None
            prefix_chars = 0
            if is_first_call:
                guide_text_for_first = p["style_guide"].read_text(encoding="utf-8") if p["style_guide"].exists() else ""
                exemplar_payload = self._build_compact_exemplar_for_agent(chunks_doc, checkpoint)
                prefix_chars = len(guide_text_for_first)
                if exemplar_payload is not None:
                    prefix_chars += len(exemplar_payload["source_excerpt"]) + len(exemplar_payload["translated_excerpt"])

            self._record_agent_audit_step(
                checkpoint,
                volume_index,
                is_first_call=is_first_call,
                prefix_chars=prefix_chars,
                submitted_src_chars=submitted_src_chars,
                submitted_dst_chars=submitted_dst_chars,
                now_ts=now_ts,
            )

            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            vol_leaves = [lf for lf in leaves if int(lf["volume_index"]) == int(volume_index)]
            next_leaf = next(
                (lf for lf in vol_leaves if lf["state"].get("status") in ("pending", "retry_pending")),
                None,
            )

            if next_leaf is None:
                all_done = all(lf["state"].get("status") in ("done", "done_external") for lf in leaves)
                if all_done:
                    checkpoint["stage"] = "completed"
                self._agent_activity.pop(project_id, None)
                atomic_write_json(p["checkpoint"], checkpoint)
                vol_counts: Dict[str, int] = {}
                for lf in vol_leaves:
                    st = lf["state"].get("status", "unknown")
                    vol_counts[st] = vol_counts.get(st, 0) + 1
                remaining_pending = sum(
                    1
                    for lf in leaves
                    if lf["state"].get("status") in ("pending", "retry_pending", "in_progress")
                )
                done_res: Dict[str, Any] = {
                    "project_id": project_id,
                    "volume_index": volume_index,
                    "next_action": "volume_done",
                    "volume_stats": vol_counts,
                    "project_stage": checkpoint["stage"],
                    "remaining_pending_count": remaining_pending,
                    "last_eval": last_eval,
                }
                if remaining_pending == 0:
                    done_res.update(self._auto_export_on_completion(project_id, leaves))
                return done_res

            next_cid = next_leaf["chunk_id"]
            next_state = checkpoint["chunks"][next_cid]
            next_state["status"] = "in_progress"
            next_state["updated_at"] = now_ts
            self._agent_activity[project_id] = {
                "chunk_id": next_cid,
                "updated_at": now_ts,
            }
            atomic_write_json(p["checkpoint"], checkpoint)

            src_text = next_leaf["source_text"]
            matched_glossary = self._compact_glossary_for_llm(
                match_glossary_for_chunk(src_text, rules.get("glossary", []))
            )
            prev_context = self._get_prev_context(chunks_doc, checkpoint, next_cid)
            done_in_vol = sum(1 for lf in vol_leaves if lf["state"].get("status") in ("done", "done_external"))

            idx_map = self._chunk_display_index_map(chunks_doc, checkpoint)
            res: Dict[str, Any] = {
                "project_id": project_id,
                "volume_index": volume_index,
                "next_action": "translate",
                "chunk_id": next_cid,
                "display_index": idx_map.get(next_cid),
                "source_text": src_text,
                "volume_progress": f"{done_in_vol}/{len(vol_leaves)}",
            }
            if matched_glossary:
                res["matched_glossary"] = matched_glossary
            if prev_context:
                res["prev_context"] = prev_context
            if next_state.get("harmless_hint"):
                res["harmless_hint"] = True
            if last_eval is not None:
                res["last_eval"] = last_eval
            if is_first_call:
                res["style_guide_md"] = guide_text_for_first
                res["style_guide_path"] = str(p["style_guide"])
                if exemplar_payload is not None:
                    res["exemplar"] = exemplar_payload
            return res

    # --- Status, Self-Healing & Job Listing ---

    def heal_in_progress_chunks(self, project_id: str) -> List[str]:
        """Convert lingering in_progress chunks (from host safety truncation) to blocked."""
        with self._lock:
            p = self._paths(project_id)
            _, checkpoint, _ = self._load_project_docs(project_id)
            healed: List[str] = []
            now = int(time.time())
            for cid, entry in checkpoint.get("chunks", {}).items():
                if entry.get("status") == "in_progress":
                    entry["status"] = "blocked"
                    entry["reason"] = "Interrupted while in_progress (possible host safety filter truncation)."
                    entry["updated_at"] = now
                    healed.append(cid)
            if healed:
                atomic_write_json(p["checkpoint"], checkpoint)
            return healed

    def get_status(self, project_id: str, heal_stalled: bool = True) -> Dict[str, Any]:
        """Return compact project & volume status summary; optionally heals stalled in_progress chunks."""
        with self._lock:
            healed = self.heal_in_progress_chunks(project_id) if heal_stalled else []
            chunks_doc, checkpoint, rules = self._load_project_docs(project_id)
            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)

            status_counts: Dict[str, int] = {}
            volumes: Dict[int, Dict[str, Any]] = {}
            abnormal_chunks: List[Dict[str, Any]] = []
            retry_pending_ids: List[str] = []

            for lf in leaves:
                st = lf["state"].get("status", "pending")
                status_counts[st] = status_counts.get(st, 0) + 1
                v_idx = int(lf["volume_index"])
                if v_idx not in volumes:
                    volumes[v_idx] = {"volume_index": v_idx, "total": 0, "done": 0, "pending": 0, "abnormal": 0}
                volumes[v_idx]["total"] += 1
                if st in ("done", "done_external"):
                    volumes[v_idx]["done"] += 1
                elif st in ("pending", "retry_pending"):
                    volumes[v_idx]["pending"] += 1
                    if st == "retry_pending":
                        retry_pending_ids.append(lf["chunk_id"])
                elif st in ("refused", "blocked", "suspect"):
                    volumes[v_idx]["abnormal"] += 1
                    abnormal_chunks.append(
                        {
                            "chunk_id": lf["chunk_id"],
                            "volume_index": v_idx,
                            "status": st,
                            "len_ratio": lf["state"].get("len_ratio", 0.0),
                            "reason": lf["state"].get("reason", ""),
                        }
                    )

            total = len(leaves)
            done_total = status_counts.get("done", 0) + status_counts.get("done_external", 0)
            progress_pct = round((done_total / total) * 100.0, 2) if total else 0.0

            return {
                "project_id": project_id,
                "job_mode": self._infer_job_mode(checkpoint),
                "source_path": chunks_doc.get("source_path", ""),
                "stage": checkpoint.get("stage", "init"),
                "guide_source": rules.get("guide_source", "auto_generated"),
                "work_project_id": str(rules.get("work_project_id") or ""),
                "total_chars": chunks_doc.get("total_chars", 0),
                "total_chunks": total,
                "done_chunks": done_total,
                "progress_pct": progress_pct,
                "status_counts": status_counts,
                "healed_blocked_ids": healed,
                "retry_pending_ids": retry_pending_ids,
                "exemplar_chunk_id": str(checkpoint.get("exemplar_chunk_id") or ""),
                "volumes": [volumes[k] for k in sorted(volumes.keys())],
                "abnormal_chunks": abnormal_chunks,
            }

    def _resolve_job_dir_strict(self, project_id: str) -> Path:
        """Strictly resolve a job directory inside self.jobs_dir, rejecting path traversal."""
        raw = str(project_id or "").strip()
        if not raw or "/" in raw or "\\" in raw or ".." in raw or "\x00" in raw or raw in (".", ".."):
            raise ValueError(f"Invalid project_id: {project_id!r}")
        root = self.jobs_dir.resolve()
        target = (root / raw).resolve()
        if target == root or root not in target.parents:
            raise ValueError(f"Path escapes jobs root directory: {project_id!r}")
        return target

    @staticmethod
    def _calc_dir_size_bytes(directory: Path) -> int:
        total = 0
        try:
            for item in directory.rglob("*"):
                if item.is_file():
                    try:
                        total += item.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass
        return total

    @staticmethod
    def _resolve_display_name(
        checkpoint: Optional[Dict[str, Any]],
        project_id: str,
        chunks_doc: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Resolve human-readable display name from checkpoint/source_path with project_id fallback."""
        if isinstance(checkpoint, dict):
            dn = str(checkpoint.get("display_name") or "").strip()
            if dn:
                return dn
            cp_src = str(checkpoint.get("source_path") or "").strip()
            if cp_src:
                stem = Path(cp_src).stem.strip()
                if stem:
                    return stem
        if isinstance(chunks_doc, dict):
            ch_src = str(chunks_doc.get("source_path") or "").strip()
            if ch_src:
                stem = Path(ch_src).stem.strip()
                if stem:
                    return stem
        return str(project_id or "")

    def list_jobs(self) -> List[Dict[str, Any]]:
        """List all projects stored in PLUGIN_DATA/jobs/, sorted by updated_at desc."""
        with self._lock:
            jobs: List[Dict[str, Any]] = []
            if not self.jobs_dir.exists():
                return jobs
            work_name_cache: Dict[str, str] = {}
            try:
                for wp in self.list_work_projects():
                    work_name_cache[str(wp.get("id") or "")] = str(wp.get("name") or "")
            except Exception:
                pass

            for child in self.jobs_dir.iterdir():
                if not child.is_dir():
                    continue
                cp_path = child / "checkpoint.json"
                if not cp_path.exists():
                    continue
                try:
                    summary = self.get_status(child.name, heal_stalled=False)
                    chunks_doc = read_json(child / "chunks.json", default={}) or {}
                    checkpoint = read_json(cp_path, default={}) or {}
                    rules = read_json(child / "rules.json", default={}) or {}

                    src_path = str(chunks_doc.get("source_path") or checkpoint.get("source_path") or "")
                    file_name = Path(src_path).name if src_path else child.name
                    work_pid = str(rules.get("work_project_id") or "")
                    work_project_name = work_name_cache.get(work_pid, work_pid) if work_pid else ""

                    status_counts = summary.get("status_counts") or {}
                    done_count = int(status_counts.get("done", 0)) + int(status_counts.get("done_external", 0))
                    abnormal_count = len(summary.get("abnormal_chunks") or [])
                    total_chars = int(chunks_doc.get("total_chars", 0))
                    cache_size_bytes = self._calc_dir_size_bytes(child)

                    updated_at = int(cp_path.stat().st_mtime)
                    for entry in (checkpoint.get("chunks") or {}).values():
                        if isinstance(entry, dict):
                            ts = int(entry.get("updated_at") or 0)
                            if ts > updated_at:
                                updated_at = ts

                    has_export = any(
                        f.is_file() and (f.name.endswith("_translated.txt") or f.name.endswith("_exported.txt"))
                        for f in child.iterdir()
                    )

                    summary.update(
                        {
                            "job_mode": self._infer_job_mode(checkpoint),
                            "display_name": self._resolve_display_name(checkpoint, child.name, chunks_doc),
                            "file_name": file_name,
                            "work_project_name": work_project_name,
                            "done_count": done_count,
                            "abnormal_count": abnormal_count,
                            "total_chars": total_chars,
                            "cache_size_bytes": cache_size_bytes,
                            "updated_at": updated_at,
                            "has_export": has_export,
                        }
                    )
                    jobs.append(summary)
                except Exception:
                    continue

            jobs.sort(key=lambda j: (int(j.get("updated_at") or 0), str(j.get("project_id") or "")), reverse=True)
            return jobs

    def open_job_dir(
        self,
        project_id: Optional[str] = None,
        open_root: bool = False,
    ) -> Dict[str, Any]:
        """Open a job cache directory (or jobs root) in the OS file explorer (non-blocking)."""
        root = self.jobs_dir.resolve()
        if open_root:
            root.mkdir(parents=True, exist_ok=True)
            target = root
        else:
            if not project_id:
                raise ValueError("open_job_dir requires project_id when open_root is false.")
            target = self._resolve_job_dir_strict(project_id)
            if not target.is_dir():
                try:
                    alt = self._job_dir(project_id).resolve()
                    if alt != root and root in alt.parents and alt.is_dir():
                        target = alt
                except ValueError:
                    pass
            if not target.is_dir():
                raise FileNotFoundError(f"Job directory not found: {project_id}")

        if os.name == "nt" or sys.platform == "win32":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])

        return {
            "opened": True,
            "path": str(target),
            "open_root": bool(open_root),
            "project_id": "" if open_root else str(project_id or ""),
        }

    def delete_job(
        self,
        project_id: Optional[str] = None,
        delete_all: bool = False,
    ) -> Dict[str, Any]:
        """Delete one job cache directory or clear all job cache directories under jobs_dir."""
        with self._lock:
            root = self.jobs_dir.resolve()
            deleted_ids: List[str] = []
            if delete_all:
                for tid, st in list(self._bg_tasks.items()):
                    if st.get("status") in ("running", "pausing"):
                        ev = self._bg_cancel_events.get(tid)
                        if ev is not None:
                            ev.set()
                        st["cancel_requested"] = True
                        st["status"] = "cancelled"
                        st["phase"] = "cancelled"
                if root.exists():
                    for child in list(root.iterdir()):
                        resolved = child.resolve()
                        if child.is_dir() and resolved != root and root in resolved.parents:
                            shutil.rmtree(resolved)
                            deleted_ids.append(child.name)
                self._agent_activity.clear()
                return {
                    "deleted": bool(deleted_ids),
                    "delete_all": True,
                    "deleted_ids": deleted_ids,
                    "deleted_count": len(deleted_ids),
                    "remaining": len(self.list_jobs()),
                }

            if not project_id:
                raise ValueError("delete_job requires project_id when delete_all is false.")
            target = self._resolve_job_dir_strict(project_id)
            if not target.is_dir():
                try:
                    alt = self._job_dir(project_id).resolve()
                    if alt != root and root in alt.parents and alt.is_dir():
                        target = alt
                except ValueError:
                    pass
            match_pids = {str(project_id), target.name}
            for tid, st in list(self._bg_tasks.items()):
                if str(st.get("project_id") or "") in match_pids and st.get("status") in ("running", "pausing"):
                    ev = self._bg_cancel_events.get(tid)
                    if ev is not None:
                        ev.set()
                    st["cancel_requested"] = True
                    st["status"] = "cancelled"
                    st["phase"] = "cancelled"
            if target.is_dir():
                shutil.rmtree(target)
                deleted_ids.append(target.name)
            for mp in match_pids:
                self._agent_activity.pop(mp, None)
            return {
                "deleted": bool(deleted_ids),
                "delete_all": False,
                "deleted_ids": deleted_ids,
                "deleted_count": len(deleted_ids),
                "remaining": len(self.list_jobs()),
            }

    @staticmethod
    def _parse_ledger_ts(rec: Dict[str, Any]) -> Optional[float]:
        """Parse timestamp (ms or s) or ISO created_at from a ledger call record into Unix seconds."""
        raw_ts = rec.get("timestamp")
        if isinstance(raw_ts, (int, float)) and raw_ts > 0:
            val = float(raw_ts)
            return val / 1000.0 if val > 1e11 else val
        created_at = str(rec.get("created_at") or "").strip()
        if created_at:
            try:
                return datetime.fromisoformat(created_at.replace("Z", "+00:00")).timestamp()
            except ValueError:
                return None
        return None

    def _collect_antigravity_ledger_audit(
        self,
        project_id: str,
        checkpoint: Dict[str, Any],
        agy_root: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Build hybrid per-volume agent_audit combining Scheme-A estimates with read-only local ledger upgrades."""
        audit_doc = checkpoint.get("agent_audit") if isinstance(checkpoint, dict) else {}
        est_vols = (audit_doc.get("volumes") if isinstance(audit_doc, dict) else {}) or {}
        if not isinstance(est_vols, dict):
            est_vols = {}

        root = agy_root if agy_root is not None else getattr(self, "_agy_root_override", None)
        if root is None:
            root = Path.home() / ".gemini" / "antigravity"
        else:
            root = Path(root)

        ledger_by_vol: Dict[int, Dict[str, Any]] = {}
        try:
            brain_dir = root / "brain"
            ledgers_dir = root / "account_ledgers"
            if brain_dir.is_dir() and ledgers_dir.is_dir():
                vol_re = re.compile(r"Volume\s+(\d+)\s+Translator", re.IGNORECASE)
                short_tag = f"[{project_id[:12]}]"
                # candidates_by_vol[v_idx] = list of (cascade_id, is_tagged)
                candidates_by_vol: Dict[int, List[Tuple[str, bool]]] = {}
                all_cids: set[str] = set()

                for sf in brain_dir.glob("*/.system_generated/subagents/*.json"):
                    try:
                        sdoc = json.loads(sf.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if not isinstance(sdoc, dict):
                        continue
                    cid = str(sdoc.get("conversationId") or sf.stem).strip()
                    if not cid:
                        continue
                    desc_obj = sdoc.get("subagentDescriptor")
                    desc_text = (
                        desc_obj
                        if isinstance(desc_obj, str)
                        else json.dumps(desc_obj, ensure_ascii=False)
                    )
                    m = vol_re.search(desc_text)
                    if not m:
                        continue
                    v_idx = int(m.group(1))
                    is_tagged = (short_tag in desc_text) or (project_id in desc_text)
                    candidates_by_vol.setdefault(v_idx, []).append((cid, is_tagged))
                    all_cids.add(cid)

                if all_cids:
                    calls_by_cid: Dict[str, List[Dict[str, Any]]] = {}
                    for lf in sorted(ledgers_dir.glob("acct_*.json")):
                        try:
                            ldoc = json.loads(lf.read_text(encoding="utf-8"))
                        except Exception:
                            continue
                        if not isinstance(ldoc, dict):
                            continue
                        calls = ldoc.get("calls")
                        if not isinstance(calls, dict):
                            continue
                        for rec in calls.values():
                            if not isinstance(rec, dict):
                                continue
                            if rec.get("isEstimated") is not False:
                                continue
                            rcid = str(rec.get("cascadeId") or "").strip()
                            if rcid in all_cids:
                                calls_by_cid.setdefault(rcid, []).append(rec)

                    for v_idx, cand_list in candidates_by_vol.items():
                        tagged_rows: List[Dict[str, Any]] = []
                        for cid, is_tagged in cand_list:
                            if is_tagged and cid in calls_by_cid:
                                tagged_rows.extend(calls_by_cid[cid])

                        chosen_rows = tagged_rows
                        if not chosen_rows:
                            est_info = est_vols.get(str(v_idx))
                            if isinstance(est_info, dict) and est_info.get("started_at"):
                                win_lo = float(est_info["started_at"]) - 60.0
                                win_hi = float(est_info.get("finished_at") or est_info["started_at"]) + 180.0
                                for cid, is_tagged in cand_list:
                                    if is_tagged or cid not in calls_by_cid:
                                        continue
                                    rows = calls_by_cid[cid]
                                    ts_list = [t for t in (self._parse_ledger_ts(r) for r in rows) if t is not None]
                                    if ts_list and all(win_lo <= t <= win_hi for t in ts_list):
                                        chosen_rows.extend(rows)

                        if chosen_rows:
                            in_tok = sum(int(r.get("inputTokens") or 0) for r in chosen_rows)
                            cache_tok = sum(int(r.get("cacheReadTokens") or 0) for r in chosen_rows)
                            out_tok = sum(int(r.get("outputTokens") or 0) for r in chosen_rows)
                            think_tok = sum(int(r.get("thinkingTokens") or 0) for r in chosen_rows)
                            tot_tok = sum(int(r.get("totalTokens") or 0) for r in chosen_rows)
                            if tot_tok <= 0:
                                tot_tok = in_tok + cache_tok + out_tok + think_tok
                            peak_ctx = max(
                                int(r.get("inputTokens") or 0) + int(r.get("cacheReadTokens") or 0)
                                for r in chosen_rows
                            )
                            denom = in_tok + cache_tok
                            hit_rate = round(cache_tok / denom, 4) if denom > 0 else 0.0
                            cost_usd = round(sum(float(r.get("costUSD") or 0.0) for r in chosen_rows), 6)
                            ts_vals = [t for t in (self._parse_ledger_ts(r) for r in chosen_rows) if t is not None]
                            sum_dur = sum(float(r.get("durationSec") or 0.0) for r in chosen_rows)
                            span_dur = (max(ts_vals) - min(ts_vals)) if len(ts_vals) >= 2 else 0.0
                            dur_sec = round(max(span_dur, sum_dur), 1)
                            model_label = ""
                            for r in reversed(chosen_rows):
                                ml = str(r.get("modelLabel") or r.get("model") or "").strip()
                                if ml:
                                    model_label = ml
                                    break
                            ledger_by_vol[v_idx] = {
                                "model_label": model_label or "Antigravity Subagent",
                                "call_count": len(chosen_rows),
                                "peak_context_tokens": peak_ctx,
                                "input_tokens": in_tok,
                                "cache_read_tokens": cache_tok,
                                "cache_hit_rate": hit_rate,
                                "output_tokens": out_tok,
                                "thinking_tokens": think_tok,
                                "total_tokens": tot_tok,
                                "cost_usd": cost_usd,
                                "duration_sec": dur_sec,
                            }
        except Exception:
            ledger_by_vol = {}

        all_v_indices = sorted(
            {int(k) for k in est_vols.keys() if str(k).lstrip("-").isdigit()}
            | set(ledger_by_vol.keys())
        )
        volumes_out: List[Dict[str, Any]] = []
        for v_idx in all_v_indices:
            est = est_vols.get(str(v_idx)) if isinstance(est_vols.get(str(v_idx)), dict) else {}
            led = ledger_by_vol.get(v_idx)
            chunk_cnt = int(est.get("chunk_count") or 0)
            if led is not None:
                volumes_out.append(
                    {
                        "volume_index": v_idx,
                        "source": "ledger",
                        "model_label": led["model_label"],
                        "chunk_count": chunk_cnt,
                        "call_count": led["call_count"],
                        "peak_context_tokens": led["peak_context_tokens"],
                        "input_tokens": led["input_tokens"],
                        "cache_read_tokens": led["cache_read_tokens"],
                        "cache_hit_rate": led["cache_hit_rate"],
                        "output_tokens": led["output_tokens"],
                        "thinking_tokens": led["thinking_tokens"],
                        "total_tokens": led["total_tokens"],
                        "cost_usd": led["cost_usd"],
                        "duration_sec": led["duration_sec"],
                    }
                )
            elif est:
                est_in = int(est.get("estimated_total_input_tokens") or 0)
                est_out = int(est.get("estimated_output_tokens") or 0)
                volumes_out.append(
                    {
                        "volume_index": v_idx,
                        "source": "estimated",
                        "model_label": "估算（本地模型）",
                        "chunk_count": chunk_cnt,
                        "call_count": int(est.get("step_calls") or 0),
                        "peak_context_tokens": int(est.get("estimated_peak_context_tokens") or 0),
                        "input_tokens": est_in,
                        "cache_read_tokens": 0,
                        "cache_hit_rate": 0.0,
                        "output_tokens": est_out,
                        "thinking_tokens": 0,
                        "total_tokens": est_in + est_out,
                        "cost_usd": 0.0,
                        "duration_sec": int(est.get("duration_sec") or 0),
                    }
                )

        sources = {v["source"] for v in volumes_out}
        if not sources:
            overall_source = "estimated"
        elif sources == {"ledger"}:
            overall_source = "ledger"
        elif sources == {"estimated"}:
            overall_source = "estimated"
        else:
            overall_source = "mixed"

        tot_in = sum(v["input_tokens"] for v in volumes_out)
        tot_cache = sum(v["cache_read_tokens"] for v in volumes_out)
        tot_denom = tot_in + tot_cache
        totals = {
            "volume_count": len(volumes_out),
            "chunk_count": sum(v["chunk_count"] for v in volumes_out),
            "call_count": sum(v["call_count"] for v in volumes_out),
            "peak_context_tokens": max((v["peak_context_tokens"] for v in volumes_out), default=0),
            "input_tokens": tot_in,
            "cache_read_tokens": tot_cache,
            "cache_hit_rate": round(tot_cache / tot_denom, 4) if tot_denom > 0 else 0.0,
            "output_tokens": sum(v["output_tokens"] for v in volumes_out),
            "thinking_tokens": sum(v["thinking_tokens"] for v in volumes_out),
            "total_tokens": sum(v["total_tokens"] for v in volumes_out),
            "cost_usd": round(sum(float(v["cost_usd"]) for v in volumes_out), 6),
            "duration_sec": round(sum(float(v["duration_sec"]) for v in volumes_out), 1),
        }
        return {
            "source": overall_source,
            "totals": totals,
            "volumes": volumes_out,
        }

    def get_job_detail(self, project_id: str) -> Dict[str, Any]:
        """Detailed job payload for the MCP App sidebar UI."""
        with self._lock:
            status = self.get_status(project_id, heal_stalled=False)
            chunks_doc, checkpoint, rules = self._load_project_docs(project_id)
            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            chunk_items = []
            idx_map: Dict[str, int] = {}
            for idx, lf in enumerate(leaves, start=1):
                st = lf["state"]
                idx_map[str(lf["chunk_id"])] = idx
                chunk_items.append(
                    {
                        "chunk_id": lf["chunk_id"],
                        "index": idx,
                        "volume_index": lf["volume_index"],
                        "status": st.get("status", "pending"),
                        "provider": st.get("provider", ""),
                        "translated_by": st.get("translated_by", ""),
                        "len_ratio": st.get("len_ratio", 0.0),
                        "reason": st.get("reason", ""),
                        "attempts": st.get("attempts", 0),
                        "char_count": len(lf["source_text"]),
                        "source_preview": lf["source_text"][:200],
                        "text_preview": (st.get("text") or "")[:200],
                    }
                )
            active_task = self._get_active_task_summary(project_id)
            active_agent = self._get_active_agent_summary(project_id)
            agent_audit = self._collect_antigravity_ledger_audit(project_id, checkpoint)
            ex_cid = str(status.get("exemplar_chunk_id") or "")
            return {
                **status,
                "exemplar_display_index": idx_map.get(ex_cid) if ex_cid else None,
                "job_mode": self._infer_job_mode(checkpoint),
                "display_name": self._resolve_display_name(checkpoint, project_id, chunks_doc),
                "active_task": active_task,
                "has_active_external_task": active_task is not None,
                "active_agent_task": active_agent,
                "has_active_agent_task": active_agent is not None,
                "agent_audit": agent_audit,
                "quota_estimate": self.estimate_gemini4_quota(int(chunks_doc.get("total_chars", 0))),
                "chunks": chunk_items,
                "rules_summary": {
                    "guide_source": rules.get("guide_source", "auto_generated"),
                    "characters_count": len(rules.get("characters", [])),
                    "glossary_count": len(rules.get("glossary", [])),
                },
            }

    @staticmethod
    def _infer_job_mode(checkpoint: Any) -> str:
        """Infer job_mode ('external' | 'agent') from checkpoint, supporting legacy saves."""
        if not isinstance(checkpoint, dict):
            return "agent"
        explicit = checkpoint.get("job_mode")
        if explicit in ("external", "agent"):
            return str(explicit)
        if checkpoint.get("flywheel"):
            return "external"
        if str(checkpoint.get("exemplar_chunk_id") or "").strip():
            return "external"
        for st in (checkpoint.get("chunks") or {}).values():
            if not isinstance(st, dict):
                continue
            if st.get("status") == "done_external" or str(st.get("provider") or "").startswith("external:"):
                return "external"
        return "agent"

    def _get_active_agent_summary(self, project_id: str, ttl_seconds: int = 300) -> Optional[Dict[str, Any]]:
        """Return active Agent translation summary if fresh in_progress chunks exist. Caller holds self._lock."""
        cp = read_json(self._paths(project_id)["checkpoint"])
        if not isinstance(cp, dict):
            return None
        active_ext = self._get_active_task_summary(project_id)
        ext_running = set(active_ext.get("running_chunks") or []) if active_ext else set()
        now = int(time.time())
        agent_cids: List[str] = []
        max_ts = 0
        for cid, st in (cp.get("chunks") or {}).items():
            if not isinstance(st, dict):
                continue
            if st.get("status") != "in_progress":
                continue
            if str(st.get("provider") or "").startswith("external:"):
                continue
            if cid in ext_running:
                continue
            upd = int(st.get("updated_at") or 0)
            if upd <= 0 or (now - upd) > ttl_seconds:
                continue
            agent_cids.append(str(cid))
            if upd > max_ts:
                max_ts = upd
        if not agent_cids:
            return None
        return {
            "project_id": project_id,
            "chunk_ids": agent_cids,
            "count": len(agent_cids),
            "updated_at": max_ts,
        }

    def _check_external_lock_for_agent(self, project_id: str) -> Optional[Dict[str, Any]]:
        """Reject Agent writes while an external API task is active on the same project_id. Caller holds self._lock."""
        if self._get_active_task_summary(project_id) is not None:
            return {
                "ok": False,
                "rejected": True,
                "reason": "external_task_active",
                "project_id": project_id,
                "message": (
                    f"项目 '{project_id}' 正在进行外部 API 自动翻译，为防止双写冲突已拒绝 Agent 写入。"
                    "请先在面板中暂停外部任务（其他任务可正常并行）。"
                ),
            }
        return None

    def _get_active_task_summary(self, project_id: str) -> Optional[Dict[str, Any]]:
        """Return active (running/pausing) external task summary for a project. Caller holds self._lock."""
        for st in self._bg_tasks.values():
            if st.get("project_id") == project_id and st.get("status") in ("running", "pausing"):
                rc = list(st.get("running_chunks") or [])
                return {
                    "task_id": str(st.get("task_id") or ""),
                    "status": str(st.get("status") or ""),
                    "phase": str(st.get("phase") or ""),
                    "scope": str(st.get("scope") or ""),
                    "execution_mode": str(st.get("execution_mode") or ""),
                    "running_chunks": rc,
                    "in_flight_count": len(rc),
                }
        return None

    def get_chunk_page(
        self,
        project_id: str,
        page: int = 1,
        page_size: int = 100,
        filter_mode: str = "all",
    ) -> Dict[str, Any]:
        """Return paginated lightweight chunk metadata (strictly no source/translated text) for matrix UI."""
        eff_page_size = max(10, min(100, int(page_size or 100)))
        eff_filter = str(filter_mode or "all").strip().lower()
        if eff_filter not in ("all", "abnormal"):
            raise ValueError(f"Unsupported filter_mode: {filter_mode!r}. Use 'all' or 'abnormal'.")

        with self._lock:
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            ex_cid = str(checkpoint.get("exemplar_chunk_id") or "").strip()
            active_task = self._get_active_task_summary(project_id)
            running_set = set(active_task["running_chunks"]) if active_task else set()

            counts = {
                "pending": 0,
                "running": 0,
                "pilot_pending": 0,
                "done": 0,
                "exemplar": 0,
                "abnormal": 0,
            }
            all_items: List[Dict[str, Any]] = []
            abnormal_items: List[Dict[str, Any]] = []

            for idx, lf in enumerate(leaves, start=1):
                cid = lf["chunk_id"]
                st = lf["state"]
                raw_status = str(st.get("status") or "pending")
                is_ex = bool(ex_cid and cid == ex_cid)
                is_running = cid in running_set or raw_status == "in_progress"
                eff_status = "running" if is_running else raw_status
                reason_str = str(st.get("reason") or "")
                is_api_err_pending = (
                    not is_running
                    and raw_status in ("pending", "retry_pending")
                    and reason_str.startswith("External API error:")
                )

                if is_running:
                    counts["running"] += 1
                elif raw_status == "pilot_pending":
                    counts["pilot_pending"] += 1
                elif raw_status in ("done", "done_external"):
                    counts["done"] += 1
                elif raw_status in ("suspect", "refused", "blocked") or is_api_err_pending:
                    counts["abnormal"] += 1
                else:
                    counts["pending"] += 1

                if is_ex:
                    counts["exemplar"] += 1

                item = {
                    "chunk_id": cid,
                    "index": idx,
                    "status": eff_status,
                    "translated_by": str(st.get("translated_by") or ""),
                    "is_exemplar": is_ex,
                    "manually_edited": bool(st.get("manually_edited", False)),
                    "len_ratio": float(st.get("len_ratio") or 0.0),
                    "reason": reason_str[:80],
                }
                all_items.append(item)
                if raw_status in ("suspect", "refused", "blocked") or is_api_err_pending:
                    abnormal_items.append(item)

            target_items = abnormal_items if eff_filter == "abnormal" else all_items
            filtered_total = len(target_items)
            max_pages = 50
            raw_total_pages = max(1, (filtered_total + eff_page_size - 1) // eff_page_size)
            total_pages = min(max_pages, raw_total_pages)
            eff_page = max(1, min(total_pages, int(page or 1)))
            start = (eff_page - 1) * eff_page_size
            page_items = target_items[start : start + eff_page_size]
            raw_fw = checkpoint.get("flywheel")
            flywheel_view = self._build_flywheel_view(raw_fw)
            raw_terms = checkpoint.get("discovered_terms")
            terms_count = len(raw_terms) if isinstance(raw_terms, list) else 0

            payload: Dict[str, Any] = {
                "project_id": project_id,
                "display_name": self._resolve_display_name(checkpoint, project_id, chunks_doc),
                "filter_mode": eff_filter,
                "total_chunks": len(leaves),
                "filtered_total": filtered_total,
                "page": eff_page,
                "page_size": eff_page_size,
                "total_pages": total_pages,
                "counts": counts,
                "exemplar_chunk_id": ex_cid,
                "active_task": active_task,
                "flywheel": flywheel_view,
                "discovered_terms_count": terms_count,
                "chunks": page_items,
            }
            return self._compact_chunk_page_payload(payload)

    @staticmethod
    def _clean_round_views(
        raw_rounds: Any,
        allowed_statuses: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        """Clean and sanitize flywheel round entries for lightweight UI payloads."""
        rounds_out: List[Dict[str, Any]] = []
        for rd in raw_rounds or []:
            if not isinstance(rd, dict):
                continue
            st = str(rd.get("status") or "active")
            if allowed_statuses is not None and st not in allowed_statuses:
                continue
            terms_clean: List[Dict[str, str]] = []
            for tm in rd.get("terms") or []:
                if isinstance(tm, dict) and str(tm.get("src") or "").strip():
                    terms_clean.append(
                        {
                            "src": str(tm.get("src") or "").strip(),
                            "dst": str(tm.get("dst") or "").strip(),
                            "info": str(tm.get("info") or "").strip(),
                        }
                    )
            rounds_out.append(
                {
                    "round": int(rd.get("round") or 1),
                    "start_chunk": int(rd.get("start_chunk") or 0),
                    "end_chunk": int(rd.get("end_chunk") or 0),
                    "chunk_count": int(rd.get("chunk_count") or 0),
                    "status": st,
                    "trigger_reason": str(rd.get("trigger_reason") or "none"),
                    "summary": str(rd.get("summary") or "")[:MAX_STORY_STATE_CHARS],
                    "inherited_summary": str(rd.get("inherited_summary") or "")[:MAX_STORY_STATE_CHARS],
                    "terms": terms_clean,
                    "error": str(rd.get("error") or "")[:120],
                }
            )
        return rounds_out

    @staticmethod
    def _build_flywheel_view(raw_fw: Any) -> Optional[Dict[str, Any]]:
        """Build a lightweight UI view of checkpoint['flywheel'] omitting raw chunk_ids lists."""
        if not isinstance(raw_fw, dict):
            return None
        raw_lanes = raw_fw.get("lanes")
        if not isinstance(raw_lanes, list) or not raw_lanes:
            return None
        lanes_out: List[Dict[str, Any]] = []
        for ln in raw_lanes:
            if not isinstance(ln, dict):
                continue
            rounds_out = TranslatorEngine._clean_round_views(ln.get("rounds"))
            lanes_out.append(
                {
                    "lane_index": int(ln.get("lane_index") or 0),
                    "start_chunk": int(ln.get("start_chunk") or 0),
                    "end_chunk": int(ln.get("end_chunk") or 0),
                    "total_chunks": int(ln.get("total_chunks") or 0),
                    "done_chunks": int(ln.get("done_chunks") or 0),
                    "progress_pct": round(float(ln.get("progress_pct") or 0.0), 1),
                    "status": str(ln.get("status") or "pending"),
                    "rounds": rounds_out,
                }
            )
        if not lanes_out:
            return None
        view: Dict[str, Any] = {
            "execution_mode": str(raw_fw.get("execution_mode") or "epoch"),
            "effective_lanes": int(raw_fw.get("effective_lanes") or len(lanes_out)),
            "epoch_max_chunks": int(raw_fw.get("epoch_max_chunks") or 8),
            "epoch_max_chars": int(raw_fw.get("epoch_max_chars") or 30000),
            "updated_at": int(raw_fw.get("updated_at") or 0),
            "lanes": lanes_out,
        }
        raw_bf = raw_fw.get("backfill")
        if isinstance(raw_bf, dict) and int(raw_bf.get("total_chunks") or 0) > 0:
            view["backfill"] = {
                "total_chunks": int(raw_bf.get("total_chunks") or 0),
                "done_chunks": int(raw_bf.get("done_chunks") or 0),
                "progress_pct": round(float(raw_bf.get("progress_pct") or 0.0), 1),
                "status": str(raw_bf.get("status") or "running"),
                "rounds": TranslatorEngine._clean_round_views(
                    raw_bf.get("rounds"),
                    allowed_statuses={"summarizing", "summarized", "failed"},
                ),
            }
        return view

    @staticmethod
    def _compact_chunk_page_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Enforce <= 32 KB hard guard on get_chunk_page() by trimming earliest flywheel round fields if > 28 KB."""

        def _byte_len(obj: Dict[str, Any]) -> int:
            return len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        if _byte_len(payload) <= MAX_CHUNK_PAGE_TRIM_BYTES:
            return payload

        fw = payload.get("flywheel")
        if not isinstance(fw, dict) or not isinstance(fw.get("lanes"), list):
            return payload

        # Collect rounds ordered from earliest round number across lanes and optional backfill
        round_refs: List[Tuple[int, int, Dict[str, Any]]] = []
        for l_idx, ln in enumerate(fw["lanes"]):
            for rd in ln.get("rounds") or []:
                round_refs.append((int(rd.get("round") or 0), l_idx, rd))
        bf_view = fw.get("backfill")
        if isinstance(bf_view, dict) and isinstance(bf_view.get("rounds"), list):
            for rd in bf_view["rounds"]:
                round_refs.append((int(rd.get("round") or 0), len(fw["lanes"]), rd))
        round_refs.sort(key=lambda x: (x[0], x[1]))

        # Stage 1: drop redundant inherited_summary & per-round terms from earliest rounds
        for _, _, rd in round_refs:
            if _byte_len(payload) <= MAX_CHUNK_PAGE_TRIM_BYTES:
                return payload
            rd["inherited_summary"] = ""
            rd["terms"] = []
            rd["error"] = str(rd.get("error") or "")[:40]

        # Stage 2: shorten summary on earliest rounds
        for _, _, rd in round_refs:
            if _byte_len(payload) <= MAX_CHUNK_PAGE_TRIM_BYTES:
                return payload
            s = str(rd.get("summary") or "")
            if len(s) > 60:
                rd["summary"] = s[:60] + "…"

        # Stage 3: clear earliest summaries if still approaching 32 KB
        for _, _, rd in round_refs:
            if _byte_len(payload) <= (MAX_PAYLOAD_BYTES - 1024):
                return payload
            rd["summary"] = ""

        # Stage 4: cap rounds list length from the front if still over 32 KB
        if _byte_len(payload) > (MAX_PAYLOAD_BYTES - 512):
            for ln in fw["lanes"]:
                rds = ln.get("rounds") or []
                if len(rds) > 20:
                    ln["rounds"] = rds[-20:]
            if isinstance(bf_view, dict) and isinstance(bf_view.get("rounds"), list):
                bf_rds = bf_view["rounds"]
                if len(bf_rds) > 20:
                    bf_view["rounds"] = bf_rds[-20:]
        return payload

    def _collect_existing_glossary_srcs(self, rules: Dict[str, Any]) -> set:
        """Collect all known glossary src terms from job rules, linked work project, and global style guides."""
        known: set = set()
        with self._lock:
            for g in rules.get("glossary") or []:
                if isinstance(g, dict):
                    s = str(g.get("src") or "").strip()
                    if s:
                        known.add(s)
            work_id = str(rules.get("work_project_id") or "").strip()
            if work_id:
                try:
                    wp = self._work_paths(work_id)
                    if wp["glossary"].exists():
                        wg = read_json(wp["glossary"], default=[])
                        items = wg.get("glossary", []) if isinstance(wg, dict) else (wg if isinstance(wg, list) else [])
                        for g in items:
                            if isinstance(g, dict):
                                s = str(g.get("src") or "").strip()
                                if s:
                                    known.add(s)
                except Exception:
                    pass
            try:
                sg_doc = self._load_style_guides_doc()
                for sg in sg_doc.get("style_guides") or []:
                    if not isinstance(sg, dict):
                        continue
                    for g in sg.get("glossary") or []:
                        if isinstance(g, dict):
                            s = str(g.get("src") or "").strip()
                            if s:
                                known.add(s)
            except Exception:
                pass
        return known

    def export_discovered_terms(self, project_id: str) -> Dict[str, Any]:
        """Format and atomically export checkpoint['discovered_terms'] to discovered_terms.txt."""
        with self._lock:
            p = self._paths(project_id)
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            display_name = self._resolve_display_name(checkpoint, project_id, chunks_doc)
            raw_terms = checkpoint.get("discovered_terms")
            terms: List[Dict[str, Any]] = []
            seen: set = set()
            if isinstance(raw_terms, list):
                for item in raw_terms:
                    if not isinstance(item, dict):
                        continue
                    src = str(item.get("src") or "").strip()
                    dst = str(item.get("dst") or "").strip()
                    info = str(item.get("info") or "").strip()
                    if not src or not dst or src in seen:
                        continue
                    seen.add(src)
                    terms.append({"src": src, "dst": dst, "info": info})

            lines = [f"# 新词与梗沉淀 — {display_name}（共 {len(terms)} 条）"]
            for t in terms:
                if t["info"]:
                    lines.append(f"{t['src']} -> {t['dst']}（{t['info']}）")
                else:
                    lines.append(f"{t['src']} -> {t['dst']}")
            text_out = "\n".join(lines) + "\n"
            out_path = p["discovered_terms"]
            atomic_write_text(out_path, text_out)
            return {
                "ok": True,
                "project_id": project_id,
                "display_name": display_name,
                "count": len(terms),
                "path": str(out_path),
                "file_name": out_path.name,
                "text": text_out,
            }

    def get_chunk_detail(self, project_id: str, chunk_id: str) -> Dict[str, Any]:
        """Lazy-load full source and translated text for a single chunk."""
        cid = str(chunk_id or "").strip()
        if not cid:
            raise ValueError("chunk_id is required.")

        with self._lock:
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            cp_chunks = checkpoint.get("chunks", {})
            if cid not in cp_chunks:
                raise KeyError(f"Chunk not found: {cid}")

            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            idx = 0
            for i, lf in enumerate(leaves, start=1):
                if lf["chunk_id"] == cid:
                    idx = i
                    break

            entry = cp_chunks[cid]
            ex_cid = str(checkpoint.get("exemplar_chunk_id") or "").strip()
            active_task = self._get_active_task_summary(project_id)
            running_set = set(active_task["running_chunks"]) if active_task else set()
            raw_status = str(entry.get("status") or "pending")
            eff_status = "running" if cid in running_set else raw_status

            return {
                "project_id": project_id,
                "chunk_id": cid,
                "index": idx,
                "source_text": self._get_chunk_source_text(chunks_doc, checkpoint, cid),
                "translated_text": str(entry.get("text") or ""),
                "status": eff_status,
                "raw_status": raw_status,
                "len_ratio": float(entry.get("len_ratio") or 0.0),
                "reason": str(entry.get("reason") or ""),
                "is_exemplar": bool(ex_cid and cid == ex_cid),
                "manually_edited": bool(entry.get("manually_edited", False)),
                "translated_by": str(entry.get("translated_by") or ""),
                "provider": str(entry.get("provider") or ""),
                "reasoning_effort_req": str(entry.get("reasoning_effort_req") or ""),
                "reasoning_tokens": (
                    int(entry["reasoning_tokens"])
                    if isinstance(entry.get("reasoning_tokens"), (int, float))
                    else None
                ),
                "upstream_provider": str(entry.get("upstream_provider") or ""),
                "active_task": active_task,
            }

    def save_chunk_translation(
        self,
        project_id: str,
        chunk_id: str,
        translated_text: str,
    ) -> Dict[str, Any]:
        """Save manually edited translation for any chunk, sync exemplar_preview if exemplar, and auto-export if complete."""
        cid = str(chunk_id or "").strip()
        if not cid:
            raise ValueError("chunk_id is required.")
        cleaned = str(translated_text or "").strip()
        if not cleaned:
            raise ValueError("translated_text cannot be empty.")

        with self._lock:
            p = self._paths(project_id)
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            cp_chunks = checkpoint.get("chunks", {})
            if cid not in cp_chunks:
                raise KeyError(f"Chunk not found: {cid}")

            src_text = self._get_chunk_source_text(chunks_doc, checkpoint, cid)
            entry = cp_chunks[cid]
            entry["text"] = cleaned
            entry["status"] = "done"
            entry["manually_edited"] = True
            if not entry.get("translated_by"):
                entry["translated_by"] = "manual"
            entry["len_ratio"] = round(len(cleaned) / max(len(src_text), 1), 3)
            entry["reason"] = "Manual edit"
            entry["updated_at"] = int(time.time())

            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            if leaves and all(
                lf["state"].get("status") in ("done", "done_external") for lf in leaves
            ):
                checkpoint["stage"] = "completed"
            elif checkpoint.get("stage") in ("init", "rules_ready", "pilot_approved"):
                checkpoint["stage"] = "running"

            atomic_write_json(p["checkpoint"], checkpoint)

            ex_cid = str(checkpoint.get("exemplar_chunk_id") or "").strip()
            is_exemplar = bool(ex_cid and cid == ex_cid)
            if is_exemplar:
                atomic_write_text(p["exemplar_preview"], cleaned)

            exported_path = ""
            remaining_untranslated = sum(
                1
                for lf in leaves
                if lf["state"].get("status") in ("pending", "retry_pending", "in_progress", "blocked")
            )
            if leaves and remaining_untranslated == 0:
                exp_info = self._auto_export_on_completion(project_id, leaves)
                exported_path = str(exp_info.get("export_path") or "")

            return {
                "saved": True,
                "project_id": project_id,
                "chunk_id": cid,
                "status": "done",
                "manually_edited": True,
                "is_exemplar": is_exemplar,
                "len_ratio": entry["len_ratio"],
                "exported_path": exported_path,
            }

    def get_exemplar_preview(self, project_id: str) -> Dict[str, Any]:
        """Return exemplar chunk source/translation and exemplar_preview.txt path (fallback to first done chunk)."""
        with self._lock:
            p = self._paths(project_id)
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            cp_chunks = checkpoint.get("chunks", {})
            ex_cid = str(checkpoint.get("exemplar_chunk_id") or "").strip()

            target_cid = ""
            if ex_cid and ex_cid in cp_chunks:
                target_cid = ex_cid
            else:
                leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
                for lf in leaves:
                    if lf["state"].get("status") in ("done", "done_external"):
                        target_cid = lf["chunk_id"]
                        break

            preview_path = p["exemplar_preview"]
            if not target_cid:
                return {
                    "project_id": project_id,
                    "exemplar_chunk_id": "",
                    "source_text": "",
                    "translated_text": "",
                    "preview_path": str(preview_path),
                    "preview_exists": preview_path.exists(),
                    "has_exemplar": False,
                }

            src_text = self._get_chunk_source_text(chunks_doc, checkpoint, target_cid)
            dst_text = str(cp_chunks[target_cid].get("text") or "")
            return {
                "project_id": project_id,
                "exemplar_chunk_id": target_cid,
                "source_text": src_text,
                "translated_text": dst_text,
                "preview_path": str(preview_path),
                "preview_exists": preview_path.exists(),
                "has_exemplar": True,
            }

    def save_exemplar_translation(
        self,
        project_id: str,
        translated_text: str,
        chunk_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist user-edited exemplar translation into checkpoint.json and refresh exemplar_preview.txt."""
        cleaned = str(translated_text or "").strip()
        if not cleaned:
            raise ValueError("translated_text cannot be empty.")

        with self._lock:
            p = self._paths(project_id)
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            cp_chunks = checkpoint.get("chunks", {})

            target_cid = str(chunk_id or "").strip()
            if not target_cid:
                target_cid = str(checkpoint.get("exemplar_chunk_id") or "").strip()
            if not target_cid or target_cid not in cp_chunks:
                leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
                for lf in leaves:
                    if lf["state"].get("status") in ("done", "done_external"):
                        target_cid = lf["chunk_id"]
                        break

            if not target_cid or target_cid not in cp_chunks:
                raise ValueError(f"No exemplar or completed chunk found for project '{project_id}'.")

            src_text = self._get_chunk_source_text(chunks_doc, checkpoint, target_cid)
            entry = cp_chunks[target_cid]
            entry["text"] = cleaned
            entry["status"] = "done"
            entry["translated_by"] = "lead_exemplar"
            entry["manually_edited"] = True
            entry["len_ratio"] = round(len(cleaned) / max(len(src_text), 1), 3)
            entry["reason"] = "Manual exemplar edit"
            entry["updated_at"] = int(time.time())
            checkpoint["exemplar_chunk_id"] = target_cid

            atomic_write_json(p["checkpoint"], checkpoint)
            atomic_write_text(p["exemplar_preview"], cleaned)

            return {
                "saved": True,
                "project_id": project_id,
                "exemplar_chunk_id": target_cid,
                "preview_path": str(p["exemplar_preview"]),
                "char_count": len(cleaned),
            }

    # --- Retry & Half-Split ---

    def mark_retry(
        self,
        project_id: str,
        chunk_ids: Optional[Iterable[str]] = None,
        mark_all_abnormal: bool = False,
    ) -> Dict[str, Any]:
        """Mark one or all abnormal/refused chunks as retry_pending and generate a compact trigger command."""
        with self._lock:
            p = self._paths(project_id)
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            now = int(time.time())
            marked_ids: List[str] = []
            errors: Dict[str, str] = {}

            if mark_all_abnormal:
                leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
                target_ids = [
                    lf["chunk_id"]
                    for lf in leaves
                    if lf["state"].get("status") in ("refused", "blocked", "suspect", "retry_pending")
                ]
            else:
                target_ids = [str(cid) for cid in (chunk_ids or []) if str(cid).strip()]

            for cid in target_ids:
                if cid not in checkpoint["chunks"]:
                    errors[cid] = "Chunk ID not found."
                    continue
                entry = checkpoint["chunks"][cid]
                entry["status"] = "retry_pending"
                entry["retry_marked"] = True
                entry["updated_at"] = now
                marked_ids.append(cid)

            if marked_ids and checkpoint.get("stage") == "completed":
                checkpoint["stage"] = "running"

            atomic_write_json(p["checkpoint"], checkpoint)

            if not marked_ids:
                command = ""
            elif mark_all_abnormal or len(marked_ids) > 1:
                command = "重翻全部已标记切片"
            else:
                cid_label = marked_ids[0].zfill(2) if marked_ids[0].isdigit() else marked_ids[0]
                command = f"重翻切片 #{cid_label}"

            return {
                "project_id": project_id,
                "marked_ids": marked_ids,
                "command": command,
                "errors": errors,
            }

    def queue_retry(
        self,
        project_id: str,
        chunk_ids: Iterable[str],
        split_half: bool = False,
        harmless_hint: bool = False,
        min_half_chars: int = DEFAULT_MIN_HALF_SPLIT_CHARS,
    ) -> Dict[str, Any]:
        """Re-queue chunks for retry, optionally splitting each along atomic boundaries into a/b."""
        with self._lock:
            p = self._paths(project_id)
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            queued: List[str] = []
            split_map: Dict[str, List[str]] = {}
            errors: Dict[str, str] = {}
            now = int(time.time())

            for raw_cid in chunk_ids:
                cid = str(raw_cid)
                if cid not in checkpoint["chunks"]:
                    errors[cid] = "Chunk ID not found."
                    continue

                if split_half:
                    try:
                        src = self._get_chunk_source_text(chunks_doc, checkpoint, cid)
                        left_text, right_text = split_text_in_half(src, min_chars=min_half_chars)
                    except ValueError as exc:
                        errors[cid] = str(exc)
                        continue

                    vol_idx = self._get_chunk_volume(chunks_doc, checkpoint, cid)
                    id_a = f"{cid}a"
                    id_b = f"{cid}b"

                    parent = checkpoint["chunks"][cid]
                    parent["status"] = "split"
                    parent["sub_chunks"] = [id_a, id_b]
                    parent["updated_at"] = now

                    for sub_id, sub_text in ((id_a, left_text), (id_b, right_text)):
                        checkpoint["chunks"][sub_id] = {
                            "status": "pending",
                            "text": "",
                            "source_text": sub_text,
                            "volume_index": vol_idx,
                            "parent_id": cid,
                            "harmless_hint": harmless_hint,
                            "provider": "",
                            "len_ratio": 0.0,
                            "reason": "",
                            "attempts": 0,
                            "updated_at": now,
                        }
                        queued.append(sub_id)
                    split_map[cid] = [id_a, id_b]
                else:
                    entry = checkpoint["chunks"][cid]
                    entry["status"] = "pending"
                    entry["reason"] = ""
                    entry["harmless_hint"] = harmless_hint
                    entry["updated_at"] = now
                    queued.append(cid)

            if queued and checkpoint.get("stage") == "completed":
                checkpoint["stage"] = "running"

            atomic_write_json(p["checkpoint"], checkpoint)
            return {
                "project_id": project_id,
                "queued_ids": queued,
                "split_map": split_map,
                "errors": errors,
            }

    # --- Export & Manual Fix Re-Import ---

    def export_text(
        self,
        project_id: str,
        output_path: Optional[str | Path] = None,
        include_anchors: bool = True,
    ) -> Dict[str, Any]:
        """Export full or partial translation, wrapping unfinished/refused chunks in anchor markers."""
        with self._lock:
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)

            parts: List[Tuple[str, str]] = []
            done_count = 0
            anchored_count = 0

            for lf in leaves:
                cid = lf["chunk_id"]
                st = lf["state"].get("status", "pending")
                src = str(lf["source_text"] or "").replace("\r\n", "\n").replace("\r", "\n")
                if st in ("done", "done_external"):
                    text_part = str(lf["state"].get("text", "") or "").replace("\r\n", "\n").replace("\r", "\n")
                    parts.append((text_part, src))
                    done_count += 1
                else:
                    anchored_count += 1
                    if include_anchors:
                        block = (
                            f"=== [CHUNK #{cid} | STATUS: {st.upper()} | START] ===\n"
                            f"{src.rstrip()}\n"
                            f"=== [CHUNK #{cid} | END] ===\n"
                        )
                        parts.append((block, src))
                    else:
                        parts.append((src, src))

            if not parts:
                assembled = "\n"
            else:
                out_segments: List[str] = []
                for idx, (text_part, src_part) in enumerate(parts):
                    if idx == 0:
                        out_segments.append(text_part.rstrip("\n"))
                    else:
                        prev_src = parts[idx - 1][1]
                        prev_trailing = len(prev_src) - len(prev_src.rstrip("\n"))
                        cur_leading = len(src_part) - len(src_part.lstrip("\n"))
                        sep_nls = max(1, prev_trailing + cur_leading)
                        out_segments.append("\n" * sep_nls)
                        out_segments.append(text_part.lstrip("\n").rstrip("\n"))
                assembled = "".join(out_segments) + "\n"
            out_file: Optional[str] = None
            if output_path is not None:
                out_file = str(atomic_write_text(output_path, assembled))

            return {
                "project_id": project_id,
                "total_leaf_chunks": len(leaves),
                "done_chunks": done_count,
                "anchored_chunks": anchored_count,
                "output_path": out_file,
                "text": assembled if output_path is None else None,
                "char_count": len(assembled),
            }

    def import_manual_fixes(self, project_id: str, file_path: str | Path) -> Dict[str, Any]:
        """Reverse-parse manually edited anchor blocks and write back to checkpoint.json."""
        target = Path(file_path).resolve()
        if not target.exists():
            raise FileNotFoundError(f"Manual fix file not found: {target}")

        content = target.read_text(encoding="utf-8")
        with self._lock:
            p = self._paths(project_id)
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)

            updated_ids: List[str] = []
            unchanged_ids: List[str] = []
            unknown_ids: List[str] = []
            now = int(time.time())

            for match in _ANCHOR_BLOCK_RE.finditer(content):
                cid = match.group(1).strip()
                edited_text = match.group(3)
                if cid not in checkpoint["chunks"]:
                    unknown_ids.append(cid)
                    continue

                orig_src = self._get_chunk_source_text(chunks_doc, checkpoint, cid)
                if edited_text.strip() and edited_text.strip() != orig_src.strip():
                    entry = checkpoint["chunks"][cid]
                    entry["text"] = edited_text
                    entry["status"] = "done"
                    entry["provider"] = "manual"
                    entry["len_ratio"] = round(len(edited_text.strip()) / max(1, len(orig_src.strip())), 4)
                    entry["reason"] = "manual_fix"
                    entry["updated_at"] = now
                    updated_ids.append(cid)
                else:
                    unchanged_ids.append(cid)

            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            if leaves and all(lf["state"].get("status") in ("done", "done_external") for lf in leaves):
                checkpoint["stage"] = "completed"

            atomic_write_json(p["checkpoint"], checkpoint)
            return {
                "project_id": project_id,
                "updated_ids": updated_ids,
                "unchanged_ids": unchanged_ids,
                "unknown_ids": unknown_ids,
                "total_updated": len(updated_ids),
                "stage": checkpoint["stage"],
            }

    # --- External OpenAI-Compatible API: Connectivity Test & 4-Stage Auto-Translate Flywheel ---

    class _TaskCancelledError(Exception):
        """Internal sentinel exception raised when a background task cancel_event fires."""

    def test_external_api(
        self,
        profile_payload: Dict[str, Any],
        timeout_sec: float = 15.0,
    ) -> Dict[str, Any]:
        """Test external OpenAI-compatible API connectivity with strict <= 15s timeout."""
        url = _normalize_chat_url(str(profile_payload.get("base_url") or ""))
        model = str(profile_payload.get("model") or "").strip()
        api_key = str(profile_payload.get("api_key") or "").strip()

        if not url or not model:
            return {
                "ok": False,
                "status_code": None,
                "latency_ms": 0,
                "reply_preview": "",
                "error": "base_url and model are required.",
            }

        effective_timeout = min(15.0, max(0.1, float(timeout_sec)))
        test_req_body: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": "Reply OK"}],
            "max_tokens": 8,
            "temperature": 0,
        }
        re_val = str(profile_payload.get("reasoning_effort") or "").strip().lower()
        if re_val in ("none", "low", "medium", "high"):
            test_req_body["reasoning_effort"] = re_val
        body = json.dumps(test_req_body).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.monotonic()
        try:
            with _open_url(req, timeout=effective_timeout) as resp:
                status_code = getattr(resp, "status", 200)
                raw = resp.read().decode("utf-8", errors="replace")
                latency_ms = int((time.monotonic() - t0) * 1000)
                data = json.loads(raw)
                reply = ""
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message") or {}
                    reply = str(msg.get("content") or choices[0].get("text") or "").strip()
                return {
                    "ok": 200 <= status_code < 300,
                    "status_code": status_code,
                    "latency_ms": latency_ms,
                    "reply_preview": reply[:80],
                    "error": "",
                }
        except urllib.error.HTTPError as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            return {
                "ok": False,
                "status_code": exc.code,
                "latency_ms": latency_ms,
                "reply_preview": "",
                "error": f"HTTP {exc.code}: {err_body or exc.reason}",
            }
        except (TimeoutError, socket.timeout):
            latency_ms = int((time.monotonic() - t0) * 1000)
            return {
                "ok": False,
                "status_code": None,
                "latency_ms": latency_ms,
                "reply_preview": "",
                "error": f"Request timed out after {effective_timeout:.1f}s",
            }
        except urllib.error.URLError as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                return {
                    "ok": False,
                    "status_code": None,
                    "latency_ms": latency_ms,
                    "reply_preview": "",
                    "error": f"Request timed out after {effective_timeout:.1f}s",
                }
            return {
                "ok": False,
                "status_code": None,
                "latency_ms": latency_ms,
                "reply_preview": "",
                "error": f"Connection error: {exc.reason}",
            }
        except Exception as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            return {
                "ok": False,
                "status_code": None,
                "latency_ms": latency_ms,
                "reply_preview": "",
                "error": str(exc),
            }

    def _build_static_system_prompt(
        self,
        project_id: str,
        rules: Dict[str, Any],
    ) -> str:
        """Build a task-level byte-identical static system prompt to maximize KV cache hit rate.

        Contains: global rules + style_guide_md (up to 24,000 chars) + characters + full static glossary.
        Never runs per-chunk dynamic glossary matching.
        """
        p = self._paths(project_id)
        style_guide = p["style_guide"].read_text(encoding="utf-8") if p["style_guide"].exists() else ""

        sys_parts = [
            f"You are a professional literary translator translating from {rules.get('source_lang', 'ja')} to {rules.get('target_lang', 'zh-CN')}.",
            "Output ONLY the translated text preserving original line breaks, speaker tags, and quote formatting. No explanations, no notes, and no Markdown code fences.",
            "If <prev_context> or <prev_context_source_only> is provided in the user message, use it strictly as continuity reference and NEVER translate or repeat it.",
        ]
        if style_guide.strip():
            sys_parts.append(f"\n[Style Guide]\n{style_guide[:MAX_EXTERNAL_STYLE_GUIDE_CHARS]}")
        elif rules.get("style_summary"):
            sys_parts.append(f"\n[Style Summary]\n{rules['style_summary']}")

        characters = rules.get("characters") or []
        if characters:
            char_lines = []
            for c in characters:
                if not isinstance(c, dict):
                    continue
                sname = str(c.get("source_name") or "").strip()
                if not sname:
                    continue
                char_lines.append(
                    f"- {sname} -> {c.get('target_name', '')}: {c.get('persona', '')} "
                    f"(1st: {c.get('first_person', '')})"
                )
            if char_lines:
                sys_parts.append("\n[Characters]\n" + "\n".join(char_lines))

        glossary = rules.get("glossary") or []
        if glossary:
            gl_lines = []
            for g in glossary:
                if not isinstance(g, dict):
                    continue
                src = str(g.get("src") or "").strip()
                dst = str(g.get("dst") or "").strip()
                if not src:
                    continue
                info = str(g.get("info") or "").strip()
                if info:
                    gl_lines.append(f"- {src} => {dst} ({info})")
                else:
                    gl_lines.append(f"- {src} => {dst}")
            if gl_lines:
                sys_parts.append("\n[Glossary]\n" + "\n".join(gl_lines))

        return "\n".join(sys_parts)

    @staticmethod
    def _build_chunk_user_message(
        source_text: str,
        prev_context: str = "",
        prev_is_source_fallback: bool = False,
    ) -> Dict[str, str]:
        """Build a chunk user message placing any dynamic continuity context strictly in user content."""
        user_parts: List[str] = []
        if prev_context:
            if prev_is_source_fallback:
                user_parts.append(
                    "<prev_context_source_only>\n"
                    "[仅作前情语境参考，严禁翻译或计入行数 / Previous chunk is not yet translated. "
                    "Below is the tail of the previous source text for continuity reference ONLY — "
                    "DO NOT translate, repeat, or count these lines.]\n"
                    f"{prev_context}\n"
                    "</prev_context_source_only>"
                )
            else:
                user_parts.append(
                    "<prev_context>\n"
                    "[Translated tail of the previous chunk for continuity reference ONLY — DO NOT repeat.]\n"
                    f"{prev_context}\n"
                    "</prev_context>"
                )
        user_parts.append("<source_text>\n" + source_text + "\n</source_text>")
        return {"role": "user", "content": "\n\n".join(user_parts)}

    def _get_prev_context_with_fallback(
        self,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
        chunk_id: str,
        max_lines: int = 5,
        max_chars: int = 400,
        source_fallback_max_chars: Optional[int] = None,
        source_fallback_max_lines: Optional[int] = None,
        prefer_line_boundary: bool = False,
    ) -> Tuple[str, bool]:
        """Return (prev_tail_snippet, is_source_fallback) using done translation or falling back to source tail."""
        leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
        for idx, leaf in enumerate(leaves):
            if leaf["chunk_id"] == chunk_id:
                if idx == 0:
                    return "", False
                prev_leaf = leaves[idx - 1]
                prev_state = prev_leaf["state"]
                prev_status = prev_state.get("status", "")
                prev_text = str(prev_state.get("text") or "")
                if prev_status in ("done", "done_external") and prev_text.strip():
                    non_empty = [ln for ln in prev_text.splitlines() if ln.strip()]
                    snippet = "\n".join(non_empty[-max_lines:])
                    if len(snippet) > max_chars:
                        snippet = snippet[-max_chars:]
                    return snippet, False
                prev_src = str(prev_leaf.get("source_text") or "")
                if prev_src.strip():
                    src_chars = source_fallback_max_chars if source_fallback_max_chars is not None else max_chars
                    src_lines = source_fallback_max_lines if source_fallback_max_lines is not None else max_lines
                    if prefer_line_boundary:
                        snippet = _extract_source_tail_context(
                            prev_src,
                            max_chars=src_chars,
                            max_lines=src_lines,
                        )
                    else:
                        non_empty = [ln for ln in prev_src.splitlines() if ln.strip()]
                        snippet = "\n".join(non_empty[-src_lines:])
                        if len(snippet) > src_chars:
                            snippet = snippet[-src_chars:]
                    return snippet, True
                return "", False
        return "", False

    def _build_external_messages(
        self,
        project_id: str,
        chunk_id: str,
        chunks_doc: Dict[str, Any],
        checkpoint: Dict[str, Any],
        rules: Dict[str, Any],
        static_system_prompt: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Build [system(static), user(prev_context + source_text)] for external API calls."""
        sys_prompt = (
            static_system_prompt
            if static_system_prompt is not None
            else self._build_static_system_prompt(project_id, rules)
        )
        src_text = self._get_chunk_source_text(chunks_doc, checkpoint, chunk_id)
        prev_ctx, is_src_fallback = self._get_prev_context_with_fallback(
            chunks_doc, checkpoint, chunk_id, max_lines=5
        )
        return [
            {"role": "system", "content": sys_prompt},
            self._build_chunk_user_message(src_text, prev_ctx, is_src_fallback),
        ]

    def _call_external_completion(
        self,
        profile: Dict[str, Any],
        messages: List[Dict[str, str]],
        timeout_override: Optional[float] = None,
        temperature_override: Optional[float] = None,
        max_tokens_override: Optional[int] = None,
        reasoning_effort_override: Optional[str] = None,
        thinking_override: Optional[Dict[str, Any]] = None,
    ) -> str:
        url = _normalize_chat_url(str(profile.get("base_url") or ""))
        model = str(profile.get("model") or "").strip()
        api_key = str(profile.get("api_key") or "").strip()
        if not url or not model:
            raise ValueError("External API profile requires both base_url and model.")

        temperature = (
            float(temperature_override)
            if temperature_override is not None
            else float(profile.get("temperature", 0.3))
        )
        if timeout_override is not None:
            timeout = max(0.1, float(timeout_override))
        else:
            raw_val = profile.get("timeout_sec")
            try:
                raw_t = float(raw_val) if raw_val is not None else DEFAULT_EXTERNAL_TIMEOUT_SEC
            except (TypeError, ValueError):
                raw_t = DEFAULT_EXTERNAL_TIMEOUT_SEC
            timeout = max(MIN_EXTERNAL_TIMEOUT_SEC, min(MAX_EXTERNAL_TIMEOUT_SEC, raw_t))

        req_body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens_override is not None and int(max_tokens_override) > 0:
            req_body["max_tokens"] = int(max_tokens_override)
        sent_reasoning_effort = ""
        if thinking_override is not None:
            req_body["thinking"] = dict(thinking_override)
        else:
            if reasoning_effort_override is not None:
                re_val = str(reasoning_effort_override or "").strip().lower()
            else:
                re_val = str(profile.get("reasoning_effort") or "").strip().lower()
            if re_val in ("none", "low", "medium", "high"):
                sent_reasoning_effort = re_val
                if "openrouter.ai" in url.lower():
                    if re_val == "none":
                        req_body["reasoning"] = {"effort": "none"}
                    else:
                        req_body["reasoning"] = {"exclude": False, "effort": re_val}
                else:
                    req_body["reasoning_effort"] = re_val
        payload = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with _open_url(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("External API returned empty choices.")
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or choices[0].get("text") or "").strip()
            if not text:
                raise RuntimeError("External API returned empty translation text.")
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            comp_details = (
                usage.get("completion_tokens_details")
                if isinstance(usage.get("completion_tokens_details"), dict)
                else {}
            )
            raw_rt = comp_details.get("reasoning_tokens")
            if raw_rt is None:
                raw_rt = usage.get("reasoning_tokens")
            reasoning_tokens = (
                int(raw_rt)
                if isinstance(raw_rt, (int, float)) and not isinstance(raw_rt, bool) and raw_rt >= 0
                else None
            )
            upstream_provider = str(data.get("provider") or "").strip()[:80]
            if thinking_override is not None:
                bt = thinking_override.get("budget_tokens")
                req_effort = f"thinking:{bt}" if bt is not None else "thinking"
            else:
                req_effort = sent_reasoning_effort
            self._tls.last_external_meta = {
                "reasoning_effort_req": req_effort,
                "reasoning_tokens": reasoning_tokens,
                "upstream_provider": upstream_provider,
            }
            return text

    def _pop_last_external_meta(self) -> Dict[str, Any]:
        meta = getattr(self._tls, "last_external_meta", None)
        self._tls.last_external_meta = {}
        return dict(meta) if isinstance(meta, dict) else {}

    def _call_external_completion_with_retry(
        self,
        profile: Dict[str, Any],
        messages: List[Dict[str, str]],
        cancel_event: threading.Event,
        timeout_override: Optional[float] = None,
        temperature_override: Optional[float] = None,
        max_tokens_override: Optional[int] = None,
        reasoning_effort_override: Optional[str] = None,
        thinking_override: Optional[Dict[str, Any]] = None,
        max_retries: int = EXTERNAL_MAX_RETRIES,
    ) -> str:
        """Call external completion with exponential backoff on 429/5xx/timeout, interruptible via cancel_event."""
        retries = max(0, int(max_retries))
        for attempt in range(retries + 1):
            if cancel_event.is_set():
                raise self._TaskCancelledError("External translation task cancelled.")
            self._tls.last_external_meta = {}
            try:
                return self._call_external_completion(
                    profile=profile,
                    messages=messages,
                    timeout_override=timeout_override,
                    temperature_override=temperature_override,
                    max_tokens_override=max_tokens_override,
                    reasoning_effort_override=reasoning_effort_override,
                    thinking_override=thinking_override,
                )
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or (500 <= exc.code < 600)
                if not retryable or attempt >= retries:
                    raise
            except (TimeoutError, socket.timeout, urllib.error.URLError):
                if attempt >= retries:
                    raise
            # Exponential backoff interruptible immediately by cancel_event
            delay = max(0.01, float(self._retry_base_delay)) * (2 ** attempt)
            if cancel_event.wait(delay):
                raise self._TaskCancelledError("External translation task cancelled during backoff.")
        raise RuntimeError("External API retry loop exited unexpectedly.")

    @staticmethod
    def _is_suspected_nsfw_or_moan_chunk(text: str) -> Tuple[bool, int]:
        """Lightweight heuristic filter for high-density moaning/onomatopoeia or suspected H-scene chunks."""
        if not text:
            return False, 0
        hearts = text.count("♡") + text.count("♥")
        moan_hits = len(_NSFW_MOAN_TOKEN_RE.findall(text))
        non_empty = [ln for ln in text.splitlines() if ln.strip()]
        gasp_lines = sum(1 for ln in non_empty if _SHORT_GASP_LINE_RE.match(ln))
        gasp_ratio = (gasp_lines / len(non_empty)) if len(non_empty) >= 4 else 0.0
        penalty = moan_hits + hearts * 2 + gasp_lines
        flagged = hearts >= 3 or moan_hits >= 4 or gasp_ratio > 0.25
        return flagged, penalty

    @classmethod
    def _prescore_exemplar_candidates(
        cls,
        leaves: List[Dict[str, Any]],
        max_candidates: int = 5,
    ) -> List[Dict[str, Any]]:
        """Zero-cost Python pre-screening for safe, dialogue-rich, multi-character exemplar candidates."""
        scored: List[Dict[str, Any]] = []
        for idx, lf in enumerate(leaves):
            text = str(lf.get("source_text") or "")
            non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if not non_empty:
                continue
            dialogue_lines = sum(
                1
                for ln in non_empty
                if ("「" in ln or "『" in ln or "“" in ln or extract_speaker_from_line(ln) is not None)
            )
            dialogue_ratio = dialogue_lines / max(1, len(non_empty))
            speakers = set(_INLINE_SPEAKER_TAG_RE.findall(text))
            for ln in non_empty:
                sp = extract_speaker_from_line(ln)
                if sp:
                    speakers.add(sp)
            unique_speakers = len(speakers)
            flagged, nsfw_penalty = cls._is_suspected_nsfw_or_moan_chunk(text)
            score = unique_speakers * 2.5 + dialogue_ratio * 5.0 + min(len(text), 3000) / 3000.0
            scored.append(
                {
                    "chunk_id": lf["chunk_id"],
                    "index": idx,
                    "source_text": text,
                    "dialogue_ratio": round(dialogue_ratio, 4),
                    "unique_speakers": unique_speakers,
                    "flagged": flagged,
                    "nsfw_penalty": nsfw_penalty,
                    "score": round(score, 4),
                }
            )

        safe = [item for item in scored if not item["flagged"]]
        pool = safe if safe else sorted(scored, key=lambda x: (x["nsfw_penalty"], -x["score"], x["index"]))
        if safe:
            pool.sort(key=lambda x: (-x["score"], x["index"]))
        return pool[: max(1, min(max_candidates, len(pool)))]

    def _select_exemplar_candidates_with_model(
        self,
        profile: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        cancel_event: threading.Event,
        timeout_override: Optional[float] = None,
    ) -> List[str]:
        """Stage 1 disposable one-shot selection via main cheap model; falls back to Python prescore top 2."""
        fallback_ids = [c["chunk_id"] for c in candidates[:2]]
        if len(candidates) <= 1:
            return fallback_ids

        valid_set = {c["chunk_id"] for c in candidates}
        cand_blocks: List[str] = []
        for c in candidates:
            excerpt = c["source_text"][:700]
            cand_blocks.append(
                f"--- CANDIDATE chunk_id={c['chunk_id']} (speakers={c['unique_speakers']}, "
                f"dialogue_ratio={c['dialogue_ratio']}) ---\n{excerpt}"
            )
        selection_messages = [
            {
                "role": "system",
                "content": (
                    "You are selecting translation exemplar chunks for a literary/Galgame translation pipeline. "
                    "From the provided candidates, choose the top 2 chunk_ids that are: "
                    "(1) completely safe (non-explicit, non-H, non-NSFW), "
                    "(2) richest in character interaction and tone/honorific contrast. "
                    'Return ONLY valid JSON: {"top_chunk_ids": ["<best_id>", "<second_id>"]}.'
                ),
            },
            {
                "role": "user",
                "content": "\n\n".join(cand_blocks),
            },
        ]

        orig_re = str(profile.get("reasoning_effort") or "").strip().lower()
        is_deepinfra = "deepinfra" in str(profile.get("base_url") or "").lower()
        if is_deepinfra and orig_re in ("low", "medium", "high"):
            sel_thinking_override: Optional[Dict[str, Any]] = {
                "type": "enabled",
                "budget_tokens": 512,
            }
            sel_re_override: Optional[str] = None
        else:
            sel_thinking_override = None
            sel_re_override = "low" if orig_re in ("medium", "high") else None

        try:
            raw = self._call_external_completion_with_retry(
                profile=profile,
                messages=selection_messages,
                cancel_event=cancel_event,
                timeout_override=timeout_override,
                temperature_override=0.0,
                max_tokens_override=1024,
                reasoning_effort_override=sel_re_override,
                thinking_override=sel_thinking_override,
                max_retries=1,
            )
            cleaned = _clean_external_output(raw)
            parsed: Any = None
            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError:
                m_obj = re.search(r"\{.*\}", cleaned, re.S)
                m_arr = re.search(r"\[.*\]", cleaned, re.S)
                if m_obj:
                    parsed = json.loads(m_obj.group(0))
                elif m_arr:
                    parsed = json.loads(m_arr.group(0))

            picked: List[str] = []
            raw_list: Any = None
            if isinstance(parsed, dict):
                raw_list = parsed.get("top_chunk_ids") or parsed.get("chunk_ids") or parsed.get("ids")
            elif isinstance(parsed, list):
                raw_list = parsed

            if isinstance(raw_list, list):
                for item in raw_list:
                    cid = str(item).strip()
                    if cid in valid_set and cid not in picked:
                        picked.append(cid)
                    if len(picked) >= 2:
                        break

            for fb in fallback_ids:
                if len(picked) >= 2:
                    break
                if fb not in picked:
                    picked.append(fb)
            return picked[:2] if picked else fallback_ids
        except self._TaskCancelledError:
            raise
        except Exception:
            return fallback_ids

    def _record_external_chunk_result(
        self,
        project_id: str,
        task_state: Dict[str, Any],
        chunk_id: str,
        src_text: str,
        cleaned_text: str,
        active_profile: Dict[str, Any],
        translated_by: str = "external",
        set_as_exemplar: bool = False,
        write_exemplar_preview: bool = False,
        request_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate cleaned translation, atomically persist checkpoint, and update task_state under lock."""
        ev = evaluate_translation(src_text, cleaned_text)
        with self._lock:
            p = self._paths(project_id)
            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            entry = checkpoint["chunks"][chunk_id]
            entry["text"] = cleaned_text
            entry["status"] = ev["status"]
            entry["provider"] = f"external:{active_profile['id']}"
            entry["translated_by"] = translated_by
            entry["manually_edited"] = False
            entry["len_ratio"] = ev["len_ratio"]
            entry["reason"] = ev["reason"]
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            entry["updated_at"] = int(time.time())
            if isinstance(request_meta, dict) and request_meta:
                entry["reasoning_effort_req"] = str(request_meta.get("reasoning_effort_req") or "")
                rt = request_meta.get("reasoning_tokens")
                if isinstance(rt, (int, float)) and not isinstance(rt, bool) and rt >= 0:
                    entry["reasoning_tokens"] = int(rt)
                else:
                    entry.pop("reasoning_tokens", None)
                up = str(request_meta.get("upstream_provider") or "").strip()[:80]
                if up:
                    entry["upstream_provider"] = up
                else:
                    entry.pop("upstream_provider", None)

            if set_as_exemplar and ev["status"] == "done":
                checkpoint["exemplar_chunk_id"] = chunk_id
                task_state["exemplar_chunk_id"] = chunk_id

            if checkpoint.get("stage") in ("init", "rules_ready", "pilot_approved"):
                checkpoint["stage"] = "running"

            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            if leaves and all(
                lf["state"].get("status") in ("done", "done_external") for lf in leaves
            ):
                checkpoint["stage"] = "completed"

            atomic_write_json(p["checkpoint"], checkpoint)
            if (set_as_exemplar or write_exemplar_preview) and ev["status"] == "done":
                atomic_write_text(p["exemplar_preview"], cleaned_text)

            if chunk_id not in task_state["completed"]:
                task_state["completed"].append(chunk_id)
            task_state["failed"].pop(chunk_id, None)
            task_state["abnormal_chunk_ids"] = [
                lf["chunk_id"]
                for lf in leaves
                if lf["state"].get("status") in ("refused", "blocked", "suspect")
            ]
        return ev

    def _record_external_chunk_failure(
        self,
        project_id: str,
        task_state: Dict[str, Any],
        chunk_id: str,
        error_msg: str,
    ) -> None:
        short_err = str(error_msg or "Unknown error").strip()[:160]
        with self._lock:
            task_state["failed"][chunk_id] = short_err[:80]
            task_state["last_error"] = short_err
            try:
                p = self._paths(project_id)
                _, checkpoint, _ = self._load_project_docs(project_id)
                if chunk_id in checkpoint.get("chunks", {}):
                    checkpoint["chunks"][chunk_id]["reason"] = f"External API error: {short_err}"
                    checkpoint["chunks"][chunk_id]["updated_at"] = int(time.time())
                    atomic_write_json(p["checkpoint"], checkpoint)
            except Exception:
                pass

    def start_external_translate(
        self,
        project_id: str,
        chunk_ids: Optional[Iterable[str]] = None,
        api_profile_id: Optional[str] = None,
        timeout_override: Optional[float] = None,
        execution_mode: str = "concurrent",
        concurrency: int = 3,
        scope: Optional[str] = None,
        lead_api_id: Optional[str] = None,
        use_exemplar: Optional[bool] = None,
        epoch_max_chunks: int = 8,
        epoch_max_chars: int = 30000,
        epoch_max_lanes: int = 1,
    ) -> Dict[str, Any]:
        """Dispatch 4-stage external API auto-translation in a non-blocking background thread."""
        eff_mode = str(execution_mode or "concurrent").strip().lower()
        if eff_mode not in ("concurrent", "epoch"):
            raise ValueError(f"Unsupported execution_mode: {execution_mode!r}. Use 'concurrent' or 'epoch'.")

        eff_concurrency = 1 if eff_mode == "epoch" else max(1, min(8, int(concurrency or 3)))
        eff_epoch_max_chunks = max(1, int(epoch_max_chunks or 8))
        eff_epoch_max_chars = max(1000, int(epoch_max_chars or 30000))
        eff_epoch_max_lanes = max(1, min(4, int(epoch_max_lanes or 1)))

        explicit_cids = [str(c).strip() for c in (chunk_ids or []) if str(c).strip()]
        if scope is None:
            eff_scope = "custom" if explicit_cids else "pending"
        else:
            eff_scope = str(scope).strip().lower()
            if eff_scope not in ("pending", "abnormal", "pilot_only", "custom"):
                raise ValueError(f"Unsupported scope: {scope!r}. Use pending/abnormal/pilot_only/custom.")

        profile = self._find_api_profile(api_profile_id)
        lead_id_clean = str(lead_api_id or "").strip()
        lead_profile = self._find_api_profile(lead_id_clean) if lead_id_clean else None

        with self._lock:
            # Per-project re-entrancy guard: at most 1 running/pausing external task per project_id
            for existing in self._bg_tasks.values():
                if existing.get("project_id") == project_id and existing.get("status") in ("running", "pausing"):
                    return {
                        "ok": False,
                        "rejected": True,
                        "reason": "task_already_running",
                        "message": f"Project '{project_id}' already has an active external task ({existing.get('status')}).",
                        "task_id": existing["task_id"],
                        "existing_task_id": existing["task_id"],
                        "status": "already_running",
                        "project_id": project_id,
                    }

            active_agent = self._get_active_agent_summary(project_id)
            if active_agent is not None:
                return {
                    "ok": False,
                    "rejected": True,
                    "reason": "agent_task_active",
                    "project_id": project_id,
                    "active_agent": active_agent,
                    "message": (
                        f"项目 '{project_id}' 当前正由 Agent 翻译中（切片 {', '.join(active_agent['chunk_ids'][:5])}），"
                        "为防止双写冲突已锁定外部 API 启动；不同任务可正常并行。"
                    ),
                }

            chunks_doc, checkpoint, _ = self._load_project_docs(project_id)
            leaves = self._iter_leaf_chunks(chunks_doc, checkpoint)
            leaf_map = {lf["chunk_id"]: lf for lf in leaves}

            existing_ex_id = str(checkpoint.get("exemplar_chunk_id") or "").strip()
            existing_ex_valid = bool(
                existing_ex_id
                and existing_ex_id in checkpoint.get("chunks", {})
                and checkpoint["chunks"][existing_ex_id].get("status") in ("done", "done_external")
                and str(checkpoint["chunks"][existing_ex_id].get("text") or "").strip()
            )
            if use_exemplar is None:
                eff_use_exemplar = True
            else:
                eff_use_exemplar = bool(use_exemplar)

            abnormal_initial_status: Dict[str, str] = {}
            if eff_scope == "custom":
                seen: set = set()
                cid_list: List[str] = []
                for cid in explicit_cids:
                    if cid in leaf_map and cid not in seen:
                        seen.add(cid)
                        cid_list.append(cid)
            elif eff_scope == "pending":
                cid_list = [
                    lf["chunk_id"]
                    for lf in leaves
                    if lf["state"].get("status") in ("pending", "retry_pending")
                ]
            elif eff_scope == "abnormal":
                cid_list = []
                for lf in leaves:
                    st = lf["state"].get("status")
                    if st in ("refused", "suspect", "blocked"):
                        cid_list.append(lf["chunk_id"])
                        abnormal_initial_status[lf["chunk_id"]] = st
            else:  # pilot_only
                pending_leaves = [
                    lf["chunk_id"]
                    for lf in leaves
                    if lf["state"].get("status") in ("pending", "retry_pending")
                ]
                cid_list = pending_leaves[:1] if pending_leaves else ([leaves[0]["chunk_id"]] if leaves else [])

            pending_total = sum(
                1
                for lf in leaves
                if lf["state"].get("status") in ("pending", "retry_pending", "in_progress")
            )
            abnormal_total = sum(
                1
                for lf in leaves
                if lf["state"].get("status") in ("refused", "blocked", "suspect")
            )
            if leaves and eff_scope == "pilot_only" and pending_total == 0:
                return {
                    "ok": False,
                    "rejected": True,
                    "reason": "job_already_completed",
                    "project_id": project_id,
                    "message": (
                        "该文件对应的翻译任务已全部完成，无需重复打样；"
                        "如需重新从头打样翻译，请先在「历史任务与缓存库」中删除该任务缓存。"
                    ),
                }
            if leaves and eff_scope == "pending" and pending_total == 0 and abnormal_total == 0:
                return {
                    "ok": False,
                    "rejected": True,
                    "reason": "job_already_completed",
                    "project_id": project_id,
                    "message": (
                        "该文件对应的翻译任务已全部完成，无需重复直翻；"
                        "如需重新从头翻译，请先在「历史任务与缓存库」中删除该任务缓存。"
                    ),
                }

            existing_fw_lane_count = 0
            if eff_mode == "epoch" and eff_scope not in ("pilot_only", "custom"):
                raw_old_fw = checkpoint.get("flywheel")
                if isinstance(raw_old_fw, dict) and isinstance(raw_old_fw.get("lanes"), list):
                    valid_old_ln = [
                        ln
                        for ln in raw_old_fw["lanes"]
                        if isinstance(ln, dict)
                        and (
                            (isinstance(ln.get("chunk_ids"), list) and len(ln["chunk_ids"]) > 0)
                            or (isinstance(ln.get("chunk_indices"), list) and len(ln["chunk_indices"]) > 0)
                        )
                    ]
                    if valid_old_ln:
                        existing_fw_lane_count = len(valid_old_ln)

            initial_effective_lanes = (
                existing_fw_lane_count
                if existing_fw_lane_count > 0
                else (
                    _compute_effective_epoch_lanes(len(cid_list), eff_epoch_max_lanes, eff_epoch_max_chunks)
                    if eff_mode == "epoch" and eff_scope not in ("pilot_only", "custom")
                    else 1
                )
            )

            task_id = f"ext_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            cancel_event = threading.Event()
            task_state: Dict[str, Any] = {
                "task_id": task_id,
                "project_id": project_id,
                "api_profile_id": profile["id"],
                "lead_api_id": lead_profile["id"] if lead_profile else "",
                "execution_mode": eff_mode,
                "concurrency": eff_concurrency,
                "epoch_max_lanes": eff_epoch_max_lanes,
                "effective_lanes": initial_effective_lanes,
                "scope": eff_scope,
                "chunk_ids": list(cid_list),
                "total": len(cid_list),
                "status": "running",
                "phase": "initializing",
                "completed": [],
                "failed": {},
                "running_chunks": [],
                "exemplar_chunk_id": existing_ex_id if existing_ex_valid else "",
                "pilot_used_main": False,
                "abnormal_chunk_ids": [
                    lf["chunk_id"]
                    for lf in leaves
                    if lf["state"].get("status") in ("refused", "blocked", "suspect")
                ],
                "discovered_terms_count": len(checkpoint.get("discovered_terms") or [])
                if isinstance(checkpoint.get("discovered_terms"), list)
                else 0,
                "exported_path": "",
                "last_error": "",
                "cancel_requested": False,
                "started_at": time.time(),
                "finished_at": None,
            }
            self._bg_tasks[task_id] = task_state
            self._bg_cancel_events[task_id] = cancel_event

        def _set_phase(phase_name: str) -> None:
            with self._lock:
                if not cancel_event.is_set() or phase_name in ("pausing", "paused", "cancelling", "cancelled"):
                    task_state["phase"] = phase_name

        def _mark_running(cid: str, active: bool) -> None:
            with self._lock:
                rc: List[str] = task_state["running_chunks"]
                if active:
                    if cid not in rc:
                        rc.append(cid)
                else:
                    if cid in rc:
                        rc.remove(cid)

        def _worker() -> None:
            try:
                with self._lock:
                    chunks_doc_0, checkpoint_0, rules_0 = self._load_project_docs(project_id)
                    leaves_0 = self._iter_leaf_chunks(chunks_doc_0, checkpoint_0)
                    static_system_prompt = self._build_static_system_prompt(project_id, rules_0)
                    persisted_ex = str(checkpoint_0.get("exemplar_chunk_id") or "").strip()
                    has_persisted_ex = bool(
                        persisted_ex
                        and persisted_ex in checkpoint_0.get("chunks", {})
                        and checkpoint_0["chunks"][persisted_ex].get("status") in ("done", "done_external")
                        and str(checkpoint_0["chunks"][persisted_ex].get("text") or "").strip()
                    )

                exemplar_cid = persisted_ex if has_persisted_ex else ""

                # -----------------------------------------------------------
                # Stage 1 & 2: Disposable Exemplar Selection + Lead/Main Pilot
                # -----------------------------------------------------------
                need_pilot_stage12 = (
                    eff_use_exemplar
                    and eff_scope not in ("abnormal", "custom")
                    and not has_persisted_ex
                    and len(leaves_0) >= 3
                )

                if need_pilot_stage12:
                    if cancel_event.is_set():
                        raise self._TaskCancelledError()
                    pilot_prof = lead_profile if lead_profile is not None else profile
                    pilot_by = "lead_exemplar" if lead_profile is not None else "main_exemplar"
                    if lead_profile is None:
                        with self._lock:
                            task_state["pilot_used_main"] = True
                    _set_phase("selecting_exemplar")
                    pending_pool = [
                        lf
                        for lf in leaves_0
                        if lf["state"].get("status") in ("pending", "retry_pending")
                    ]
                    cand_pool = pending_pool if len(pending_pool) >= 3 else leaves_0
                    prescored = self._prescore_exemplar_candidates(cand_pool, max_candidates=5)
                    top2_ids = self._select_exemplar_candidates_with_model(
                        profile=profile,
                        candidates=prescored,
                        cancel_event=cancel_event,
                        timeout_override=timeout_override,
                    )

                    _set_phase("pilot_exemplar")
                    pilot_errors: List[str] = []
                    for cand_cid in top2_ids:
                        if cancel_event.is_set():
                            raise self._TaskCancelledError()
                        with self._lock:
                            cd_p, cp_p, _ = self._load_project_docs(project_id)
                            cand_src = self._get_chunk_source_text(cd_p, cp_p, cand_cid)
                        pilot_msgs = [
                            {"role": "system", "content": static_system_prompt},
                            self._build_chunk_user_message(cand_src),
                        ]
                        _mark_running(cand_cid, True)
                        try:
                            raw_pilot = self._call_external_completion_with_retry(
                                profile=pilot_prof,
                                messages=pilot_msgs,
                                cancel_event=cancel_event,
                                timeout_override=timeout_override,
                            )
                            pilot_meta = self._pop_last_external_meta()
                            cleaned_pilot = _clean_external_output(raw_pilot)
                            ev_pilot = evaluate_translation(cand_src, cleaned_pilot)
                            if ev_pilot["status"] == "done":
                                self._record_external_chunk_result(
                                    project_id=project_id,
                                    task_state=task_state,
                                    chunk_id=cand_cid,
                                    src_text=cand_src,
                                    cleaned_text=cleaned_pilot,
                                    active_profile=pilot_prof,
                                    translated_by=pilot_by,
                                    set_as_exemplar=True,
                                    request_meta=pilot_meta,
                                )
                                exemplar_cid = cand_cid
                                if eff_scope == "pilot_only":
                                    with self._lock:
                                        task_state["chunk_ids"] = [cand_cid]
                                        task_state["total"] = 1
                                break
                            pilot_errors.append(
                                f"chunk {cand_cid} {ev_pilot['status']}: {ev_pilot.get('reason', '')}"
                            )
                        except self._TaskCancelledError:
                            raise
                        except Exception as exc:
                            pilot_errors.append(f"chunk {cand_cid} error: {exc}")
                        finally:
                            _mark_running(cand_cid, False)

                    if not exemplar_cid and pilot_errors:
                        warn_prefix = (
                            "Lead exemplar fallback warning: "
                            if lead_profile is not None
                            else "Main exemplar fallback warning: "
                        )
                        warn_msg = (warn_prefix + "; ".join(pilot_errors))[:160]
                        with self._lock:
                            task_state["last_error"] = warn_msg
                            if eff_scope == "pilot_only":
                                target_fail_cid = top2_ids[0] if top2_ids else "pilot"
                                task_state["failed"][target_fail_cid] = warn_msg[:80]

                    if eff_scope == "pilot_only":
                        return

                elif eff_scope == "pilot_only":
                    if cancel_event.is_set():
                        raise self._TaskCancelledError()
                    if has_persisted_ex:
                        # Already has a persisted done exemplar; nothing to redo
                        with self._lock:
                            task_state["exemplar_chunk_id"] = exemplar_cid
                            task_state["chunk_ids"] = [exemplar_cid]
                            task_state["total"] = 1
                            if exemplar_cid not in task_state["completed"]:
                                task_state["completed"].append(exemplar_cid)
                        return
                    if not cid_list:
                        return
                    target_cid = cid_list[0]
                    pilot_prof = lead_profile if lead_profile is not None else profile
                    pilot_by = "lead_exemplar" if lead_profile is not None else "main_exemplar"
                    if lead_profile is None:
                        with self._lock:
                            task_state["pilot_used_main"] = True
                    _set_phase("pilot_exemplar")
                    with self._lock:
                        cd_p, cp_p, _ = self._load_project_docs(project_id)
                        cand_src = self._get_chunk_source_text(cd_p, cp_p, target_cid)
                    pilot_msgs = [
                        {"role": "system", "content": static_system_prompt},
                        self._build_chunk_user_message(cand_src),
                    ]
                    _mark_running(target_cid, True)
                    try:
                        raw_p = self._call_external_completion_with_retry(
                            profile=pilot_prof,
                            messages=pilot_msgs,
                            cancel_event=cancel_event,
                            timeout_override=timeout_override,
                        )
                        p_meta = self._pop_last_external_meta()
                        cleaned_p = _clean_external_output(raw_p)
                        self._record_external_chunk_result(
                            project_id=project_id,
                            task_state=task_state,
                            chunk_id=target_cid,
                            src_text=cand_src,
                            cleaned_text=cleaned_p,
                            active_profile=pilot_prof,
                            translated_by=pilot_by,
                            set_as_exemplar=True,
                            write_exemplar_preview=True,
                            request_meta=p_meta,
                        )
                    except self._TaskCancelledError:
                        raise
                    except Exception as exc:
                        self._record_external_chunk_failure(project_id, task_state, target_cid, str(exc))
                    finally:
                        _mark_running(target_cid, False)
                    return

                # -----------------------------------------------------------
                # Stage 3 & 4: Clean Fixed-Prefix Main Flywheel / Abnormal Routing
                # -----------------------------------------------------------
                fixed_prefix_messages: List[Dict[str, str]] = [
                    {"role": "system", "content": static_system_prompt}
                ]
                if eff_use_exemplar and exemplar_cid:
                    with self._lock:
                        cd_ex, cp_ex, _ = self._load_project_docs(project_id)
                        ex_entry = cp_ex.get("chunks", {}).get(exemplar_cid, {})
                        if (
                            ex_entry.get("status") in ("done", "done_external")
                            and str(ex_entry.get("text") or "").strip()
                        ):
                            ex_src = self._get_chunk_source_text(cd_ex, cp_ex, exemplar_cid)
                            ex_dst = str(ex_entry["text"])
                            fixed_prefix_messages.append(self._build_chunk_user_message(ex_src))
                            fixed_prefix_messages.append({"role": "assistant", "content": ex_dst})

                # Exclude the exemplar chunk if it was just translated in Stage 2 of this same task
                with self._lock:
                    already_done_in_task = set(task_state["completed"])
                remaining_ids = [cid for cid in cid_list if cid not in already_done_in_task]

                def _profile_for_chunk(cid: str) -> Dict[str, Any]:
                    if eff_scope == "abnormal":
                        orig_st = abnormal_initial_status.get(cid, "")
                        if orig_st == "suspect" and lead_profile is not None:
                            return lead_profile
                        # refused / blocked MUST stay on main permissive profile
                        return profile
                    return profile

                def _translate_single_concurrent(cid: str) -> None:
                    if cancel_event.is_set():
                        return
                    active_prof = _profile_for_chunk(cid)
                    with self._lock:
                        cd_c, cp_c, _ = self._load_project_docs(project_id)
                        src_text = self._get_chunk_source_text(cd_c, cp_c, cid)
                        prev_ctx, is_src_fb = self._get_prev_context_with_fallback(
                            cd_c, cp_c, cid, max_lines=5
                        )
                    user_msg = self._build_chunk_user_message(src_text, prev_ctx, is_src_fb)
                    req_messages = list(fixed_prefix_messages) + [user_msg]

                    _mark_running(cid, True)
                    try:
                        raw_out = self._call_external_completion_with_retry(
                            profile=active_prof,
                            messages=req_messages,
                            cancel_event=cancel_event,
                            timeout_override=timeout_override,
                        )
                        req_meta = self._pop_last_external_meta()
                        cleaned_out = _clean_external_output(raw_out)
                        self._record_external_chunk_result(
                            project_id=project_id,
                            task_state=task_state,
                            chunk_id=cid,
                            src_text=src_text,
                            cleaned_text=cleaned_out,
                            active_profile=active_prof,
                            translated_by="external",
                            request_meta=req_meta,
                        )
                    except self._TaskCancelledError:
                        return
                    except Exception as exc:
                        self._record_external_chunk_failure(project_id, task_state, cid, str(exc))
                    finally:
                        _mark_running(cid, False)

                track_flywheel = eff_mode == "epoch" and eff_scope not in ("pilot_only", "custom")
                leaf_index_map: Dict[str, int] = {
                    lf["chunk_id"]: idx for idx, lf in enumerate(leaves_0, start=1)
                }
                leaf_pos_map: Dict[str, int] = {
                    lf["chunk_id"]: idx for idx, lf in enumerate(leaves_0)
                }
                index_to_leaf_cid: Dict[int, str] = {
                    idx: lf["chunk_id"] for idx, lf in enumerate(leaves_0, start=1)
                }
                valid_leaf_set: set = set(leaf_index_map.keys())
                existing_terms_set: set = self._collect_existing_glossary_srcs(rules_0)
                with self._lock:
                    _, cp_terms_0, _ = self._load_project_docs(project_id)
                    for prev_t in cp_terms_0.get("discovered_terms") or []:
                        if isinstance(prev_t, dict):
                            ps = str(prev_t.get("src") or "").strip()
                            if ps:
                                existing_terms_set.add(ps)

                def _extract_existing_flywheel_lanes(cp_obj: Dict[str, Any]) -> Optional[List[List[str]]]:
                    """Extract valid persisted flywheel lane chunk_id partitions if present."""
                    raw_fw = cp_obj.get("flywheel")
                    if not isinstance(raw_fw, dict):
                        return None
                    raw_lanes = raw_fw.get("lanes")
                    if not isinstance(raw_lanes, list) or not raw_lanes:
                        return None
                    extracted: List[List[str]] = []
                    has_any_valid = False
                    for ln in raw_lanes:
                        if not isinstance(ln, dict):
                            return None
                        raw_list = ln.get("chunk_ids")
                        if not isinstance(raw_list, list) or not raw_list:
                            raw_list = ln.get("chunk_indices")
                        if not isinstance(raw_list, list):
                            return None
                        lane_cids_clean: List[str] = []
                        seen_lc: set = set()
                        for item in raw_list:
                            cid_cand = ""
                            if isinstance(item, int) and not isinstance(item, bool):
                                cid_cand = index_to_leaf_cid.get(item, "")
                            else:
                                cid_s = str(item).strip()
                                if cid_s in valid_leaf_set:
                                    cid_cand = cid_s
                                elif cid_s.isdigit():
                                    cid_cand = index_to_leaf_cid.get(int(cid_s), "")
                            if cid_cand and cid_cand in valid_leaf_set and cid_cand not in seen_lc:
                                seen_lc.add(cid_cand)
                                lane_cids_clean.append(cid_cand)
                        if lane_cids_clean:
                            has_any_valid = True
                        extracted.append(lane_cids_clean)
                    return extracted if has_any_valid else None

                def _extract_latest_story_state(rounds_list: List[Dict[str, Any]]) -> str:
                    """Pick latest valid story state: prefer latest summarized.summary, else latest inherited_summary."""
                    for rd in reversed(rounds_list):
                        if not isinstance(rd, dict):
                            continue
                        if rd.get("status") == "summarized":
                            s_txt = str(rd.get("summary") or "").strip()
                            if s_txt:
                                return s_txt
                    for rd in reversed(rounds_list):
                        if not isinstance(rd, dict):
                            continue
                        inh_txt = str(rd.get("inherited_summary") or "").strip()
                        if inh_txt:
                            return inh_txt
                    return ""

                def _extract_story_state_before(rounds_list: List[Dict[str, Any]], target_idx: int) -> str:
                    """Pick latest summarized story state whose end_chunk precedes target_idx (anti-spoiler)."""
                    if target_idx <= 0:
                        return _extract_latest_story_state(rounds_list)
                    for rd in reversed(rounds_list):
                        if not isinstance(rd, dict):
                            continue
                        if rd.get("status") == "summarized":
                            end_c = int(rd.get("end_chunk") or 0)
                            if 0 < end_c < target_idx:
                                s_txt = str(rd.get("summary") or "").strip()
                                if s_txt:
                                    return s_txt
                    return ""

                def _init_flywheel_lanes(
                    lane_cid_lists_init: List[List[str]],
                    resume_existing: bool = False,
                    tracked_lane_cid_lists: Optional[List[List[str]]] = None,
                ) -> Dict[int, Dict[str, Any]]:
                    """Initialize or resume checkpoint['flywheel'] for Epoch mode and return per-lane runtime ctx."""
                    lane_ctxs: Dict[int, Dict[str, Any]] = {}
                    if not lane_cid_lists_init:
                        return lane_ctxs
                    with self._lock:
                        p = self._paths(project_id)
                        cd_fw, cp_fw, _ = self._load_project_docs(project_id)
                        cp_chunks_fw = cp_fw.get("chunks", {})
                        old_fw = cp_fw.get("flywheel") if isinstance(cp_fw.get("flywheel"), dict) else None
                        old_lanes = (
                            old_fw.get("lanes")
                            if (old_fw and isinstance(old_fw.get("lanes"), list))
                            else []
                        )
                        lanes_doc: List[Dict[str, Any]] = []
                        new_bf_cids: List[str] = []
                        for l_idx, l_cids in enumerate(lane_cid_lists_init):
                            preserved_rounds: List[Dict[str, Any]] = []
                            inherited_state = ""
                            tracked_cids: List[str] = []
                            initial_epoch_history: List[Tuple[Dict[str, str], Dict[str, str]]] = []
                            round_num = 1
                            round_cids: List[str] = []
                            carried_round_chars = 0
                            old_lane_status = ""
                            is_backfill = False
                            last_done_pos: Optional[int] = None

                            if resume_existing and l_idx < len(old_lanes) and isinstance(old_lanes[l_idx], dict):
                                old_ln = old_lanes[l_idx]
                                old_lane_status = str(old_ln.get("status") or "")
                                for rd in old_ln.get("rounds") or []:
                                    if isinstance(rd, dict):
                                        preserved_rounds.append(copy.deepcopy(rd))

                                if tracked_lane_cid_lists is not None and l_idx < len(tracked_lane_cid_lists):
                                    tracked_cids = list(tracked_lane_cid_lists[l_idx])
                                else:
                                    old_cids = old_ln.get("chunk_ids")
                                    if isinstance(old_cids, list):
                                        seen_tc: set = set()
                                        for oc in old_cids:
                                            oc_s = str(oc).strip()
                                            if oc_s and oc_s not in seen_tc:
                                                seen_tc.add(oc_s)
                                                tracked_cids.append(oc_s)
                                if not tracked_cids:
                                    tracked_cids = list(l_cids)

                                max_recorded_end = max(
                                    (int(r.get("end_chunk") or 0) for r in preserved_rounds),
                                    default=0,
                                )
                                max_pending_idx = max(
                                    (leaf_index_map.get(c, 0) for c in l_cids),
                                    default=0,
                                )
                                max_done_idx = max(
                                    (
                                        leaf_index_map.get(c, 0)
                                        for c in tracked_cids
                                        if c != exemplar_cid
                                        and cp_chunks_fw.get(c, {}).get("status") in ("done", "done_external")
                                    ),
                                    default=0,
                                )
                                is_backfill = bool(
                                    l_cids
                                    and (
                                        (max_done_idx > 0 and max_pending_idx < max_done_idx)
                                        or (
                                            preserved_rounds
                                            and (
                                                preserved_rounds[-1].get("status") == "tail_no_reset"
                                                or (max_recorded_end > 0 and max_pending_idx <= max_recorded_end)
                                            )
                                        )
                                    )
                                )

                                if is_backfill:
                                    round_num = 1
                                    round_cids = []
                                    carried_round_chars = 0
                                    inherited_state = _extract_story_state_before(
                                        preserved_rounds,
                                        leaf_index_map.get(l_cids[0], 0),
                                    )
                                    new_bf_cids.extend(l_cids)
                                else:
                                    inherited_state = _extract_latest_story_state(preserved_rounds)
                                    # Resume active (or interrupted summarizing) tail round seamlessly
                                    if preserved_rounds and preserved_rounds[-1].get("status") in ("active", "summarizing"):
                                        active_rd = preserved_rounds[-1]
                                        if l_cids and active_rd.get("status") == "summarizing":
                                            active_rd["status"] = "active"
                                        round_num = int(active_rd.get("round") or 1)
                                        saved_rcids = active_rd.get("chunk_ids")
                                        if isinstance(saved_rcids, list) and saved_rcids:
                                            round_cids = [
                                                str(c).strip()
                                                for c in saved_rcids
                                                if str(c).strip() in valid_leaf_set
                                            ]
                                        else:
                                            r_start = int(active_rd.get("start_chunk") or 0)
                                            r_end = int(active_rd.get("end_chunk") or 0)
                                            if r_start > 0 and r_end >= r_start:
                                                round_cids = [
                                                    c
                                                    for c in tracked_cids
                                                    if r_start <= leaf_index_map.get(c, 0) <= r_end
                                                    and cp_chunks_fw.get(c, {}).get("status") in ("done", "done_external")
                                                ]
                                    else:
                                        round_num = max(
                                            (int(r.get("round") or 0) for r in preserved_rounds),
                                            default=0,
                                        ) + 1
                                        round_cids = []

                                # Warm handoff context for this resumed lane's first pending chunk
                                warm_prev_cid = ""
                                if l_cids:
                                    first_cid = l_cids[0]
                                    first_pos = leaf_pos_map.get(first_cid)
                                    if first_pos is not None and first_pos > 0:
                                        prev_cid = leaves_0[first_pos - 1]["chunk_id"]
                                        prev_entry = cp_chunks_fw.get(prev_cid, {})
                                        prev_dst = str(prev_entry.get("text") or "")
                                        if (
                                            prev_entry.get("status") in ("done", "done_external")
                                            and prev_dst.strip()
                                        ):
                                            prev_src = self._get_chunk_source_text(cd_fw, cp_fw, prev_cid)
                                            prev_u = self._build_chunk_user_message(prev_src)
                                            if inherited_state:
                                                prev_u = _inject_story_state_into_user_message(
                                                    prev_u, inherited_state
                                                )
                                            initial_epoch_history = [
                                                (prev_u, {"role": "assistant", "content": prev_dst})
                                            ]
                                            warm_prev_cid = prev_cid
                                            last_done_pos = leaf_pos_map.get(warm_prev_cid)

                                # Accumulate prior round chars excluding warm_prev_cid (already counted in epoch_history)
                                if not is_backfill:
                                    for rc in round_cids:
                                        if rc == warm_prev_cid:
                                            continue
                                        rc_entry = cp_chunks_fw.get(rc, {})
                                        rc_dst = str(rc_entry.get("text") or "")
                                        rc_src = self._get_chunk_source_text(cd_fw, cp_fw, rc)
                                        carried_round_chars += len(rc_src) + len(rc_dst)
                            else:
                                tracked_cids = list(l_cids)
                                round_num = 1
                                round_cids = []
                                carried_round_chars = 0

                            indices = [leaf_index_map.get(c, 0) for c in tracked_cids if leaf_index_map.get(c, 0) > 0]
                            done_n = sum(
                                1
                                for c in tracked_cids
                                if cp_chunks_fw.get(c, {}).get("status") in ("done", "done_external")
                            )
                            total_n = len(tracked_cids)
                            pct_val = round((done_n * 100.0) / total_n, 1) if total_n > 0 else 0.0

                            if l_cids:
                                lane_status_init = "running"
                            elif total_n > 0 and done_n >= total_n:
                                lane_status_init = "done"
                            elif old_lane_status:
                                lane_status_init = old_lane_status
                            else:
                                lane_status_init = "done"

                            lanes_doc.append(
                                {
                                    "lane_index": l_idx,
                                    "start_chunk": min(indices) if indices else 0,
                                    "end_chunk": max(indices) if indices else 0,
                                    "chunk_ids": tracked_cids,
                                    "total_chunks": total_n,
                                    "done_chunks": done_n,
                                    "progress_pct": pct_val,
                                    "status": lane_status_init,
                                    "rounds": preserved_rounds,
                                }
                            )
                            lane_ctxs[l_idx] = {
                                "epoch_history": initial_epoch_history,
                                "story_state": inherited_state,
                                "round_num": round_num,
                                "round_cids": round_cids,
                                "carried_round_chars": carried_round_chars,
                                "is_backfill": is_backfill,
                                "preserved_rounds": preserved_rounds,
                                "last_done_pos": last_done_pos,
                            }

                        if track_flywheel:
                            new_fw_doc: Dict[str, Any] = {
                                "execution_mode": "epoch",
                                "effective_lanes": len(lanes_doc),
                                "epoch_max_chunks": eff_epoch_max_chunks,
                                "epoch_max_chars": eff_epoch_max_chars,
                                "updated_at": int(time.time()),
                                "lanes": lanes_doc,
                            }
                            old_bf = old_fw.get("backfill") if (old_fw and isinstance(old_fw.get("backfill"), dict)) else None
                            if new_bf_cids:
                                merged_bf_cids: List[str] = []
                                seen_bf: set = set()
                                for bc in (old_bf.get("chunk_ids") or []) if old_bf else []:
                                    bc_s = str(bc).strip()
                                    if bc_s and bc_s not in seen_bf:
                                        seen_bf.add(bc_s)
                                        merged_bf_cids.append(bc_s)
                                for bc in new_bf_cids:
                                    if bc not in seen_bf:
                                        seen_bf.add(bc)
                                        merged_bf_cids.append(bc)
                                bf_done_n = sum(
                                    1
                                    for c in merged_bf_cids
                                    if cp_chunks_fw.get(c, {}).get("status") in ("done", "done_external")
                                )
                                bf_total_n = len(merged_bf_cids)
                                bf_pct = round((bf_done_n * 100.0) / bf_total_n, 1) if bf_total_n > 0 else 0.0
                                new_fw_doc["backfill"] = {
                                    "chunk_ids": merged_bf_cids,
                                    "total_chunks": bf_total_n,
                                    "done_chunks": bf_done_n,
                                    "progress_pct": bf_pct,
                                    "status": "running",
                                    "rounds": copy.deepcopy(old_bf.get("rounds") or []) if old_bf else [],
                                }
                            elif old_bf is not None:
                                new_fw_doc["backfill"] = copy.deepcopy(old_bf)

                            cp_fw["flywheel"] = new_fw_doc
                            if not isinstance(cp_fw.get("discovered_terms"), list):
                                cp_fw["discovered_terms"] = []
                            atomic_write_json(p["checkpoint"], cp_fw)
                    return lane_ctxs

                def _persist_flywheel_update(
                    lane_index: int,
                    round_entry: Optional[Dict[str, Any]] = None,
                    lane_status: Optional[str] = None,
                    new_terms: Optional[List[Dict[str, str]]] = None,
                    is_backfill: bool = False,
                    backfill_round_entry: Optional[Dict[str, Any]] = None,
                    backfill_status: Optional[str] = None,
                ) -> None:
                    if not track_flywheel:
                        return
                    with self._lock:
                        p = self._paths(project_id)
                        _, cp_fw, _ = self._load_project_docs(project_id)
                        fw = cp_fw.get("flywheel")
                        if not isinstance(fw, dict):
                            return
                        lanes_list = fw.get("lanes")
                        if not isinstance(lanes_list, list) or lane_index >= len(lanes_list):
                            return
                        ln_doc = lanes_list[lane_index]
                        cp_chunks_fw = cp_fw.get("chunks", {})
                        tracked_cids = ln_doc.get("chunk_ids") or []
                        done_n = sum(
                            1
                            for c in tracked_cids
                            if cp_chunks_fw.get(c, {}).get("status") in ("done", "done_external")
                        )
                        total_n = max(len(tracked_cids), int(ln_doc.get("total_chunks") or 0))
                        ln_doc["done_chunks"] = done_n
                        ln_doc["total_chunks"] = total_n
                        ln_doc["progress_pct"] = round((done_n * 100.0) / total_n, 1) if total_n > 0 else 0.0
                        if lane_status is not None:
                            ln_doc["status"] = lane_status
                        if not is_backfill and round_entry is not None:
                            rounds_arr = ln_doc.setdefault("rounds", [])
                            rno = int(round_entry.get("round") or 1)
                            replaced = False
                            for idx_r, existing_r in enumerate(rounds_arr):
                                if isinstance(existing_r, dict) and int(existing_r.get("round") or 0) == rno:
                                    rounds_arr[idx_r] = round_entry
                                    replaced = True
                                    break
                            if not replaced:
                                rounds_arr.append(round_entry)

                        bf_doc = fw.get("backfill")
                        if isinstance(bf_doc, dict):
                            bf_cids = bf_doc.get("chunk_ids") or []
                            bf_done = sum(
                                1
                                for c in bf_cids
                                if cp_chunks_fw.get(c, {}).get("status") in ("done", "done_external")
                            )
                            bf_total = max(len(bf_cids), int(bf_doc.get("total_chunks") or 0))
                            bf_doc["done_chunks"] = bf_done
                            bf_doc["total_chunks"] = bf_total
                            bf_doc["progress_pct"] = round((bf_done * 100.0) / bf_total, 1) if bf_total > 0 else 0.0
                            if bf_total > 0 and bf_done >= bf_total:
                                bf_doc["status"] = "done"
                            elif backfill_status is not None:
                                bf_doc["status"] = backfill_status
                            if backfill_round_entry is not None:
                                bf_rounds_arr = bf_doc.setdefault("rounds", [])
                                bf_rno = int(backfill_round_entry.get("round") or 1)
                                bf_replaced = False
                                for idx_br, existing_br in enumerate(bf_rounds_arr):
                                    if isinstance(existing_br, dict) and int(existing_br.get("round") or 0) == bf_rno:
                                        bf_rounds_arr[idx_br] = backfill_round_entry
                                        bf_replaced = True
                                        break
                                if not bf_replaced:
                                    bf_rounds_arr.append(backfill_round_entry)

                        if new_terms:
                            disc_list = cp_fw.setdefault("discovered_terms", [])
                            if not isinstance(disc_list, list):
                                disc_list = []
                                cp_fw["discovered_terms"] = disc_list
                            disc_seen = {
                                str(x.get("src") or "").strip()
                                for x in disc_list
                                if isinstance(x, dict) and str(x.get("src") or "").strip()
                            }
                            rno_for_term = int(((round_entry if not is_backfill else backfill_round_entry) or {}).get("round") or 1)
                            for tm in new_terms:
                                t_src = str(tm.get("src") or "").strip()
                                t_dst = str(tm.get("dst") or "").strip()
                                t_info = str(tm.get("info") or "").strip()
                                if t_src and t_dst and t_src not in disc_seen:
                                    disc_seen.add(t_src)
                                    disc_list.append(
                                        {
                                            "src": t_src,
                                            "dst": t_dst,
                                            "info": t_info,
                                            "lane": lane_index + 1,
                                            "round": rno_for_term,
                                        }
                                    )
                            task_state["discovered_terms_count"] = len(disc_list)

                        fw["updated_at"] = int(time.time())
                        atomic_write_json(p["checkpoint"], cp_fw)

                def _make_round_entry(
                    round_num: int,
                    round_cids: List[str],
                    status: str,
                    trigger_reason: str = "none",
                    summary: str = "",
                    inherited_summary: str = "",
                    terms: Optional[List[Dict[str, str]]] = None,
                    error: str = "",
                ) -> Dict[str, Any]:
                    idxs = [leaf_index_map.get(c, 0) for c in round_cids if leaf_index_map.get(c, 0) > 0]
                    return {
                        "round": int(round_num),
                        "start_chunk": min(idxs) if idxs else 0,
                        "end_chunk": max(idxs) if idxs else 0,
                        "chunk_count": len(round_cids),
                        "chunk_ids": list(round_cids),
                        "status": status,
                        "trigger_reason": trigger_reason,
                        "summary": str(summary or "")[:MAX_STORY_STATE_CHARS],
                        "inherited_summary": str(inherited_summary or "")[:MAX_STORY_STATE_CHARS],
                        "terms": list(terms or []),
                        "error": str(error or "")[:120],
                    }

                def _run_epoch_lane(
                    lane_index: int,
                    lane_cids: List[str],
                    lane_ctx: Optional[Dict[str, Any]] = None,
                    has_more_after_batch: bool = False,
                ) -> Dict[str, Any]:
                    ctx: Dict[str, Any] = (
                        lane_ctx
                        if lane_ctx is not None
                        else {
                            "epoch_history": [],
                            "story_state": "",
                            "round_num": 1,
                            "round_cids": [],
                            "carried_round_chars": 0,
                            "is_backfill": False,
                            "preserved_rounds": [],
                            "last_done_pos": None,
                        }
                    )
                    is_bf = bool(ctx.get("is_backfill"))
                    epoch_history: List[Tuple[Dict[str, str], Dict[str, str]]] = ctx["epoch_history"]
                    for pos, cid in enumerate(lane_cids):
                        if cancel_event.is_set():
                            _persist_flywheel_update(
                                lane_index,
                                lane_status="paused",
                                is_backfill=is_bf,
                                backfill_status="paused" if is_bf else None,
                            )
                            return ctx

                        cur_pos = leaf_pos_map.get(cid)
                        last_done_pos = ctx.get("last_done_pos")
                        if (
                            last_done_pos is not None
                            and cur_pos is not None
                            and cur_pos > last_done_pos + 1
                            and cur_pos > 0
                        ):
                            prev_cid_j = leaves_0[cur_pos - 1]["chunk_id"]
                            with self._lock:
                                cd_j, cp_j, _ = self._load_project_docs(project_id)
                                prev_entry_j = cp_j.get("chunks", {}).get(prev_cid_j, {})
                                prev_dst_j = str(prev_entry_j.get("text") or "")
                                prev_done_j = (
                                    prev_entry_j.get("status") in ("done", "done_external")
                                    and bool(prev_dst_j.strip())
                                )
                                prev_src_j = (
                                    self._get_chunk_source_text(cd_j, cp_j, prev_cid_j)
                                    if prev_done_j
                                    else ""
                                )
                            if prev_done_j:
                                epoch_history[:] = []
                                ctx["round_cids"] = []
                                ctx["carried_round_chars"] = 0
                                prev_u_j = self._build_chunk_user_message(prev_src_j)
                                state_before = _extract_story_state_before(
                                    ctx.get("preserved_rounds") or [],
                                    leaf_index_map.get(cid, 0),
                                )
                                ctx["story_state"] = state_before
                                if state_before:
                                    prev_u_j = _inject_story_state_into_user_message(prev_u_j, state_before)
                                epoch_history.append(
                                    (prev_u_j, {"role": "assistant", "content": prev_dst_j})
                                )

                        active_prof = _profile_for_chunk(cid)
                        is_cold_seam_head = lane_index > 0 and pos == 0 and not epoch_history
                        with self._lock:
                            cd_c, cp_c, _ = self._load_project_docs(project_id)
                            src_text = self._get_chunk_source_text(cd_c, cp_c, cid)
                            if is_cold_seam_head:
                                prev_ctx, is_src_fb = self._get_prev_context_with_fallback(
                                    cd_c,
                                    cp_c,
                                    cid,
                                    max_lines=5,
                                    max_chars=400,
                                    source_fallback_max_chars=600,
                                    source_fallback_max_lines=25,
                                    prefer_line_boundary=True,
                                )
                            else:
                                prev_ctx, is_src_fb = self._get_prev_context_with_fallback(
                                    cd_c, cp_c, cid, max_lines=5
                                )
                        current_user_msg = self._build_chunk_user_message(src_text, prev_ctx, is_src_fb)
                        req_messages = list(fixed_prefix_messages)
                        for hist_u, hist_a in epoch_history:
                            req_messages.append(hist_u)
                            req_messages.append(hist_a)
                        req_messages.append(current_user_msg)

                        _mark_running(cid, True)
                        try:
                            raw_out = self._call_external_completion_with_retry(
                                profile=active_prof,
                                messages=req_messages,
                                cancel_event=cancel_event,
                                timeout_override=timeout_override,
                            )
                            req_meta = self._pop_last_external_meta()
                            cleaned_out = _clean_external_output(raw_out)
                            ev = self._record_external_chunk_result(
                                project_id=project_id,
                                task_state=task_state,
                                chunk_id=cid,
                                src_text=src_text,
                                cleaned_text=cleaned_out,
                                active_profile=active_prof,
                                translated_by="external",
                                request_meta=req_meta,
                            )
                            # Anti-poisoning: append ONLY clean done turns to this lane's local epoch_history
                            if ev["status"] == "done":
                                ctx["last_done_pos"] = cur_pos
                                epoch_history.append(
                                    (current_user_msg, {"role": "assistant", "content": cleaned_out})
                                )
                                ctx["round_cids"].append(cid)
                                hist_chars = sum(
                                    len(u["content"]) + len(a["content"]) for u, a in epoch_history
                                )
                                effective_round_chunks = max(len(epoch_history), len(ctx["round_cids"]))
                                effective_round_chars = hist_chars + int(ctx.get("carried_round_chars") or 0)
                                reached_chunks = effective_round_chunks >= eff_epoch_max_chunks
                                reached_chars = effective_round_chars >= eff_epoch_max_chars
                                has_more_chunks = (pos < len(lane_cids) - 1) or bool(has_more_after_batch)
                                next_is_contiguous = True
                                if pos + 1 < len(lane_cids):
                                    next_pos = leaf_pos_map.get(lane_cids[pos + 1])
                                    if next_pos is None or cur_pos is None or next_pos != cur_pos + 1:
                                        next_is_contiguous = False

                                if (reached_chunks or reached_chars) and has_more_chunks and next_is_contiguous:
                                    trigger_reason = "max_chunks" if reached_chunks else "max_chars"
                                    if cancel_event.is_set():
                                        if is_bf:
                                            _persist_flywheel_update(
                                                lane_index,
                                                lane_status="paused",
                                                is_backfill=True,
                                                backfill_status="paused",
                                            )
                                        else:
                                            _persist_flywheel_update(
                                                lane_index,
                                                round_entry=_make_round_entry(
                                                    ctx["round_num"],
                                                    ctx["round_cids"],
                                                    status="active",
                                                    trigger_reason="none",
                                                    inherited_summary=ctx["story_state"],
                                                ),
                                                lane_status="paused",
                                            )
                                        return ctx

                                    if is_bf:
                                        with self._lock:
                                            _, cp_bf_r, _ = self._load_project_docs(project_id)
                                            existing_bf_rds = (
                                                (cp_bf_r.get("flywheel") or {}).get("backfill") or {}
                                            ).get("rounds") or []
                                            bf_rno = (
                                                max(
                                                    (int(r.get("round") or 0) for r in existing_bf_rds if isinstance(r, dict)),
                                                    default=0,
                                                )
                                                + 1
                                            )
                                        _persist_flywheel_update(
                                            lane_index,
                                            lane_status="running",
                                            is_backfill=True,
                                            backfill_round_entry=_make_round_entry(
                                                bf_rno,
                                                ctx["round_cids"],
                                                status="summarizing",
                                                trigger_reason=trigger_reason,
                                                inherited_summary=ctx["story_state"],
                                            ),
                                            backfill_status="running",
                                        )
                                    else:
                                        bf_rno = 0
                                        # Mark summarizing before issuing the lightweight state-card request
                                        _persist_flywheel_update(
                                            lane_index,
                                            round_entry=_make_round_entry(
                                                ctx["round_num"],
                                                ctx["round_cids"],
                                                status="summarizing",
                                                trigger_reason=trigger_reason,
                                                inherited_summary=ctx["story_state"],
                                            ),
                                            lane_status="running",
                                        )

                                    # Append summary prompt at tail of hot epoch_history to hit KV cache
                                    summary_messages = list(fixed_prefix_messages)
                                    for hist_u, hist_a in epoch_history:
                                        summary_messages.append(hist_u)
                                        summary_messages.append(hist_a)
                                    summary_messages.append(
                                        {"role": "user", "content": STORY_STATE_SUMMARY_PROMPT}
                                    )

                                    orig_re = str(active_prof.get("reasoning_effort") or "").strip().lower()
                                    is_deepinfra = "deepinfra" in str(active_prof.get("base_url") or "").lower()
                                    if is_deepinfra and orig_re in ("low", "medium", "high"):
                                        summary_thinking_override: Optional[Dict[str, Any]] = {
                                            "type": "enabled",
                                            "budget_tokens": 512,
                                        }
                                        summary_re_override: Optional[str] = None
                                    else:
                                        summary_thinking_override = None
                                        summary_re_override = "low" if orig_re in ("medium", "high") else None

                                    try:
                                        raw_sum = self._call_external_completion_with_retry(
                                            profile=active_prof,
                                            messages=summary_messages,
                                            cancel_event=cancel_event,
                                            timeout_override=timeout_override,
                                            temperature_override=0.2,
                                            max_tokens_override=1024,
                                            reasoning_effort_override=summary_re_override,
                                            thinking_override=summary_thinking_override,
                                            max_retries=1,
                                        )
                                        cleaned_sum = _clean_external_output(raw_sum).strip()
                                        if not cleaned_sum or _is_refusal_text(cleaned_sum):
                                            raise RuntimeError("Story state summary returned empty or refused.")
                                        summary_text = cleaned_sum[:MAX_STORY_STATE_CHARS]
                                        with self._lock:
                                            extracted_terms = _extract_terms_from_story_state(
                                                summary_text, existing_terms_set
                                            )
                                            for tm in extracted_terms:
                                                existing_terms_set.add(tm["src"])
                                        ctx["story_state"] = summary_text
                                        if is_bf:
                                            _persist_flywheel_update(
                                                lane_index,
                                                lane_status="running",
                                                new_terms=extracted_terms,
                                                is_backfill=True,
                                                backfill_round_entry=_make_round_entry(
                                                    bf_rno,
                                                    ctx["round_cids"],
                                                    status="summarized",
                                                    trigger_reason=trigger_reason,
                                                    summary=summary_text,
                                                    terms=extracted_terms,
                                                    error="",
                                                ),
                                                backfill_status="running",
                                            )
                                        else:
                                            _persist_flywheel_update(
                                                lane_index,
                                                round_entry=_make_round_entry(
                                                    ctx["round_num"],
                                                    ctx["round_cids"],
                                                    status="summarized",
                                                    trigger_reason=trigger_reason,
                                                    summary=summary_text,
                                                    terms=extracted_terms,
                                                    error="",
                                                ),
                                                lane_status="running",
                                                new_terms=extracted_terms,
                                            )
                                    except self._TaskCancelledError:
                                        if is_bf:
                                            _persist_flywheel_update(
                                                lane_index,
                                                lane_status="paused",
                                                is_backfill=True,
                                                backfill_status="paused",
                                            )
                                        else:
                                            _persist_flywheel_update(
                                                lane_index,
                                                round_entry=_make_round_entry(
                                                    ctx["round_num"],
                                                    ctx["round_cids"],
                                                    status="active",
                                                    trigger_reason="none",
                                                    inherited_summary=ctx["story_state"],
                                                ),
                                                lane_status="paused",
                                            )
                                        return ctx
                                    except Exception as sum_exc:
                                        # Fail-Open: never block or interrupt translation; keep previous story_state
                                        if is_bf:
                                            _persist_flywheel_update(
                                                lane_index,
                                                lane_status="running",
                                                is_backfill=True,
                                                backfill_round_entry=_make_round_entry(
                                                    bf_rno,
                                                    ctx["round_cids"],
                                                    status="failed",
                                                    trigger_reason=trigger_reason,
                                                    summary="",
                                                    inherited_summary=ctx["story_state"],
                                                    terms=[],
                                                    error=str(sum_exc)[:120],
                                                ),
                                                backfill_status="running",
                                            )
                                        else:
                                            _persist_flywheel_update(
                                                lane_index,
                                                round_entry=_make_round_entry(
                                                    ctx["round_num"],
                                                    ctx["round_cids"],
                                                    status="failed",
                                                    trigger_reason=trigger_reason,
                                                    summary="",
                                                    inherited_summary=ctx["story_state"],
                                                    terms=[],
                                                    error=str(sum_exc)[:120],
                                                ),
                                                lane_status="running",
                                            )

                                    # Reset epoch_history preserving last 1 turn with <story_state> at top of user msg
                                    last_u, last_a = epoch_history[-1]
                                    injected_last_u = _inject_story_state_into_user_message(
                                        last_u, ctx["story_state"]
                                    )
                                    epoch_history[:] = [(injected_last_u, last_a)]
                                    if not is_bf:
                                        ctx["round_num"] = int(ctx["round_num"]) + 1
                                    ctx["round_cids"] = []
                                    ctx["carried_round_chars"] = 0
                                else:
                                    if is_bf:
                                        _persist_flywheel_update(
                                            lane_index,
                                            lane_status="running",
                                            is_backfill=True,
                                            backfill_status="running",
                                        )
                                    else:
                                        _persist_flywheel_update(
                                            lane_index,
                                            round_entry=_make_round_entry(
                                                ctx["round_num"],
                                                ctx["round_cids"],
                                                status="active",
                                                trigger_reason="none",
                                                inherited_summary=ctx["story_state"],
                                            ),
                                            lane_status="running",
                                        )
                        except self._TaskCancelledError:
                            _persist_flywheel_update(
                                lane_index,
                                lane_status="paused",
                                is_backfill=is_bf,
                                backfill_status="paused" if is_bf else None,
                            )
                            return ctx
                        except Exception as exc:
                            self._record_external_chunk_failure(project_id, task_state, cid, str(exc))
                        finally:
                            _mark_running(cid, False)

                    if not has_more_after_batch:
                        if cancel_event.is_set():
                            _persist_flywheel_update(
                                lane_index,
                                lane_status="paused",
                                is_backfill=is_bf,
                                backfill_status="paused" if is_bf else None,
                            )
                        else:
                            if is_bf:
                                _persist_flywheel_update(
                                    lane_index,
                                    lane_status="done",
                                    is_backfill=True,
                                )
                            else:
                                tail_round = (
                                    _make_round_entry(
                                        ctx["round_num"],
                                        ctx["round_cids"],
                                        status="tail_no_reset",
                                        trigger_reason="tail",
                                        inherited_summary=ctx["story_state"],
                                    )
                                    if ctx["round_cids"]
                                    else None
                                )
                                _persist_flywheel_update(
                                    lane_index,
                                    round_entry=tail_round,
                                    lane_status="done",
                                )
                    return ctx

                if eff_mode == "epoch":
                    existing_tracked_lanes: Optional[List[List[str]]] = None
                    if track_flywheel:
                        with self._lock:
                            _, cp_resume_chk, _ = self._load_project_docs(project_id)
                        existing_tracked_lanes = _extract_existing_flywheel_lanes(cp_resume_chk)

                    if existing_tracked_lanes:
                        # Lossless resume: strictly preserve original lane partitions and historical rounds
                        remaining_set = set(remaining_ids)
                        assigned_set = {c for ln in existing_tracked_lanes for c in ln}
                        orphan_cids = [c for c in remaining_ids if c not in assigned_set]
                        if orphan_cids:
                            # Assign any rare unpartitioned pending chunks into the nearest existing lane by index
                            for oc in orphan_cids:
                                o_idx = leaf_index_map.get(oc, 0)
                                best_l = len(existing_tracked_lanes) - 1
                                best_dist = float("inf")
                                for l_i, ln_cids in enumerate(existing_tracked_lanes):
                                    ln_idxs = [leaf_index_map.get(c, 0) for c in ln_cids if leaf_index_map.get(c, 0) > 0]
                                    if not ln_idxs:
                                        continue
                                    lo, hi = min(ln_idxs), max(ln_idxs)
                                    if lo <= o_idx <= hi:
                                        best_l = l_i
                                        break
                                    dist = min(abs(o_idx - lo), abs(o_idx - hi))
                                    if dist < best_dist:
                                        best_dist = dist
                                        best_l = l_i
                                existing_tracked_lanes[best_l].append(oc)
                                existing_tracked_lanes[best_l].sort(key=lambda c: leaf_index_map.get(c, 0))

                        per_lane_pending_cids: List[List[str]] = [
                            [c for c in tracked_ln if c in remaining_set]
                            for tracked_ln in existing_tracked_lanes
                        ]
                        total_lanes = len(existing_tracked_lanes)
                        with self._lock:
                            task_state["effective_lanes"] = total_lanes

                        lane_ctxs = _init_flywheel_lanes(
                            per_lane_pending_cids,
                            resume_existing=True,
                            tracked_lane_cid_lists=existing_tracked_lanes,
                        )
                        active_lane_indices = [
                            l_idx for l_idx, p_cids in enumerate(per_lane_pending_cids) if p_cids
                        ]
                        if not active_lane_indices:
                            _set_phase("translating")
                        elif len(active_lane_indices) == 1:
                            only_idx = active_lane_indices[0]
                            _set_phase("translating")
                            _run_epoch_lane(
                                only_idx,
                                per_lane_pending_cids[only_idx],
                                lane_ctx=lane_ctxs.get(only_idx),
                                has_more_after_batch=False,
                            )
                            if cancel_event.is_set():
                                raise self._TaskCancelledError()
                        else:
                            # Serial 1-chunk warmup on the first active lane to populate shared root KV cache
                            _set_phase("warmup")
                            first_active_idx = active_lane_indices[0]
                            first_cids = per_lane_pending_cids[first_active_idx]
                            first_head = first_cids[0]
                            first_rest = first_cids[1:]
                            first_ctx = _run_epoch_lane(
                                first_active_idx,
                                [first_head],
                                lane_ctx=lane_ctxs.get(first_active_idx),
                                has_more_after_batch=bool(first_rest),
                            )
                            if cancel_event.is_set():
                                raise self._TaskCancelledError()

                            _set_phase("translating")
                            lane_jobs: List[Tuple[int, List[str], Optional[Dict[str, Any]]]] = []
                            if first_rest:
                                lane_jobs.append((first_active_idx, first_rest, first_ctx))
                            for l_idx in active_lane_indices[1:]:
                                if per_lane_pending_cids[l_idx]:
                                    lane_jobs.append(
                                        (l_idx, per_lane_pending_cids[l_idx], lane_ctxs.get(l_idx))
                                    )

                            if lane_jobs:
                                with ThreadPoolExecutor(max_workers=len(lane_jobs)) as executor:
                                    future_map = {
                                        executor.submit(_run_epoch_lane, l_idx, l_cids, l_ctx, False): l_idx
                                        for l_idx, l_cids, l_ctx in lane_jobs
                                    }
                                    for fut in as_completed(future_map):
                                        try:
                                            fut.result()
                                        except Exception as exc:
                                            with self._lock:
                                                if not task_state["last_error"]:
                                                    task_state["last_error"] = str(exc)[:160]
                            if cancel_event.is_set():
                                raise self._TaskCancelledError()
                    else:
                        effective_lanes = (
                            _compute_effective_epoch_lanes(
                                len(remaining_ids), eff_epoch_max_lanes, eff_epoch_max_chunks
                            )
                            if eff_scope not in ("pilot_only", "custom") and remaining_ids
                            else 1
                        )
                        with self._lock:
                            task_state["effective_lanes"] = effective_lanes

                        if effective_lanes <= 1 or len(remaining_ids) <= 1:
                            _set_phase("translating")
                            lane_ctxs = _init_flywheel_lanes([list(remaining_ids)] if remaining_ids else [])
                            _run_epoch_lane(0, remaining_ids, lane_ctx=lane_ctxs.get(0), has_more_after_batch=False)
                            if cancel_event.is_set():
                                raise self._TaskCancelledError()
                        else:
                            with self._lock:
                                cd_sp, cp_sp, _ = self._load_project_docs(project_id)
                                lane_items = [
                                    {
                                        "chunk_id": cid,
                                        "source_text": self._get_chunk_source_text(cd_sp, cp_sp, cid),
                                    }
                                    for cid in remaining_ids
                                ]
                            split_lanes = _split_epoch_lanes(lane_items, effective_lanes)
                            lane_cid_lists = [
                                [item["chunk_id"] for item in ln] for ln in split_lanes if ln
                            ]
                            actual_lanes = max(1, len(lane_cid_lists))
                            with self._lock:
                                task_state["effective_lanes"] = actual_lanes

                            lane_ctxs = _init_flywheel_lanes(lane_cid_lists)
                            if actual_lanes <= 1:
                                _set_phase("translating")
                                _run_epoch_lane(
                                    0,
                                    lane_cid_lists[0] if lane_cid_lists else [],
                                    lane_ctx=lane_ctxs.get(0),
                                    has_more_after_batch=False,
                                )
                                if cancel_event.is_set():
                                    raise self._TaskCancelledError()
                            else:
                                # Serial 1-chunk warmup on lane 0 to populate shared root KV cache
                                _set_phase("warmup")
                                lane0_first = lane_cid_lists[0][0]
                                lane0_rest = lane_cid_lists[0][1:]
                                lane0_ctx = _run_epoch_lane(
                                    0,
                                    [lane0_first],
                                    lane_ctx=lane_ctxs.get(0),
                                    has_more_after_batch=bool(lane0_rest),
                                )
                                if cancel_event.is_set():
                                    raise self._TaskCancelledError()

                                _set_phase("translating")
                                lane_jobs = []
                                if lane0_rest:
                                    lane_jobs.append((0, lane0_rest, lane0_ctx))
                                for l_idx in range(1, actual_lanes):
                                    if lane_cid_lists[l_idx]:
                                        lane_jobs.append((l_idx, lane_cid_lists[l_idx], lane_ctxs.get(l_idx)))

                                with ThreadPoolExecutor(max_workers=actual_lanes) as executor:
                                    future_map = {
                                        executor.submit(_run_epoch_lane, l_idx, l_cids, l_ctx, False): l_idx
                                        for l_idx, l_cids, l_ctx in lane_jobs
                                    }
                                    for fut in as_completed(future_map):
                                        try:
                                            fut.result()
                                        except Exception as exc:
                                            with self._lock:
                                                if not task_state["last_error"]:
                                                    task_state["last_error"] = str(exc)[:160]
                                if cancel_event.is_set():
                                    raise self._TaskCancelledError()
                else:
                    # Concurrent mode: 1-chunk serial warmup when concurrency > 1 and > 1 chunks
                    pool_ids = list(remaining_ids)
                    if eff_concurrency > 1 and len(pool_ids) > 1:
                        _set_phase("warmup")
                        warmup_cid = pool_ids.pop(0)
                        _translate_single_concurrent(warmup_cid)
                        if cancel_event.is_set():
                            raise self._TaskCancelledError()

                    _set_phase("translating")
                    if eff_concurrency <= 1 or len(pool_ids) <= 1:
                        for cid in pool_ids:
                            if cancel_event.is_set():
                                raise self._TaskCancelledError()
                            _translate_single_concurrent(cid)
                    else:
                        with ThreadPoolExecutor(max_workers=eff_concurrency) as executor:
                            future_map = {
                                executor.submit(_translate_single_concurrent, cid): cid
                                for cid in pool_ids
                            }
                            for fut in as_completed(future_map):
                                try:
                                    fut.result()
                                except Exception as exc:
                                    cid = future_map[fut]
                                    self._record_external_chunk_failure(
                                        project_id, task_state, cid, str(exc)
                                    )
                                if cancel_event.is_set():
                                    for pending_fut in future_map:
                                        pending_fut.cancel()
                                    break

            except self._TaskCancelledError:
                pass
            except Exception as exc:
                with self._lock:
                    task_state["last_error"] = str(exc)[:160]
            finally:
                with self._lock:
                    task_state["running_chunks"] = []
                    if cancel_event.is_set():
                        task_state["status"] = "paused"
                        task_state["phase"] = "paused"
                        task_state["finished_at"] = time.time()
                    else:
                        # Refresh abnormal list and auto-export if no pending/in_progress leaves remain
                        try:
                            cd_end, cp_end, _ = self._load_project_docs(project_id)
                            end_leaves = self._iter_leaf_chunks(cd_end, cp_end)
                            task_state["abnormal_chunk_ids"] = [
                                lf["chunk_id"]
                                for lf in end_leaves
                                if lf["state"].get("status") in ("refused", "blocked", "suspect")
                            ]
                            remaining_pending = sum(
                                1
                                for lf in end_leaves
                                if lf["state"].get("status") in ("pending", "retry_pending", "in_progress")
                            )
                            if eff_scope != "pilot_only" and end_leaves and remaining_pending == 0:
                                task_state["phase"] = "exporting"
                                exp_info = self._auto_export_on_completion(project_id, end_leaves)
                                task_state["exported_path"] = exp_info["export_path"]
                                task_state["abnormal_chunk_ids"] = exp_info["abnormal_chunk_ids"]
                        except Exception as exp_exc:
                            if not task_state["last_error"]:
                                task_state["last_error"] = f"Auto-export error: {exp_exc}"[:160]

                        if task_state["failed"] and not task_state["completed"]:
                            task_state["status"] = "failed"
                            task_state["phase"] = "failed"
                        else:
                            task_state["status"] = "done"
                            task_state["phase"] = "completed"
                        task_state["finished_at"] = time.time()

        t = threading.Thread(target=_worker, name=f"ext-translate-{task_id}", daemon=True)
        with self._lock:
            self._bg_threads[task_id] = t
        t.start()

        return {
            "ok": True,
            "task_id": task_id,
            "status": "started",
            "project_id": project_id,
            "api_profile_id": profile["id"],
            "lead_api_id": lead_profile["id"] if lead_profile else "",
            "execution_mode": eff_mode,
            "concurrency": eff_concurrency,
            "epoch_max_lanes": eff_epoch_max_lanes,
            "effective_lanes": initial_effective_lanes,
            "scope": eff_scope,
            "total": len(cid_list),
            "chunk_ids": cid_list[:20],
        }

    def cancel_external_task(
        self,
        task_id: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Request graceful cancellation of a running external translation task."""
        with self._lock:
            target_id = str(task_id or "").strip()
            if not target_id:
                pid = str(project_id or "").strip()
                if not pid:
                    raise ValueError("cancel_external_task requires task_id or project_id.")
                # Prefer running task for project_id, otherwise latest task for project_id
                running_match = None
                latest_match = None
                for tid, st in self._bg_tasks.items():
                    if st.get("project_id") != pid:
                        continue
                    if st.get("status") in ("running", "pausing"):
                        running_match = tid
                        break
                    if latest_match is None or float(st.get("started_at") or 0) >= float(
                        self._bg_tasks[latest_match].get("started_at") or 0
                    ):
                        latest_match = tid
                target_id = running_match or latest_match or ""
                if not target_id:
                    raise KeyError(f"No external translation task found for project: {pid}")

            if target_id not in self._bg_tasks:
                raise KeyError(f"Background task not found: {target_id}")

            task_state = self._bg_tasks[target_id]
            cancel_event = self._bg_cancel_events.get(target_id)
            if cancel_event is not None:
                cancel_event.set()
            task_state["cancel_requested"] = True
            in_flight = len(task_state.get("running_chunks") or [])
            if task_state.get("status") == "running":
                if in_flight > 0:
                    task_state["status"] = "pausing"
                    task_state["phase"] = "pausing"
                else:
                    task_state["status"] = "paused"
                    task_state["phase"] = "paused"
            return {
                "ok": True,
                "task_id": target_id,
                "project_id": task_state["project_id"],
                "cancel_requested": True,
                "status": task_state["status"],
                "phase": task_state["phase"],
                "in_flight_count": in_flight,
            }

    def start_new_external_job(
        self,
        source_path: Optional[str] = None,
        project_id: Optional[str] = None,
        guide_path: Optional[str] = None,
        guide_text: Optional[str] = None,
        style_guide_ids: Optional[List[str]] = None,
        work_project_id: Optional[str] = None,
        supplementary_guide: Optional[str] = None,
        glossary_path: Optional[str] = None,
        target_chars: int = DEFAULT_TARGET_CHARS,
        max_chars: int = DEFAULT_MAX_CHARS,
        chunks_per_volume: int = DEFAULT_CHUNKS_PER_VOLUME,
        source_lang: str = "ja",
        target_lang: str = "zh-CN",
        api_id: Optional[str] = None,
        api_profile_id: Optional[str] = None,
        lead_api_id: Optional[str] = None,
        execution_mode: str = "concurrent",
        concurrency: int = 3,
        scope: str = "pending",
        use_exemplar: Optional[bool] = None,
        epoch_max_chunks: int = 8,
        epoch_max_chars: int = 30000,
        epoch_max_lanes: int = 1,
        timeout_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """One-click external API job creation (init_sample + guide injection + start_external_translate) without LLM."""
        eff_api_id = str(api_id or api_profile_id or "").strip() or None
        eff_lead_id = str(lead_api_id or "").strip() or None
        # Validate API profiles upfront so invalid profiles never create orphan jobs
        self._find_api_profile(eff_api_id)
        if eff_lead_id:
            self._find_api_profile(eff_lead_id)

        eff_guide_text = guide_text
        supp_clean = str(supplementary_guide or "").strip()
        if supp_clean:
            if eff_guide_text and str(eff_guide_text).strip():
                eff_guide_text = f"{str(eff_guide_text).strip()}\n\n---\n\n{supp_clean}"
            else:
                eff_guide_text = supp_clean

        init_res = self.init_sample(
            source_path=source_path,
            project_id=project_id,
            guide_path=guide_path,
            guide_text=eff_guide_text,
            style_guide_ids=style_guide_ids,
            work_project_id=work_project_id,
            glossary_path=glossary_path,
            target_chars=target_chars,
            max_chars=max_chars,
            chunks_per_volume=chunks_per_volume,
            source_lang=source_lang,
            target_lang=target_lang,
            ui_alive=True,
            use_stale_preset=True,
            auto_extract=True,
            job_mode="external",
        )
        if init_res.get("missing_source_path") or init_res.get("preset_stale") or init_res.get("awaiting_style_guide"):
            return {"ok": False, **init_res}

        resolved_pid = str(init_res["project_id"])
        task_res = self.start_external_translate(
            project_id=resolved_pid,
            api_profile_id=eff_api_id,
            lead_api_id=eff_lead_id,
            execution_mode=execution_mode,
            concurrency=concurrency,
            scope=scope,
            use_exemplar=use_exemplar,
            epoch_max_chunks=epoch_max_chunks,
            epoch_max_chars=epoch_max_chars,
            epoch_max_lanes=epoch_max_lanes,
            timeout_override=timeout_override,
        )
        if task_res.get("rejected") and not task_res.get("task_id"):
            return {"ok": False, **task_res}
        return {
            "ok": not bool(task_res.get("rejected")),
            "rejected": bool(task_res.get("rejected", False)),
            "reason": str(task_res.get("reason") or ""),
            "message": str(task_res.get("message") or ""),
            "project_id": resolved_pid,
            "job_mode": str(init_res.get("job_mode") or "external"),
            "task_id": str(task_res.get("task_id") or ""),
            "status": str(task_res.get("status") or ""),
            "file_name": init_res.get("file_name", ""),
            "total_chars": int(init_res.get("total_chars", 0)),
            "total_chunks": int(init_res.get("total_chunks", 0)),
            "total_volumes": int(init_res.get("total_volumes", 0)),
            "guide_source": init_res.get("guide_source", ""),
            "api_profile_id": task_res.get("api_profile_id", ""),
            "lead_api_id": task_res.get("lead_api_id", ""),
            "execution_mode": task_res.get("execution_mode", execution_mode),
            "concurrency": int(task_res.get("concurrency", concurrency)),
            "epoch_max_lanes": int(task_res.get("epoch_max_lanes", max(1, min(4, int(epoch_max_lanes or 1))))),
            "effective_lanes": int(task_res.get("effective_lanes", 1)),
            "scope": task_res.get("scope", scope),
        }

    @staticmethod
    def _compact_external_task_snapshot(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Build a <= 2 KB snapshot retaining all new status fields and legacy UI polling fields."""
        chunk_ids = list(raw.get("chunk_ids") or [])
        completed = list(raw.get("completed") or [])
        failed_raw = dict(raw.get("failed") or {})
        running_chunks = list(raw.get("running_chunks") or [])
        abnormal_ids = list(raw.get("abnormal_chunk_ids") or [])

        snap: Dict[str, Any] = {
            "task_id": str(raw.get("task_id") or ""),
            "project_id": str(raw.get("project_id") or ""),
            "api_profile_id": str(raw.get("api_profile_id") or ""),
            "lead_api_id": str(raw.get("lead_api_id") or ""),
            "execution_mode": str(raw.get("execution_mode") or "concurrent"),
            "concurrency": int(raw.get("concurrency") or 1),
            "epoch_max_lanes": int(raw.get("epoch_max_lanes") or 1),
            "effective_lanes": int(raw.get("effective_lanes") or 1),
            "scope": str(raw.get("scope") or "pending"),
            "status": str(raw.get("status") or ""),
            "phase": str(raw.get("phase") or ""),
            "total": int(raw.get("total", len(chunk_ids))),
            "completed_count": len(completed),
            "failed_count": len(failed_raw),
            "in_flight_count": len(running_chunks),
            "running_chunks": running_chunks[:16],
            "exemplar_chunk_id": str(raw.get("exemplar_chunk_id") or ""),
            "pilot_used_main": bool(raw.get("pilot_used_main")),
            "discovered_terms_count": int(raw.get("discovered_terms_count") or 0),
            "abnormal_chunk_ids": abnormal_ids,
            "exported_path": str(raw.get("exported_path") or ""),
            "last_error": str(raw.get("last_error") or "")[:160],
            "started_at": raw.get("started_at"),
            "finished_at": raw.get("finished_at"),
            # Legacy UI compatibility fields (ui/translator_app.html startPollingExternalTask)
            "chunk_ids": chunk_ids,
            "completed": completed,
            "failed": {str(k): str(v)[:60] for k, v in failed_raw.items()},
        }

        def _byte_len(obj: Dict[str, Any]) -> int:
            return len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        if _byte_len(snap) <= MAX_EXT_TASK_STATUS_BYTES:
            return snap

        # Progressive trimming to guarantee strictly <= 2048 UTF-8 bytes
        snap["failed"] = {str(k): "" for k in list(failed_raw.keys())[:20]}
        snap["abnormal_chunk_ids"] = abnormal_ids[:30]
        if _byte_len(snap) <= MAX_EXT_TASK_STATUS_BYTES:
            return snap

        for cap in (40, 20, 10, 5, 0):
            snap["chunk_ids"] = chunk_ids[:cap]
            snap["completed"] = completed[:cap]
            snap["failed"] = {str(k): "" for k in list(failed_raw.keys())[:cap]}
            snap["abnormal_chunk_ids"] = abnormal_ids[:cap]
            snap["running_chunks"] = running_chunks[: min(cap, 8)]
            if _byte_len(snap) <= MAX_EXT_TASK_STATUS_BYTES:
                return snap

        snap["last_error"] = snap["last_error"][:60]
        if _byte_len(snap) > MAX_EXT_TASK_STATUS_BYTES:
            snap["exported_path"] = snap["exported_path"][-120:]
        return snap

    def get_external_task_status(self, task_id: str) -> Dict[str, Any]:
        """Thread-safe deep-copied <= 2 KB status snapshot for external translation polling."""
        with self._lock:
            if task_id not in self._bg_tasks:
                raise KeyError(f"Background task not found: {task_id}")
            raw_copy = copy.deepcopy(self._bg_tasks[task_id])
        return self._compact_external_task_snapshot(raw_copy)

    def wait_external_task(self, task_id: str, timeout: float = 30.0) -> Dict[str, Any]:
        """Helper mainly for tests / graceful shutdown to await a background thread."""
        with self._lock:
            t = self._bg_threads.get(task_id)
        if t is not None:
            t.join(timeout=timeout)
        return self.get_external_task_status(task_id)
