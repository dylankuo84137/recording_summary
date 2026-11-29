"""Antigravity CLI (agy) backend: transcription and summarization on the Gemini subscription.

agy is an agent, not a model endpoint. Each call runs ``agy -p`` headless with a JSON schema
so the answer comes back in ``structured_output`` without chatty preambles. Permissions are
never loosened: the prompts tell the agent to read the file directly, and any shell command it
tries anyway is auto-denied in headless mode.

Every run is saved as an agy conversation — including the audio chunk it listened to (~15 MB
per 10-minute chunk) — so each one is deleted right after its answer is read.
"""

import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import prompts as P
from .api import clean_summary

DEFAULT_TRANSCRIBE_MODEL = "gemini-4-neon-medium"
DEFAULT_SUMMARY_MODEL = "gemini-4-neon-high"
TIMEOUT_SEC = 900
TRIES = 3
# A single command-line argument is capped at 128 KiB on Linux (MAX_ARG_STRLEN); summary
# prompts larger than this are handed to agy as a file instead.
INLINE_PROMPT_LIMIT = 100_000
SUMMARY_REQUEST = "summary_request.md"
SPEAKER_NAMES_REQUEST = "speaker_names_request.md"

_CONV_ID = re.compile(
    r'conversationId[\\": ]*([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})')


def _agy_bin():
    return os.environ.get("AGY_BIN", "agy")


def _agy_home():
    return Path(os.environ.get("AGY_HOME") or Path.home() / ".gemini" / "antigravity-cli")


def child_conversations(cid):
    """Subagent conversations the run spawned, as recorded in its transcript log."""
    log = _agy_home() / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl"
    if not log.is_file():
        return []
    ids = dict.fromkeys(_CONV_ID.findall(log.read_text(encoding="utf-8", errors="replace")))
    return [i for i in ids if i != cid]


def _delete_conversation(cid):
    ids = [cid] + child_conversations(cid)
    r = subprocess.run([_agy_bin(), "conversations", "clean", "-y", *ids],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        print(f"    [warn] could not delete agy conversation {' '.join(ids)}: {r.stderr.strip()}",
              flush=True)


def _run_once(prompt, field, model, cwd):
    schema = json.dumps({"type": "object", "properties": {field: {"type": "string"}},
                         "required": [field]})
    cmd = [_agy_bin(), "-p", prompt, "--output-format", "json", "--json-schema", schema,
           "--print-timeout", f"{TIMEOUT_SEC}s"]
    if model:
        cmd += ["--model", model]
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=TIMEOUT_SEC + 60)
    except subprocess.TimeoutExpired:
        return None, f"no answer within {TIMEOUT_SEC}s"
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None, f"non-JSON output (exit {r.returncode}): {(r.stderr or r.stdout).strip()[:300]}"

    cid = data.get("conversation_id")
    try:
        if data.get("status") != "SUCCESS":
            denied = data.get("denied_actions")
            return None, (f"status {data.get('status')}"
                          + (f", denied actions {denied}" if denied else "")
                          + (f": {r.stderr.strip()[:300]}" if r.stderr.strip() else ""))
        text = (data.get("structured_output") or {}).get(field) or ""
        if not text.strip():
            return None, f"empty {field}"
        return text, None
    finally:
        if cid:
            _delete_conversation(cid)


def call_agy(prompt, field, model, cwd):
    """Run one headless agy turn and return the string in ``structured_output[field]``."""
    last = "unknown error"
    for attempt in range(1, TRIES + 1):
        text, last = _run_once(prompt, field, model, cwd)
        if text is not None:
            return text
        if attempt < TRIES:
            print(f"    [retry {attempt}/{TRIES - 1}] {last}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"agy call failed after {TRIES} attempts: {last}")


def _read_audio_prefix(path):
    return (f"用檔案檢視工具直接讀取音檔 {os.path.basename(path)}（完整路徑 {path}）。"
            "不要執行任何終端機指令、不要轉檔、不要建立或修改任何檔案。")


def transcribe_chunk(model, chunk_index, start_sec, filepath, context, source_langs):
    mins, secs = divmod(int(start_sec), 60)
    instructions = P.format_transcribe(
        chunk_index=chunk_index,
        timestamp=f"{mins:02d}:{secs:02d}",
        source_langs=source_langs,
        context=context,
    )
    path = os.path.abspath(filepath)
    prompt = (_read_audio_prefix(path)
              + "聽完後依下列指示轉錄，逐字稿放在 transcript 欄位：\n\n" + instructions)
    return call_agy(prompt, "transcript", model, cwd=os.path.dirname(path))


def correct_chunk(model, chunk_index, start_sec, filepath, draft, context, source_langs):
    """Listen to one chunk and return agy's corrected text per draft line id (``L0001<TAB>text``)."""
    mins, secs = divmod(int(start_sec), 60)
    instructions = P.format_correct(
        chunk_index=chunk_index,
        timestamp=f"{mins:02d}:{secs:02d}",
        source_langs=source_langs,
        context=context,
        draft=draft,
    )
    path = os.path.abspath(filepath)
    prompt = (_read_audio_prefix(path) + "聽完後依下列指示校正，校正結果放在 lines 欄位：\n\n" + instructions)
    return call_agy(prompt, "lines", model, cwd=os.path.dirname(path))


def _inline_or_file(request, rules, work_dir, filename, action):
    """Send ``request`` inline, or via ``filename`` in work_dir when too big for one argument."""
    if len(request.encode("utf-8")) <= INLINE_PROMPT_LIMIT:
        return f"{request}\n\n{rules}"
    path = os.path.join(work_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(request)
    return (f"用檔案檢視工具讀取 {filename}（完整路徑 {path}），"
            f"檔案很長，一定要分段讀到檔案結尾再動筆。依檔案裡的指示{action}。" + rules)


def propose_speaker_names(model, transcript, context, work_dir="."):
    """Ask agy for ``A<TAB>name<TAB>basis`` rows, one per speaker letter in the transcript."""
    request = P.format_name_speakers(transcript=transcript, context=context)
    rules = "不要執行任何終端機指令、不要建立或修改任何檔案。說話者名單放在 speakers 欄位。"
    work_dir = os.path.abspath(work_dir)
    prompt = _inline_or_file(request, rules, work_dir, SPEAKER_NAMES_REQUEST, "提出說話者名單")
    return call_agy(prompt, "speakers", model, cwd=work_dir)


def generate_summary(model, transcripts, context, source_langs, summary_lang,
                     timestamps=False, work_dir=".", speakers=False):
    full_text = "\n\n".join(
        f"[Segment {i+1} — {int(s//60):02d}:{int(s%60):02d}]\n{t}"
        for i, (s, t) in enumerate(transcripts)
    )
    request = P.format_summary(
        transcript=full_text,
        source_langs=source_langs,
        summary_lang=summary_lang,
        context=context,
        timestamps=timestamps,
        speakers=speakers,
    )
    rules = "不要執行任何終端機指令、不要建立或修改任何檔案。摘要的 Markdown 全文放在 summary 欄位。"
    work_dir = os.path.abspath(work_dir)
    prompt = _inline_or_file(request, rules, work_dir, SUMMARY_REQUEST, "撰寫摘要")
    return clean_summary(call_agy(prompt, "summary", model, cwd=work_dir))
