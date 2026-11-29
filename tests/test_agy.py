"""Tests for the Antigravity CLI (agy) backend; subprocess is mocked, agy never runs."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recording_summary import agy, cli
from recording_summary import prompts as P

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def agy_result(field=None, value=None, status="SUCCESS", cid="11111111-2222-3333-4444-555555555555"):
    data = {"conversation_id": cid, "status": status, "response": ""}
    if field:
        data["structured_output"] = {field: value}
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(data), stderr="")


class FakeAgy:
    """Stands in for subprocess.run: hands out queued -p results, records every call."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if cmd[1:3] == ["conversations", "clean"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return self.results.pop(0)

    def runs(self):
        return [(c, kw) for c, kw in self.calls if "-p" in c]

    def cleaned(self):
        return [c[4:] for c, _ in self.calls if c[1:3] == ["conversations", "clean"]]


class TranscribeChunkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.chunk = os.path.join(self.tmp.name, "chunk_000.m4a")
        open(self.chunk, "wb").close()
        mock.patch.object(agy.time, "sleep").start()
        self.addCleanup(mock.patch.stopall)

    def run_chunk(self, fake):
        with mock.patch.object(agy.subprocess, "run", fake):
            return agy.transcribe_chunk("gemini-4-neon-medium", 0, 0, self.chunk,
                                        "Recording Context: 教師會", ["Traditional Chinese"])

    def test_returns_structured_transcript_and_deletes_conversation(self):
        fake = FakeAgy(agy_result("transcript", "[阿明老師] 我們知道的故事嘛"))
        self.assertEqual(self.run_chunk(fake), "[阿明老師] 我們知道的故事嘛")
        (cmd, kw), = fake.runs()
        prompt = cmd[cmd.index("-p") + 1]
        self.assertIn(self.chunk, prompt)
        self.assertIn("教師會", prompt)
        self.assertIn("不要執行任何終端機指令", prompt)
        self.assertEqual(cmd[cmd.index("--model") + 1], "gemini-4-neon-medium")
        self.assertIn("transcript", json.loads(cmd[cmd.index("--json-schema") + 1])["required"])
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        self.assertEqual(kw["cwd"], self.tmp.name)
        self.assertEqual(fake.cleaned(), [["11111111-2222-3333-4444-555555555555"]])

    def test_retries_empty_transcript(self):
        fake = FakeAgy(agy_result("transcript", "  "), agy_result("transcript", "第二次才有"))
        self.assertEqual(self.run_chunk(fake), "第二次才有")
        self.assertEqual(len(fake.runs()), 2)
        self.assertEqual(len(fake.cleaned()), 2)

    def test_gives_up_after_all_tries_and_still_cleans_up(self):
        fake = FakeAgy(*[agy_result(status="ERROR") for _ in range(agy.TRIES)])
        with self.assertRaisesRegex(RuntimeError, "agy"):
            self.run_chunk(fake)
        self.assertEqual(len(fake.runs()), agy.TRIES)
        self.assertEqual(len(fake.cleaned()), agy.TRIES)

    def test_non_json_output_is_a_retryable_failure(self):
        bad = subprocess.CompletedProcess([], 1, stdout="not json", stderr="boom")
        fake = FakeAgy(bad, agy_result("transcript", "ok"))
        self.assertEqual(self.run_chunk(fake), "ok")
        self.assertEqual(len(fake.cleaned()), 1)  # the failed run never told us its id


class GenerateSummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def summarize(self, fake, transcripts):
        with mock.patch.object(agy.subprocess, "run", fake):
            return agy.generate_summary("gemini-4-neon-high", transcripts, "", ["Traditional Chinese"],
                                        "Traditional Chinese", work_dir=self.tmp.name)

    def test_short_transcript_goes_inline_and_preamble_is_stripped(self):
        fake = FakeAgy(agy_result("summary", "好的，這是摘要：\n\n## 概述 Overview\n內容"))
        out = self.summarize(fake, [(0, "第一段逐字稿")])
        self.assertEqual(out, "## 概述 Overview\n內容")
        (cmd, kw), = fake.runs()
        self.assertIn("第一段逐字稿", cmd[cmd.index("-p") + 1])
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, agy.SUMMARY_REQUEST)))

    def test_long_transcript_goes_through_a_file(self):
        long_text = "很長的逐字稿。" * 8000  # well past the inline limit in UTF-8 bytes
        fake = FakeAgy(agy_result("summary", "## 概述 Overview\n內容"))
        self.summarize(fake, [(0, long_text)])
        (cmd, kw), = fake.runs()
        prompt = cmd[cmd.index("-p") + 1]
        request = os.path.join(self.tmp.name, agy.SUMMARY_REQUEST)
        self.assertNotIn(long_text, prompt)
        self.assertIn(request, prompt)
        self.assertEqual(kw["cwd"], self.tmp.name)
        self.assertIn(long_text, open(request, encoding="utf-8").read())


class SpeakerPromptsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.chunk = os.path.join(self.tmp.name, "chunk_000.m4a")
        open(self.chunk, "wb").close()
        mock.patch.object(agy.time, "sleep").start()
        self.addCleanup(mock.patch.stopall)

    def test_correct_chunk_sends_draft_and_audio_and_returns_lines(self):
        fake = FakeAgy(agy_result("lines", "L0001\t華德福"))
        draft = "L0001\t[00:00:00]\t說話者A\t華德教"
        with mock.patch.object(agy.subprocess, "run", fake):
            out = agy.correct_chunk("m", 0, 0, self.chunk, draft, "Recording Context: 教師會",
                                    ["Traditional Chinese"])
        self.assertEqual(out, "L0001\t華德福")
        (cmd, kw), = fake.runs()
        prompt = cmd[cmd.index("-p") + 1]
        self.assertIn(draft, prompt)
        self.assertIn(self.chunk, prompt)
        self.assertIn("教師會", prompt)
        self.assertIn("不要執行任何終端機指令", prompt)
        self.assertIn("lines 欄位", prompt)
        self.assertIn('"lines"', cmd[cmd.index("--json-schema") + 1])
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        self.assertEqual(kw["cwd"], os.path.dirname(self.chunk))

    def test_correct_prompt_pins_the_reply_format(self):
        text = P.format_correct(2, "20:00", ["Traditional Chinese"], "Recording Context: 教師會",
                                "L0007\t[00:20:01]\t說話者B\t好")
        self.assertIn("segment 2", text)
        self.assertIn("20:00", text)
        self.assertIn("L0007\t[00:20:01]\t說話者B\t好", text)
        self.assertIn("L0001<TAB>校正後文字", text)
        for rule in ("不要時間", "不要說話者", "程式碼區塊", "不要翻譯", "每個編號的文字寫在同一行，不要換行"):
            self.assertIn(rule, text)

    def test_propose_names_is_text_only_and_short_input_goes_inline(self):
        fake = FakeAgy(agy_result("speakers", "A\t王老師\t00:01 被點名"))
        with mock.patch.object(agy.subprocess, "run", fake):
            out = agy.propose_speaker_names("m", "[00:00:01] 說話者A：我是王老師", "背景：教師會",
                                            self.tmp.name)
        self.assertEqual(out, "A\t王老師\t00:01 被點名")
        (cmd, kw), = fake.runs()
        prompt = cmd[cmd.index("-p") + 1]
        self.assertIn("[00:00:01] 說話者A：我是王老師", prompt)
        self.assertIn("教師會", prompt)
        self.assertIn("不要執行任何終端機指令", prompt)
        self.assertIn("speakers 欄位", prompt)
        self.assertIn('"speakers"', cmd[cmd.index("--json-schema") + 1])
        self.assertEqual(kw["cwd"], self.tmp.name)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "speaker_names_request.md")))

    def test_propose_names_long_transcript_goes_through_a_file(self):
        long_text = "[00:00:01] 說話者A：很長的逐字稿。" * 8000
        fake = FakeAgy(agy_result("speakers", "A\t\t無明確線索"))
        with mock.patch.object(agy.subprocess, "run", fake):
            agy.propose_speaker_names("m", long_text, "", self.tmp.name)
        (cmd, kw), = fake.runs()
        prompt = cmd[cmd.index("-p") + 1]
        request = os.path.join(self.tmp.name, "speaker_names_request.md")
        self.assertNotIn(long_text, prompt)
        self.assertIn(request, prompt)
        self.assertIn("依檔案裡的指示提出說話者名單。", prompt)
        self.assertNotIn("撰寫摘要", prompt)
        self.assertEqual(kw["cwd"], self.tmp.name)
        with open(request, encoding="utf-8") as f:
            self.assertIn(long_text, f.read())

    def test_name_prompt_pins_the_reply_format(self):
        text = P.format_name_speakers("[00:00:01] 說話者A：大家好", "Recording Context: 教師會")
        self.assertIn("[00:00:01] 說話者A：大家好", text)
        self.assertIn("教師會", text)
        self.assertIn("A<TAB>建議名字<TAB>依據", text)
        self.assertIn("無明確線索", text)

    def test_summary_asks_for_attribution_only_with_speakers(self):
        on = P.format_summary("t", ["zh"], "Traditional Chinese", speakers=True)
        off = P.format_summary("t", ["zh"], "Traditional Chinese")
        self.assertIn("凡是提議、決定、分工與待辦", on)
        self.assertNotIn("凡是提議", off)

    def test_summary_prompt_without_speakers_is_byte_identical_to_before(self):
        # Baseline rendered by the template as of main, before {speaker_instruction} existed.
        with open(os.path.join(FIXTURES, "summary_prompt_baseline.json"), encoding="utf-8") as f:
            cases = json.load(f)
        self.assertGreaterEqual(len(cases), 3)
        for case in cases:
            self.assertEqual(P.format_summary(**case["kwargs"]), case["prompt"])
            self.assertEqual(P.format_summary(**case["kwargs"], speakers=False), case["prompt"])

    def test_speaker_instruction_is_one_line_after_the_timestamp_instruction(self):
        on = P.format_summary("t", ["zh"], "Traditional Chinese", speakers=True)
        off = P.format_summary("t", ["zh"], "Traditional Chinese")
        instruction = "逐字稿已標出說話者。"
        self.assertIn(instruction, on)
        tail = "anywhere in the summary.\nOutput only"
        self.assertIn(tail, off)
        start = on.index(instruction)
        line = on[start:on.index("\n", start)]
        self.assertEqual(on, off.replace(tail, "anywhere in the summary.\n" + line + "\nOutput only"))

    def test_generate_summary_passes_speakers_through(self):
        fake = FakeAgy(agy_result("summary", "## 概述 Overview\n內容"))
        with mock.patch.object(agy.subprocess, "run", fake):
            agy.generate_summary("m", [(0, "逐字稿")], "", ["Traditional Chinese"],
                                 "Traditional Chinese", work_dir=self.tmp.name, speakers=True)
        (cmd, kw), = fake.runs()
        self.assertIn("凡是提議、決定、分工與待辦", cmd[cmd.index("-p") + 1])

    def test_generate_summary_prompts_are_unchanged_without_speakers(self):
        rules = "不要執行任何終端機指令、不要建立或修改任何檔案。摘要的 Markdown 全文放在 summary 欄位。"
        fake = FakeAgy(agy_result("summary", "## s"))
        with mock.patch.object(agy.subprocess, "run", fake):
            agy.generate_summary("m", [(0, "第一段逐字稿")], "", ["Traditional Chinese"],
                                 "Traditional Chinese", work_dir=self.tmp.name)
        (cmd, _), = fake.runs()
        self.assertEqual(cmd[cmd.index("-p") + 1], P.format_summary(
            "[Segment 1 — 00:00]\n第一段逐字稿", ["Traditional Chinese"], "Traditional Chinese")
            + "\n\n" + rules)
        fake = FakeAgy(agy_result("summary", "## s"))
        with mock.patch.object(agy.subprocess, "run", fake):
            agy.generate_summary("m", [(0, "很長的逐字稿。" * 8000)], "", ["Traditional Chinese"],
                                 "Traditional Chinese", work_dir=self.tmp.name)
        (cmd, _), = fake.runs()
        path = os.path.join(os.path.abspath(self.tmp.name), agy.SUMMARY_REQUEST)
        self.assertEqual(cmd[cmd.index("-p") + 1],
                         f"用檔案檢視工具讀取 {agy.SUMMARY_REQUEST}（完整路徑 {path}），"
                         "檔案很長，一定要分段讀到檔案結尾再動筆。依檔案裡的指示撰寫摘要。" + rules)


class ChildConversationTest(unittest.TestCase):
    def test_subagent_ids_come_from_the_parent_transcript_log(self):
        with tempfile.TemporaryDirectory() as home:
            parent, child = "aaaaaaaa-0000-0000-0000-000000000001", "bbbbbbbb-0000-0000-0000-000000000002"
            log = os.path.join(home, "brain", parent, ".system_generated", "logs")
            os.makedirs(log)
            with open(os.path.join(log, "transcript.jsonl"), "w") as f:
                f.write('{"c":"Created the following subagent:\\n{\\n  \\"conversationId\\":  \\"%s\\"\\n}"}\n' % child)
            with mock.patch.dict(os.environ, {"AGY_HOME": home}):
                self.assertEqual(agy.child_conversations(parent), [child])


class CliBackendTest(unittest.TestCase):
    def parse(self, *argv, env=None):
        with mock.patch.object(sys, "argv", ["recording_to_summary.py", *argv]), \
             mock.patch.dict(os.environ, env or {}, clear=True):
            return cli.resolve_backend(cli.parse_args())

    def test_agy_is_the_default_and_needs_no_key(self):
        b = self.parse()
        self.assertEqual(b.name, "agy")
        self.assertEqual(b.transcribe_model, agy.DEFAULT_TRANSCRIBE_MODEL)
        self.assertEqual(b.summary_model, agy.DEFAULT_SUMMARY_MODEL)

    def test_model_flag_sets_both_agy_steps(self):
        b = self.parse("--model", "gemini-3.8-flash-high")
        self.assertEqual((b.transcribe_model, b.summary_model), ("gemini-3.8-flash-high",) * 2)

    def test_openrouter_backend_keeps_old_model_resolution(self):
        b = self.parse("--backend", "openrouter", env={"OPENROUTER_MODEL": "google/gemini-2.5-pro"})
        self.assertEqual(b.name, "openrouter")
        self.assertEqual((b.transcribe_model, b.summary_model), ("google/gemini-2.5-pro",) * 2)

    def test_backend_from_environment(self):
        self.assertEqual(self.parse(env={"RECORDING_SUMMARY_BACKEND": "openrouter"}).name, "openrouter")

    def test_footer_names_the_models(self):
        footer = self.parse().footer
        self.assertTrue(footer.startswith("Generated by recording_summary using "))
        self.assertIn(agy.DEFAULT_TRANSCRIBE_MODEL, footer)
        self.assertIn(agy.DEFAULT_SUMMARY_MODEL, footer)
        self.assertIn("via agy", footer)
        self.assertEqual(self.parse("--backend", "openrouter").footer,
                         f"Generated by recording_summary using {cli.DEFAULT_MODEL}")


if __name__ == "__main__":
    unittest.main()
