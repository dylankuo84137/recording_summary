import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from recording_summary import speakers
from recording_summary.colab import ColabError
from recording_summary.speaker_pipeline import (
    NeedsSpeakerNames, UNCORRECTED_NOTE, transcribe_with_speakers)

RAW = {
    "meta": {},
    "segments": [
        {"start": 0.0, "end": 5.0, "text": "華德福學校"},
        {"start": 6.0, "end": 9.0, "text": "今天討論課程"},
        {"start": 610.0, "end": 615.0, "text": "好的我知道"},
    ],
    "turns": [
        {"start": 0.0, "end": 5.5, "speaker": "SPEAKER_00"},
        {"start": 5.5, "end": 10.0, "speaker": "SPEAKER_01"},
        {"start": 605.0, "end": 620.0, "speaker": "SPEAKER_00"},
    ],
}


def fake_correct(model, chunk_index, start_sec, filepath, draft, context, source_langs):
    """Corrected reply: every draft row's text gets a trailing 。"""
    rows = []
    for row in draft.splitlines():
        cells = row.split("\t")
        rows.append(f"{cells[0]}\t{cells[3]}。")
    return "\n".join(rows)


PROPOSAL = "A\t阿明老師\t被稱呼\nB\t雅婷老師\t自我介紹"


class SpeakerPipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.chunk_dir = os.path.join(tmp.name, "audio_chunks")
        self.work = os.path.join(tmp.name, "work")
        os.makedirs(self.chunk_dir)
        os.makedirs(self.work)
        self.tsv = os.path.join(self.work, "speakers.tsv")
        self.chunks = [(0, 0.0, os.path.join(self.chunk_dir, "chunk_000.m4a")),
                       (1, 600.0, os.path.join(self.chunk_dir, "chunk_001.m4a"))]
        patches = {
            "draft": mock.patch("recording_summary.speaker_pipeline.colab.run_draft", return_value=RAW),
            "correct": mock.patch("recording_summary.speaker_pipeline.agy.correct_chunk", side_effect=fake_correct),
            "propose": mock.patch("recording_summary.speaker_pipeline.agy.propose_speaker_names", return_value=PROPOSAL),
            "duration": mock.patch("recording_summary.speaker_pipeline.get_duration", return_value=1200.0),
        }
        for name, p in patches.items():
            setattr(self, name, p.start())
            self.addCleanup(p.stop)

    def run_flow(self, interactive=False, chunks=None, raw=None):
        if raw is not None:
            self.draft.return_value = raw
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                return transcribe_with_speakers(
                    "meeting.m4a", chunks or self.chunks, self.chunk_dir, self.work, "校內會議",
                    {"title": "教師會議"}, ["zh"], "model-c", "model-n", 600, "T4", interactive)
        finally:
            self.out = buf.getvalue()

    def confirm_tsv(self, a="阿明老師", b="雅婷老師"):
        rows = speakers.read_rows(self.tsv)
        for r in rows:
            r.confirmed = {"A": a, "B": b}[r.letter]
        speakers._write_rows(self.tsv, rows)

    def write_sidecar(self, raw=RAW):
        with open(self.tsv + ".draft", "w", encoding="utf-8") as f:
            f.write(speakers.draft_id(raw) + "\n")

    def sidecar(self):
        with open(self.tsv + ".draft", encoding="utf-8") as f:
            return f.read().strip()

    def prepare_confirmed(self):
        lines = speakers.build_lines(RAW)
        speakers.write_speakers_tsv(self.tsv, lines, {})
        self.write_sidecar()
        self.confirm_tsv()

    def test_confirmed_names_produce_named_segments_and_caches(self):
        self.prepare_confirmed()
        out = self.run_flow()
        self.assertEqual([s for s, _ in out], [0, 600])
        self.assertIn("阿明老師：華德福學校。", out[0][1])
        self.assertIn("雅婷老師：今天討論課程。", out[0][1])
        self.assertIn("阿明老師：好的我知道。", out[1][1])
        self.assertNotIn("\n\n", out[0][1])
        self.assertTrue(os.path.exists(os.path.join(self.chunk_dir, "corrected_000.json")))
        self.assertTrue(os.path.exists(os.path.join(self.chunk_dir, "corrected_001.json")))
        self.assertFalse(os.path.exists(os.path.join(self.chunk_dir, "transcript_000.txt")))
        self.assertEqual(self.propose.call_count, 0)
        self.draft.assert_called_once_with("meeting.m4a", self.work, "教師會議", "T4", 1200.0)
        # raw 0-based index and start_sec reach agy exactly as the other backends get them
        args = self.correct.call_args_list[1].args
        self.assertEqual(args[:4], ("model-c", 1, 600.0, self.chunks[1][2]))
        self.assertIn("校正 chunk 01 (10:00)... ✓ (1 行，1 行已校正)", self.out)
        self.assertIn("✓", self.out)

    def test_rerun_uses_caches_without_calling_agy(self):
        self.prepare_confirmed()
        first = self.run_flow()
        self.correct.reset_mock()
        self.propose.reset_mock()
        second = self.run_flow()
        self.assertEqual(first, second)
        self.assertEqual(self.correct.call_count, 0)
        self.assertEqual(self.propose.call_count, 0)
        self.assertIn("[cached] 校正 chunk 00 (00:00)", self.out)

    def test_unconfirmed_names_non_interactive_stop_after_writing_tsv(self):
        with self.assertRaises(NeedsSpeakerNames) as cm:
            self.run_flow(interactive=False)
        self.assertEqual(cm.exception.path, self.tsv)
        self.assertEqual(self.propose.call_count, 1)
        rows = speakers.read_rows(self.tsv)
        self.assertEqual([(r.letter, r.suggestion, r.confirmed) for r in rows],
                         [("A", "阿明老師", ""), ("B", "雅婷老師", "")])
        # proposed names never reach the transcript before confirmation
        self.assertIn("speakers.tsv", self.out)
        self.confirm_tsv()
        self.correct.reset_mock()
        out = self.run_flow(interactive=False)
        self.assertEqual(self.propose.call_count, 1)
        self.assertEqual(self.correct.call_count, 0)    # corrections were cached before the stop
        self.assertIn("阿明老師：華德福學校。", out[0][1])

    def test_interactive_confirms_in_terminal(self):
        with mock.patch("recording_summary.speaker_pipeline.speakers.confirm_in_terminal",
                        return_value={"A": "甲老師", "B": "乙老師"}) as confirm:
            out = self.run_flow(interactive=True)
        confirm.assert_called_once_with(self.tsv)
        self.assertIn("甲老師：華德福學校。", out[0][1])
        self.assertIn("乙老師：今天討論課程。", out[0][1])

    def test_failed_correction_keeps_draft_marks_block_and_is_not_cached(self):
        self.prepare_confirmed()
        self.correct.side_effect = [RuntimeError("agy 掛了"), fake_correct("m", 1, 600.0, "", "L0003\t[00:10:10]\t說話者A\t好的我知道", "", [])]
        out = self.run_flow()
        self.assertTrue(out[0][1].startswith(UNCORRECTED_NOTE + "\n"))
        self.assertIn("阿明老師：華德福學校", out[0][1])
        self.assertNotIn("華德福學校。", out[0][1])
        self.assertNotIn("\n\n", out[0][1])
        self.assertFalse(os.path.exists(os.path.join(self.chunk_dir, "corrected_000.json")))
        self.assertTrue(os.path.exists(os.path.join(self.chunk_dir, "corrected_001.json")))
        self.assertFalse(out[1][1].startswith(UNCORRECTED_NOTE))
        self.assertIn("✗ 校正失敗，保留 Colab 草稿：agy 掛了", self.out)

    def test_prose_only_reply_counts_as_failed_correction_and_is_not_cached(self):
        self.prepare_confirmed()
        self.correct.side_effect = None
        self.correct.return_value = "抱歉，我無法處理這段音檔。"
        out = self.run_flow()
        for i in (0, 1):
            self.assertTrue(out[i][1].startswith(UNCORRECTED_NOTE + "\n"))
            self.assertFalse(os.path.exists(os.path.join(self.chunk_dir, f"corrected_{i:03d}.json")))
        self.assertIn("✗ 校正失敗，保留 Colab 草稿：", self.out)
        self.assertNotIn("✓", self.out)
        self.correct.reset_mock()
        self.run_flow()
        self.assertEqual(self.correct.call_count, 2)    # not cached, so a rerun retries

    def test_cache_write_failure_keeps_the_correction(self):
        self.prepare_confirmed()
        with mock.patch("recording_summary.speaker_pipeline.speakers.save_lines", side_effect=OSError("disk full")):
            out = self.run_flow()
        self.assertIn("阿明老師：華德福學校。", out[0][1])
        self.assertFalse(out[0][1].startswith(UNCORRECTED_NOTE))
        self.assertIn("警告", self.out)
        self.assertIn("disk full", self.out)
        self.assertNotIn("校正失敗", self.out)

    def test_single_speaker_recording(self):
        raw = {"meta": {}, "segments": RAW["segments"], "turns": []}
        self.propose.return_value = "A\t主講老師\t開場"
        with self.assertRaises(NeedsSpeakerNames):
            self.run_flow(raw=raw)
        rows = speakers.read_rows(self.tsv)
        self.assertEqual([r.letter for r in rows], ["A"])
        rows[0].confirmed = "主講老師"
        speakers._write_rows(self.tsv, rows)
        out = self.run_flow()
        self.assertIn("主講老師：華德福學校", out[0][1])
        self.assertNotIn("說話者", out[0][1] + out[1][1])

    def test_colab_error_propagates(self):
        self.draft.side_effect = ColabError("沒有 GPU")
        with self.assertRaises(ColabError):
            self.run_flow()
        self.assertEqual(self.correct.call_count, 0)

    def test_chunk_without_lines_makes_no_agy_call_and_no_cache(self):
        self.prepare_confirmed()
        raw = {"meta": {}, "segments": RAW["segments"][:2], "turns": RAW["turns"][:2]}
        self.write_sidecar(raw)        # the confirmed table belongs to this (shorter) draft
        out = self.run_flow(raw=raw)
        self.assertEqual(out[1], (600.0, "（這段沒有語音）"))
        self.assertEqual(self.correct.call_count, 1)
        self.assertFalse(os.path.exists(os.path.join(self.chunk_dir, "corrected_001.json")))

    def test_no_lines_at_all_skips_names(self):
        out = self.run_flow(raw={"meta": {}, "segments": [], "turns": []})
        self.assertEqual(out, [(0.0, "（這段沒有語音）"), (600.0, "（這段沒有語音）")])
        self.assertEqual(self.propose.call_count, 0)
        self.assertFalse(os.path.exists(self.tsv))

    def test_corrupt_cache_is_a_miss_and_is_rewritten(self):
        self.prepare_confirmed()
        bad = os.path.join(self.chunk_dir, "corrected_000.json")
        with open(bad, "w") as f:
            f.write('[{"id": "L0001", "sta')
        out = self.run_flow()
        self.assertEqual(self.correct.call_count, 2)
        self.assertIn("華德福學校。", out[0][1])
        self.assertEqual(speakers.load_lines(bad)[1][0].text, "華德福學校。")
        self.assertIn("警告", self.out)

    def test_cache_with_wrong_line_ids_is_a_miss(self):
        self.prepare_confirmed()
        bad = os.path.join(self.chunk_dir, "corrected_000.json")
        speakers.save_lines(bad, [speakers.Line("L0099", 0, 1, "A", "舊資料", True)], speakers.draft_id(RAW))
        out = self.run_flow()
        self.assertNotIn("舊資料", out[0][1])
        self.assertEqual([l.id for l in speakers.load_lines(bad)[1]], ["L0001", "L0002"])

    def test_stale_tsv_missing_a_letter_is_reproposed_and_needs_confirmation(self):
        lines = speakers.build_lines(RAW)
        speakers.write_speakers_tsv(self.tsv, [l for l in lines if l.speaker == "A"], {})
        self.write_sidecar()           # same draft: only the letter coverage (R10) is stale
        rows = speakers.read_rows(self.tsv)
        rows[0].confirmed = "阿明老師"
        speakers._write_rows(self.tsv, rows)
        with self.assertRaises(NeedsSpeakerNames):
            self.run_flow(interactive=False)
        self.assertEqual(self.propose.call_count, 1)
        self.assertEqual([r.letter for r in speakers.read_rows(self.tsv)], ["A", "B"])
        self.assertEqual([r.confirmed for r in speakers.read_rows(self.tsv)], ["", ""])
        self.assertEqual([r.confirmed for r in speakers.read_rows(self.tsv + ".bak")], ["阿明老師"])
        self.assertIn("少了這次出現的說話者", self.out)

    def test_propose_failure_still_writes_tsv_with_empty_suggestions(self):
        self.propose.side_effect = RuntimeError("agy down")
        with self.assertRaises(NeedsSpeakerNames):
            self.run_flow()
        self.assertEqual([r.suggestion for r in speakers.read_rows(self.tsv)], ["", ""])

    # -- F1: caches and names belong to the draft they came from ------------------------------
    def confirm_rows(self, names):
        rows = speakers.read_rows(self.tsv)
        for r in rows:
            r.confirmed = names[r.letter]
        speakers._write_rows(self.tsv, rows)

    def test_tsv_is_written_with_a_sidecar_naming_its_draft(self):
        with self.assertRaises(NeedsSpeakerNames):
            self.run_flow()
        self.assertEqual(self.sidecar(), speakers.draft_id(RAW))
        cached = json.load(open(os.path.join(self.chunk_dir, "corrected_000.json"), encoding="utf-8"))
        self.assertEqual(cached["draft"], speakers.draft_id(RAW))

    def test_redone_draft_with_merged_voices_asks_for_names_again(self):
        # Review repro: draft 1 had A/B/C confirmed; a redone draft merged B into A, and the old
        # fully confirmed table still "covered" A/B, so 建宏's line came out as 雅婷老師.
        segs = [{"start": 0.0, "end": 5.0, "text": "華德福學校"},
                {"start": 6.0, "end": 9.0, "text": "今天討論課程"},
                {"start": 12.0, "end": 15.0, "text": "我補充一下"}]
        first = {"meta": {}, "segments": segs,
                 "turns": [{"start": 0.0, "end": 5.5, "speaker": "SPEAKER_00"},
                           {"start": 5.5, "end": 10.0, "speaker": "SPEAKER_01"},
                           {"start": 11.0, "end": 16.0, "speaker": "SPEAKER_02"}]}
        redone = {"meta": {}, "segments": segs,
                  "turns": [{"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"},
                            {"start": 11.0, "end": 16.0, "speaker": "SPEAKER_01"}]}
        with self.assertRaises(NeedsSpeakerNames):
            self.run_flow(raw=first)
        self.confirm_rows({"A": "阿明老師", "B": "雅婷老師", "C": "建宏老師"})
        out = self.run_flow(raw=first)
        self.assertIn("建宏老師：我補充一下。", out[0][1])

        self.correct.reset_mock()
        self.propose.reset_mock()
        with self.assertRaises(NeedsSpeakerNames):
            self.run_flow(raw=redone)
        self.assertEqual(self.correct.call_count, 1)        # chunk 0 is corrected again
        self.assertEqual(self.propose.call_count, 1)
        self.assertEqual([(r.letter, r.confirmed) for r in speakers.read_rows(self.tsv)], [("A", ""), ("B", "")])
        self.assertEqual([r.confirmed for r in speakers.read_rows(self.tsv + ".bak")],
                         ["阿明老師", "雅婷老師", "建宏老師"])
        self.assertEqual(self.sidecar(), speakers.draft_id(redone))
        self.assertIn("speakers.tsv.bak", self.out)
        self.assertIn("不是這份 Colab 草稿的名單", self.out)
        draft, lines = speakers.load_lines(os.path.join(self.chunk_dir, "corrected_000.json"))
        self.assertEqual((draft, [l.speaker for l in lines]), (speakers.draft_id(redone), ["A", "A", "B"]))

        self.confirm_rows({"A": "阿明老師", "B": "建宏老師"})
        out = self.run_flow(raw=redone)
        self.assertIn("建宏老師：我補充一下。", out[0][1])
        self.assertNotIn("雅婷老師", out[0][1])

    def test_confirmed_tsv_without_sidecar_is_stale(self):
        speakers.write_speakers_tsv(self.tsv, speakers.build_lines(RAW), {})
        self.confirm_tsv()                  # fully confirmed, covers every letter, but no sidecar
        with self.assertRaises(NeedsSpeakerNames):
            self.run_flow()
        self.assertEqual(self.propose.call_count, 1)
        self.assertEqual([r.confirmed for r in speakers.read_rows(self.tsv)], ["", ""])
        self.assertEqual([r.confirmed for r in speakers.read_rows(self.tsv + ".bak")], ["阿明老師", "雅婷老師"])
        self.assertEqual(self.sidecar(), speakers.draft_id(RAW))

    def test_stale_tsv_replaces_an_older_bak(self):
        speakers.write_speakers_tsv(self.tsv, speakers.build_lines(RAW), {})
        self.confirm_tsv()
        with open(self.tsv + ".draft", "w", encoding="utf-8") as f:
            f.write("0000000000000000\n")
        with open(self.tsv + ".bak", "w", encoding="utf-8") as f:
            f.write("older backup\n")
        with self.assertRaises(NeedsSpeakerNames):
            self.run_flow()
        self.assertEqual([r.confirmed for r in speakers.read_rows(self.tsv + ".bak")], ["阿明老師", "雅婷老師"])

    def test_interactive_stale_tsv_is_confirmed_again_in_the_terminal(self):
        speakers.write_speakers_tsv(self.tsv, speakers.build_lines(RAW), {})
        self.confirm_tsv(a="舊甲", b="舊乙")
        with mock.patch("recording_summary.speaker_pipeline.speakers.confirm_in_terminal",
                        return_value={"A": "甲老師", "B": "乙老師"}) as confirm:
            out = self.run_flow(interactive=True)
        confirm.assert_called_once_with(self.tsv)
        self.assertIn("甲老師：華德福學校。", out[0][1])
        self.assertNotIn("舊甲", out[0][1])

    def test_correction_cache_from_another_draft_is_a_miss(self):
        self.prepare_confirmed()
        self.run_flow()
        stale = os.path.join(self.chunk_dir, "corrected_000.json")
        _, lines = speakers.load_lines(stale)
        speakers.save_lines(stale, [speakers.Line(l.id, l.start, l.end, l.speaker, "舊資料", True) for l in lines],
                            "ffffffffffffffff")
        self.correct.reset_mock()
        out = self.run_flow()
        self.assertEqual(self.correct.call_count, 1)        # only chunk 0 is redone
        self.assertNotIn("舊資料", out[0][1])
        self.assertIn("corrected_000.json", self.out)
        self.assertEqual(speakers.load_lines(stale)[0], speakers.draft_id(RAW))

    def test_list_shaped_cache_from_before_draft_ids_is_a_miss(self):
        self.prepare_confirmed()
        old = os.path.join(self.chunk_dir, "corrected_000.json")
        with open(old, "w", encoding="utf-8") as f:
            json.dump([{"id": i, "start": 0, "end": 1, "speaker": "A", "text": "舊資料", "corrected": True}
                       for i in ("L0001", "L0002")], f, ensure_ascii=False)
        out = self.run_flow()
        self.assertEqual(self.correct.call_count, 2)
        self.assertNotIn("舊資料", out[0][1])
        self.assertEqual(speakers.load_lines(old)[0], speakers.draft_id(RAW))

    # -- F9: a TSV that cannot be written is a Colab-step failure, not a crash ------------------
    def test_tsv_write_failure_is_a_colab_error(self):
        with mock.patch("recording_summary.speaker_pipeline.speakers.write_speakers_tsv",
                        side_effect=OSError(30, "Read-only file system")):
            with self.assertRaisesRegex(ColabError, "speakers.tsv.*Read-only file system"):
                self.run_flow()

    def test_sidecar_write_failure_is_a_colab_error(self):
        os.makedirs(self.tsv + ".draft")        # writing the sidecar fails
        with self.assertRaisesRegex(ColabError, r"speakers\.tsv\.draft"):
            self.run_flow()

    def test_bak_rename_failure_is_a_colab_error(self):
        speakers.write_speakers_tsv(self.tsv, speakers.build_lines(RAW), {})
        self.confirm_tsv()
        os.makedirs(os.path.join(self.tsv + ".bak", "x"))   # a non-empty directory cannot be replaced
        with self.assertRaisesRegex(ColabError, r"speakers\.tsv\.bak"):
            self.run_flow()
        self.assertEqual([r.confirmed for r in speakers.read_rows(self.tsv)], ["阿明老師", "雅婷老師"])

    def test_terminal_confirmation_write_failure_is_a_colab_error(self):
        with mock.patch("recording_summary.speaker_pipeline.speakers.confirm_in_terminal",
                        side_effect=OSError(28, "No space left on device")):
            with self.assertRaisesRegex(ColabError, "No space left on device"):
                self.run_flow(interactive=True)


if __name__ == "__main__":
    unittest.main()
