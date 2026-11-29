"""Tests for speaker draft lines, chunk splitting, correction parsing and transcript text."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recording_summary import speakers
from recording_summary.speakers import Line

RAW = {"segments": [
           {"start": 0.0, "end": 4.0, "text": "我們知道的故事嘛"},
           {"start": 4.5, "end": 9.0, "text": "因為去年我們大家"},
           {"start": 9.0, "end": 12.0, "text": "謝謝亞婷"},
           {"start": 30.0, "end": 31.0, "text": "嗯"},          # overlaps no turn
           {"start": 32.0, "end": 33.0, "text": "  "}],        # empty -> dropped
       "turns": [{"start": 0.0, "end": 4.2, "speaker": "SPEAKER_02"},
                 {"start": 4.2, "end": 9.0, "speaker": "SPEAKER_00"},
                 {"start": 9.0, "end": 12.0, "speaker": "SPEAKER_02"},
                 {"start": 28.0, "end": 29.5, "speaker": "SPEAKER_00"}]}


class SpeakersTest(unittest.TestCase):
    def test_build_lines_assigns_by_overlap_and_letters_by_first_appearance(self):
        lines = speakers.build_lines(RAW)
        self.assertEqual([l.id for l in lines], ["L0001", "L0002", "L0003", "L0004"])
        self.assertEqual([l.speaker for l in lines], ["A", "B", "A", "B"])  # L0004: nearest turn

    def test_build_lines_without_turns_is_all_speaker_a(self):   # Review Focus 2
        lines = speakers.build_lines({"segments": RAW["segments"], "turns": []})
        self.assertEqual({l.speaker for l in lines}, {"A"})

    def test_build_lines_letters_past_z_become_numbers(self):
        n = 28
        raw = {"segments": [{"start": i, "end": i + 1, "text": "x"} for i in range(n)],
               "turns": [{"start": i, "end": i + 1, "speaker": f"SPEAKER_{i:02d}"} for i in range(n)]}
        sp = [l.speaker for l in speakers.build_lines(raw)]
        self.assertEqual(sp[0], "A")
        self.assertEqual(sp[25], "Z")
        self.assertEqual(sp[26], "27")
        self.assertEqual(sp[27], "28")

    def test_split_by_chunk_uses_start_time_and_clamps_to_last_chunk(self):
        lines = [Line("L0001", 10, 20, "A", "a"), Line("L0002", 599, 605, "A", "b"),
                 Line("L0003", 600, 610, "B", "c"), Line("L0004", 1300, 1310, "B", "d")]
        parts = speakers.split_by_chunk(lines, 600, 2)
        self.assertEqual([[l.id for l in p] for p in parts], [["L0001", "L0002"], ["L0003", "L0004"]])

    def test_draft_text_lists_id_time_label_text(self):
        self.assertEqual(speakers.draft_text([Line("L0007", 283.2, 290, "B", "因為去年")]),
                         "L0007\t[00:04:43]\t說話者B\t因為去年")

    def test_apply_corrections_changes_text_only(self):
        lines = [Line("L0001", 0, 4, "A", "華德教"), Line("L0002", 4, 9, "B", "由醫師面")]
        out = speakers.apply_corrections(lines, "L0001\t華德福學校\nL0099\t不存在\n")
        self.assertEqual((out[0].text, out[0].corrected, out[0].speaker, out[0].start), ("華德福學校", True, "A", 0))
        self.assertEqual((out[1].text, out[1].corrected), ("由醫師面", False))   # missing id keeps draft

    def test_apply_corrections_tolerates_format_drift(self):   # Review Focus 3
        lines = [Line(f"L{i:04d}", i, i + 1, "A", "x") for i in range(1, 5)]
        reply = "```\nL1\t一\nL0002：二\nL0003 | 三\nL0004\t\n```"
        out = speakers.apply_corrections(lines, reply)
        self.assertEqual([l.text for l in out], ["一", "二", "三", "x"])          # empty text keeps draft

    def test_format_segment_names_every_line_and_merges_short_same_speaker_runs(self):
        lines = [Line("L0001", 0, 2, "A", "我們知道的故事嘛，"), Line("L0002", 2.5, 4, "A", "然後為什麼"),
                 Line("L0003", 9, 12, "B", "謝謝。")]
        self.assertEqual(speakers.format_segment(lines, {"A": "阿明老師"}),
                         "[00:00:00] 阿明老師：我們知道的故事嘛，然後為什麼\n[00:00:09] 說話者B：謝謝。")

    def test_format_segment_has_no_blank_lines(self):
        lines = [Line(f"L{i + 1:04d}", i * 5, i * 5 + 2, "A", f"第{i}句") for i in range(30)]  # 3 s gaps
        out = speakers.format_segment(lines, {})
        self.assertNotIn("\n\n", out)
        self.assertFalse(any(not row.strip() for row in out.split("\n")))
        self.assertGreater(len(out.split("\n")), 1)

    def test_lines_round_trip_through_json(self):
        lines = [Line("L0001", 0.5, 4.25, "A", "華德福學校", True), Line("L0002", 4.25, 9.0, "27", "由醫師面")]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lines.json")
            speakers.save_lines(path, lines)
            with open(path, encoding="utf-8") as f:
                self.assertIn("華德福學校", f.read())   # ensure_ascii=False
            back = speakers.load_lines(path)
        self.assertEqual(back, lines)
        self.assertTrue(all(isinstance(l, Line) for l in back))

    def test_display_name_falls_back_to_label_and_dash_means_attendee(self):
        self.assertEqual(speakers.display_name("B", {}), "說話者B")
        self.assertEqual(speakers.display_name("A", {"A": "阿明老師"}), "阿明老師")
        self.assertEqual(speakers.display_name("A", {"A": "-"}), "與會者")

    def test_hms(self):
        self.assertEqual(speakers.hms(283.2), "00:04:43")
        self.assertEqual(speakers.hms(3725), "01:02:05")

    def test_whisper_prompt_uses_title_speaker_notes_and_caps_length(self):
        p = speakers.whisper_prompt({"title": "教師會：冬季螺旋", "speaker": "阿明老師", "audience": "全校",
                                     "notes": "專有名詞：華德福、優律美" * 20})
        self.assertTrue(p.startswith("教師會：冬季螺旋。阿明老師。專有名詞"))
        self.assertLessEqual(len(p), 120)
        self.assertNotIn("全校", p)


if __name__ == "__main__":
    unittest.main()
