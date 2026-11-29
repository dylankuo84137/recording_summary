"""Tests for speaker draft lines, chunk splitting, correction parsing and transcript text."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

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

LINES = [Line("L0001", 0.0, 5.0, "A", "大家好，今天我們談冬季螺旋"),
         Line("L0002", 20.0, 25.0, "A", "第二句"),
         Line("L0003", 40.0, 45.0, "A", "第三句比較長一點點點點"),
         Line("L0004", 283.2, 290.0, "B", "因為去年我們大家都參加了這個活動"),
         Line("L0005", 300.0, 303.0, "B", "好")]
LINES3 = LINES + [Line("L0006", 400.0, 405.0, "C", "我補充一下")]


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

    def test_apply_corrections_accepts_the_tab_notation_echoed_from_the_prompt(self):   # F3
        lines = [Line(f"L{i:04d}", i, i + 1, "A", "x") for i in range(1, 5)]
        reply = ("L0001<TAB>華德福\n"
                 "L0002\\t優律美\n"                                   # a literal backslash-t
                 "L0003<tab>[00:00:03]<tab>說話者A<tab>三\n"
                 "L0004\\t[00:00:04]\\t說話者A\\t四")
        out = speakers.apply_corrections(lines, reply)
        self.assertEqual([l.text for l in out], ["華德福", "優律美", "三", "四"])
        self.assertTrue(all(l.corrected for l in out))

    def test_apply_corrections_joins_wrapped_rows_to_the_previous_id(self):             # F3
        lines = [Line(f"L{i:04d}", i, i + 1, "A", "x") for i in range(1, 5)]
        reply = ("以下是校正結果：\n"                       # before any id: ignored
                 "L0001\t今天我們討論\n冬季螺旋的意象\n"
                 "L0002\tWe talked about\nthe winter spiral\n"
                 "L0003\t\n好的\n"                          # the text itself went to the next row
                 "L0004\t最後一句\n"
                 "\n以上。")                               # after a blank row: not a continuation
        out = speakers.apply_corrections(lines, reply)
        self.assertEqual([l.text for l in out],
                         ["今天我們討論冬季螺旋的意象", "We talked about the winter spiral", "好的", "最後一句"])

    def test_continuation_row_echoing_a_draft_row_is_dropped(self):                     # R19
        lines = [Line("L0001", 0, 1, "A", "x"), Line("L0002", 2, 3, "A", "y")]
        for echoed in ("[00:00:02]\t說話者A\t二", "[00:00:02]<TAB>說話者A<TAB>二", "[00:00:02] 說話者A：二"):
            with self.subTest(echoed=echoed):
                out = speakers.apply_corrections(lines, f"L0001\t一\n{echoed}")
                self.assertEqual([l.text for l in out], ["一", "y"])

    def test_continuation_row_with_a_malformed_id_is_dropped_and_ends_the_line(self):  # R19
        lines = [Line("L0001", 0, 1, "A", "x"), Line("L0002", 2, 3, "A", "y")]
        for bad in ("Ｌ0002", "l0002", "Ｌ０００２"):
            with self.subTest(bad=bad):
                out = speakers.apply_corrections(lines, f"L0001\t一\n{bad}\t二\n三")
                self.assertEqual([l.text for l in out], ["一", "y"])   # 三 belonged to the bad row

    def test_continuation_row_has_echoed_time_or_speaker_stripped(self):               # R19
        lines = [Line("L0001", 0, 1, "A", "x")]
        for more in ("說話者A\t討論", "說話者A：討論", "[00:00:01] 討論", "[00:00:01]\\t討論"):
            with self.subTest(more=more):
                out = speakers.apply_corrections(lines, f"L0001\t今天我們\n{more}")
                self.assertEqual(out[0].text, "今天我們討論")

    def test_apply_corrections_does_not_continue_across_a_closing_fence(self):          # F3
        lines = [Line("L0001", 0, 1, "A", "x")]
        out = speakers.apply_corrections(lines, "```\nL0001\t一\n```\n希望有幫助")
        self.assertEqual(out[0].text, "一")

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

    def test_lines_round_trip_through_json_with_their_draft_id(self):
        lines = [Line("L0001", 0.5, 4.25, "A", "華德福學校", True), Line("L0002", 4.25, 9.0, "27", "由醫師面")]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lines.json")
            speakers.save_lines(path, lines, "0123456789abcdef")
            with open(path, encoding="utf-8") as f:
                text = f.read()
            self.assertIn("華德福學校", text)   # ensure_ascii=False
            self.assertEqual(json.loads(text)["draft"], "0123456789abcdef")
            draft, back = speakers.load_lines(path)
        self.assertEqual(draft, "0123456789abcdef")
        self.assertEqual(back, lines)
        self.assertTrue(all(isinstance(l, Line) for l in back))

    def test_list_shaped_cache_from_before_draft_ids_loads_without_an_id(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lines.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump([{"id": "L0001", "start": 0, "end": 1, "speaker": "A", "text": "舊", "corrected": True}], f)
            self.assertEqual(speakers.load_lines(path), (None, [Line("L0001", 0, 1, "A", "舊", True)]))

    def test_draft_id_fingerprints_segments_and_turns_only(self):
        raw = {"meta": {"gpu": "T4"}, **RAW}
        expected = hashlib.sha1(json.dumps({"segments": RAW["segments"], "turns": RAW["turns"]},
                                           sort_keys=True, ensure_ascii=False,
                                           separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
        self.assertEqual(speakers.draft_id(raw), expected)
        self.assertRegex(expected, r"^[0-9a-f]{16}$")
        self.assertEqual(speakers.draft_id({**raw, "meta": {"gpu": "L4"}}), expected)   # meta ignored
        merged = {"segments": RAW["segments"],
                  "turns": [dict(t, speaker="SPEAKER_00") for t in RAW["turns"]]}
        self.assertNotEqual(speakers.draft_id(merged), expected)   # pyannote numbered voices differently

    def test_display_name_falls_back_to_label_and_dash_means_attendee(self):
        self.assertEqual(speakers.display_name("B", {}), "說話者B")
        self.assertEqual(speakers.display_name("A", {"A": "阿明老師"}), "阿明老師")
        self.assertEqual(speakers.display_name("A", {"A": "-"}), "與會者")

    def test_hms(self):
        self.assertEqual(speakers.hms(283.2), "00:04:43")
        self.assertEqual(speakers.hms(3725), "01:02:05")

    def test_apply_corrections_strips_echoed_time_and_speaker_columns(self):
        lines = [Line("L0001", 0, 4, "A", "華德教"), Line("L0002", 4, 9, "27", "由醫師面"),
                 Line("L0003", 9, 12, "B", "原文")]
        reply = ("L0001\t[00:00:00]\t說話者A\t校正文字\n"
                 "L0002\t[00:00:04]\t說話者27\t第二句\n"
                 "L0003\t[00:00:09]\t說話者B\t")
        out = speakers.apply_corrections(lines, reply)
        self.assertEqual([l.text for l in out], ["校正文字", "第二句", "原文"])   # empty remainder keeps draft

    def test_save_lines_is_atomic(self):
        old = [Line("L0001", 0, 1, "A", "舊")]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lines.json")
            speakers.save_lines(path, old, "d1")
            self.assertEqual(os.listdir(d), ["lines.json"])             # no .part left behind
            with mock.patch("recording_summary.speakers.json.dump", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    speakers.save_lines(path, [Line("L0001", 0, 1, "A", "新")], "d2")
            self.assertEqual(speakers.load_lines(path), ("d1", old))     # old file untouched
            self.assertEqual(os.listdir(d), ["lines.json"])

    def test_format_segment_starts_new_row_at_80_char_cap(self):
        lines = [Line("L0001", 0, 2, "A", "甲" * 50 + "，"), Line("L0002", 2.5, 4, "A", "乙" * 50)]
        out = speakers.format_segment(lines, {}).split("\n")
        self.assertEqual(len(out), 2)
        self.assertTrue(out[1].startswith("[00:00:02] 說話者A："))

    def test_format_segment_speaker_change_starts_new_row_even_within_gap(self):
        lines = [Line("L0001", 0, 2, "A", "你好。"), Line("L0002", 2.5, 4, "B", "你好")]
        self.assertEqual(speakers.format_segment(lines, {}), "[00:00:00] 說話者A：你好。\n[00:00:02] 說話者B：你好")

    def test_format_segment_joins_unpunctuated_text_with_comma(self):
        lines = [Line("L0001", 0, 2, "A", "我們知道"), Line("L0002", 2.5, 4, "A", "故事")]
        self.assertEqual(speakers.format_segment(lines, {}), "[00:00:00] 說話者A：我們知道，故事")

    def test_parse_proposals_reads_letter_name_evidence(self):
        self.assertEqual(speakers.parse_proposals("A\t阿明老師\t主講\nB\t雅婷老師\t06:22 被稱呼為亞婷\nC\t\t無明確線索"),
                         {"A": ("阿明老師", "主講"), "B": ("雅婷老師", "06:22 被稱呼為亞婷"), "C": ("", "無明確線索")})

    def test_parse_proposals_tolerates_format_drift(self):
        reply = "```\n代號\t名字\t依據\n\n說話者A\t阿明老師\t主講\nb\t雅婷老師\n這是一句說明文字\n27\t\t\n```"
        self.assertEqual(speakers.parse_proposals(reply),
                         {"A": ("阿明老師", "主講"), "B": ("雅婷老師", ""), "27": ("", "")})

    def test_parse_proposals_accepts_the_tab_notation_echoed_from_the_prompt(self):   # F3
        reply = "A<TAB>阿明老師<TAB>主講\nB\\t雅婷老師\\t06:22 被稱呼\nC<tab><tab>無明確線索\n補充說明的一行"
        self.assertEqual(speakers.parse_proposals(reply),
                         {"A": ("阿明老師", "主講"), "B": ("雅婷老師", "06:22 被稱呼"), "C": ("", "無明確線索")})

    def test_written_tsv_is_unconfirmed_and_shows_samples(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            speakers.write_speakers_tsv(path, LINES, {"A": ("阿明老師", "主講")})
            self.assertIsNone(speakers.read_confirmed_names(path))
            rows = speakers.read_rows(path)
        self.assertEqual([r.letter for r in rows], ["A", "B"])
        self.assertEqual((rows[0].suggestion, rows[0].evidence, rows[0].confirmed), ("阿明老師", "主講", ""))
        self.assertEqual((rows[1].suggestion, rows[1].evidence), ("", ""))    # no proposal still listed
        self.assertIn("[00:04:43]", rows[1].samples)

    def test_samples_are_three_longest_in_time_order_cut_to_40_chars(self):
        lines = [Line("L0001", 0, 1, "A", "短"), Line("L0002", 10, 11, "A", "長" * 50),
                 Line("L0003", 20, 21, "A", "中" * 10), Line("L0004", 30, 31, "A", "較" * 20)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            speakers.write_speakers_tsv(path, lines, {})
            samples = speakers.read_rows(path)[0].samples
        self.assertEqual(samples, f"[00:00:10] {'長' * 40} ／ [00:00:20] {'中' * 10} ／ [00:00:30] {'較' * 20}")

    def test_cell_text_with_tabs_and_newlines_keeps_one_row_per_speaker(self):
        lines = [Line("L0001", 0, 1, "A", "有\t定位\r\n字元\u2028和另一個")]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            speakers.write_speakers_tsv(path, lines, {"A": ("阿明\t老師", "主\n講")})
            with open(path, encoding="utf-8") as f:
                self.assertEqual(len(f.read().splitlines()), 2)           # header + one speaker
            row = speakers.read_rows(path)[0]
        self.assertEqual((row.suggestion, row.evidence), ("阿明 老師", "主 講"))

    def test_confirmed_names_and_dash_means_attendee(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            speakers.write_speakers_tsv(path, LINES, {})
            with open(path, encoding="utf-8") as f:
                head = f.read().splitlines()[0]
            self.assertEqual(head.split("\t"), speakers.TSV_HEADER)
            with open(path, "w", encoding="utf-8") as f:
                f.write("\t".join(speakers.TSV_HEADER) + "\nA\t阿明老師\t主講\t\t阿明老師\nB\t\t\t\t-\n")
            self.assertEqual(speakers.read_confirmed_names(path), {"A": "阿明老師", "B": "與會者"})

    def test_hand_edited_tsv_still_reads(self):               # Review Focus 4
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("\ufeff代號\t建議名字\t依據\t代表發言\t確認名字\r\nB\t\t\t\t雅婷老師  \r\n\r\nA\t阿明老師\t\t\t阿明老師\r\n")
            self.assertEqual(speakers.read_confirmed_names(path), {"A": "阿明老師", "B": "雅婷老師"})

    def test_short_rows_are_padded_and_missing_confirmation_stays_unconfirmed(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("代號\t建議名字\t依據\t代表發言\t確認名字\nA\t阿明老師\nB\t\t\t\t雅婷老師\n")
            self.assertIsNone(speakers.read_confirmed_names(path))
            self.assertEqual([r.confirmed for r in speakers.read_rows(path)], ["", "雅婷老師"])

    def test_terminal_confirmation_accepts_renames_and_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            speakers.write_speakers_tsv(path, LINES3, {"A": ("阿明老師", "主講"), "B": ("雅婷老師", "被稱呼為亞婷")})
            shown = []
            names = speakers.confirm_in_terminal(path, input_fn=iter(["", "林雅婷", ""]).__next__,
                                                 print_fn=lambda *a: shown.append(" ".join(map(str, a))))
            self.assertEqual(names, {"A": "阿明老師", "B": "林雅婷", "C": "與會者"})   # Enter w/o suggestion -> 與會者
            self.assertEqual(speakers.read_confirmed_names(path), names)               # written back
        text = "\n".join(shown)
        self.assertIn("說話者A — 建議：阿明老師（主講）", text)
        self.assertIn("[00:04:43]", text)
        self.assertIn("名字 [Enter=接受建議, -=與會者]:", text)

    def test_terminal_confirmation_dash_means_attendee(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            speakers.write_speakers_tsv(path, LINES, {"A": ("阿明老師", "")})
            names = speakers.confirm_in_terminal(path, input_fn=iter(["-", " 雅婷老師 "]).__next__, print_fn=lambda *a: None)
        self.assertEqual(names, {"A": "與會者", "B": "雅婷老師"})

    def test_terminal_confirmation_keeps_a_name_already_in_the_file(self):   # F8
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            speakers.write_speakers_tsv(path, LINES3, {"A": ("阿明老師", "主講"), "B": ("雅婷老師", "")})
            rows = speakers.read_rows(path)
            rows[1].confirmed = "建宏老師"          # typed into the file by hand
            speakers._write_rows(path, rows)
            shown = []
            names = speakers.confirm_in_terminal(path, input_fn=iter(["", "", ""]).__next__,
                                                 print_fn=lambda *a: shown.append(" ".join(map(str, a))))
            self.assertEqual(names, {"A": "阿明老師", "B": "建宏老師", "C": "與會者"})
            self.assertEqual(speakers.read_confirmed_names(path), names)
        self.assertIn("建宏老師", "\n".join(s for s in shown if s.startswith("名字")))

    def test_terminal_answer_is_made_safe_for_one_tsv_cell(self):            # F8
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "speakers.tsv")
            speakers.write_speakers_tsv(path, LINES, {})
            names = speakers.confirm_in_terminal(path, input_fn=iter(["林\t雅婷 ", "-"]).__next__,
                                                 print_fn=lambda *a: None)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(len(f.read().splitlines()), 3)     # header + one row per speaker
            self.assertEqual(speakers.read_confirmed_names(path), {"A": "林 雅婷", "B": "與會者"})
        self.assertEqual(names, {"A": "林 雅婷", "B": "與會者"})

    def test_whisper_prompt_uses_title_speaker_notes_and_caps_length(self):
        p = speakers.whisper_prompt({"title": "教師會：冬季螺旋", "speaker": "阿明老師", "audience": "全校",
                                     "notes": "專有名詞：華德福、優律美" * 20})
        self.assertTrue(p.startswith("教師會：冬季螺旋。阿明老師。專有名詞"))
        self.assertLessEqual(len(p), 120)
        self.assertNotIn("全校", p)


if __name__ == "__main__":
    unittest.main()
