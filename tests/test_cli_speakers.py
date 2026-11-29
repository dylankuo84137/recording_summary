import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

from recording_summary import cli, colab, gdoc_sync, speaker_pipeline


def make_args(**kw):
    base = dict(speakers=True, colab_gpu="T4", chunk=600, backend="agy")
    base.update(kw)
    return argparse.Namespace(**base)


class TranscribeAudioTest(unittest.TestCase):
    def call(self, args, tws=None, plain=None):
        backend = cli.Backend("agy", "t-model", "s-model")
        chunks = [(0, 0.0, "/c/chunk_000.m4a")]
        with mock.patch.object(cli, "split_audio", return_value=chunks) as split, \
             mock.patch.object(cli.api, "transcribe_all",
                               return_value=plain or [(0.0, "plain")]) as plain_all, \
             mock.patch.object(cli.speaker_pipeline, "transcribe_with_speakers",
                               **(tws or {"return_value": [(0.0, "說話者A：hi")]})) as speaker_run, \
             contextlib.redirect_stdout(io.StringIO()) as out:
            result = cli.transcribe_audio(args, backend, "", "/a/audio.m4a", "/c", "/w",
                                          "ctx", {"title": "x"}, ["Traditional Chinese"])
        return result, split, plain_all, speaker_run, out.getvalue()

    def test_colab_failure_falls_back_to_plain_transcription(self):
        (transcripts, used), _, plain_all, speaker_run, out = self.call(
            make_args(), tws={"side_effect": colab.ColabError("沒有 HF token")})
        self.assertFalse(used)
        self.assertEqual(transcripts, [(0.0, "plain")])
        plain_all.assert_called_once()
        speaker_run.assert_called_once()
        self.assertIn("  ⚠ Colab 分人失敗（沒有 HF token），改用一般 agy 轉錄。", out)

    def test_speakers_success_skips_plain_transcription(self):
        (transcripts, used), _, plain_all, speaker_run, _ = self.call(make_args())
        self.assertTrue(used)
        self.assertEqual(transcripts, [(0.0, "說話者A：hi")])
        plain_all.assert_not_called()
        kwargs = speaker_run.call_args.kwargs
        self.assertEqual(kwargs["correct_model"], "t-model")
        self.assertEqual(kwargs["names_model"], "s-model")
        self.assertEqual(kwargs["chunk_seconds"], 600)
        self.assertEqual(kwargs["gpu"], "T4")
        self.assertIn("interactive", kwargs)

    def test_without_speakers_never_touches_the_speaker_pipeline(self):
        (transcripts, used), _, plain_all, speaker_run, _ = self.call(make_args(speakers=False))
        self.assertFalse(used)
        plain_all.assert_called_once()
        speaker_run.assert_not_called()

    def test_needs_speaker_names_propagates(self):
        with self.assertRaises(speaker_pipeline.NeedsSpeakerNames):
            self.call(make_args(), tws={"side_effect": speaker_pipeline.NeedsSpeakerNames("/w/speakers.tsv")})


class MainTest(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.addCleanup(os.chdir, self.cwd)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def run_main(self, *argv, tws=None, summary="SUMMARY"):
        chunk_dir = os.path.join(self.dir, "audio_chunks")

        def fake_split(audio, out_dir, secs):
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, "chunk_000.m4a")
            open(path, "w").close()
            return [(0, 0.0, path)]

        audio = os.path.join(self.dir, "meeting.m4a")
        with mock.patch.object(sys, "argv", ["rs", self.dir, *argv]), \
             mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(cli, "_load_dotenv"), \
             mock.patch("shutil.which", return_value="/usr/bin/agy"), \
             mock.patch.object(cli, "find_videos", return_value=[]), \
             mock.patch.object(cli, "find_audios", return_value=[audio]), \
             mock.patch.object(cli, "ask_context", return_value={}) as ask, \
             mock.patch.object(cli, "split_audio", side_effect=fake_split), \
             mock.patch.object(cli.speaker_pipeline, "transcribe_with_speakers",
                               **(tws or {"return_value": [(0.0, "說話者A：hi")]})), \
             mock.patch.object(cli.api, "transcribe_all", return_value=[(0.0, "plain")]), \
             mock.patch.object(cli.agy, "generate_summary", return_value=summary) as gen, \
             mock.patch("builtins.input", side_effect=AssertionError("no prompt expected")), \
             contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                cli.main()
                code = None
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), ask, gen, chunk_dir

    def test_speakers_with_openrouter_exits_1_before_asking_anything(self):
        code, out, ask, _, _ = self.run_main("--speakers", "--backend", "openrouter")
        self.assertEqual(code, 1)
        self.assertIn("ERROR: --speakers 目前只支援 agy 後端。", out)
        ask.assert_not_called()

    def test_needs_names_exits_3_and_keeps_chunks(self):
        tsv = os.path.join(self.dir, "speakers.tsv")
        code, out, _, gen, chunk_dir = self.run_main(
            "--speakers", tws={"side_effect": speaker_pipeline.NeedsSpeakerNames(tsv)})
        self.assertEqual(code, 3)
        self.assertIn("  請確認 speakers.tsv 的名字後用同一個指令重跑\n  " + tsv + "\n", out)
        self.assertTrue(os.path.isdir(chunk_dir))
        gen.assert_not_called()
        self.assertFalse(os.path.exists(os.path.join(self.dir, "summary.md")))

    def test_speakers_run_passes_speaker_mode_to_summary_and_footer(self):
        code, _, _, gen, chunk_dir = self.run_main("--speakers")
        self.assertIsNone(code)
        self.assertIs(gen.call_args.kwargs["speakers"], True)
        with open(os.path.join(self.dir, "summary.md")) as f:
            self.assertIn("pyannote on Colab*", f.read())
        self.assertFalse(os.path.exists(os.path.join(chunk_dir, "chunk_000.m4a")))   # audio cleaned up

    def test_speakers_run_keeps_corrections_and_deletes_only_chunk_audio(self):   # F2
        def speaker_run(audio, chunks, chunk_dir, *args, **kwargs):
            for i in (0, 1):
                with open(os.path.join(chunk_dir, f"corrected_{i:03d}.json"), "w") as f:
                    f.write("{}")
            open(os.path.join(chunk_dir, "chunk_001.m4a"), "w").close()
            return [(0.0, "說話者A：hi")]
        code, out, _, _, chunk_dir = self.run_main("--speakers", tws={"side_effect": speaker_run})
        self.assertIsNone(code)
        self.assertEqual(sorted(os.listdir(chunk_dir)), ["corrected_000.json", "corrected_001.json"])
        self.assertIn("corrected_NNN.json", out)
        self.assertNotIn("Cleaned up chunk directory.", out)

    def test_fallback_after_corrections_keeps_them(self):                    # R19
        def corrected_then_failed(audio, chunks, chunk_dir, *args, **kwargs):
            with open(os.path.join(chunk_dir, "corrected_000.json"), "w") as f:
                f.write("{}")
            open(os.path.join(chunk_dir, "transcript_000.txt"), "w").close()   # e.g. an older run's
            raise colab.ColabError("寫不了 speakers.tsv")
        code, out, _, gen, chunk_dir = self.run_main("--speakers", tws={"side_effect": corrected_then_failed})
        self.assertIsNone(code)
        self.assertIs(gen.call_args.kwargs["speakers"], False)
        self.assertEqual(os.listdir(chunk_dir), ["corrected_000.json"])
        self.assertIn("corrected_NNN.json", out)

    def test_fallback_with_nothing_to_keep_removes_the_chunk_directory(self):   # F2/R19
        code, out, _, _, chunk_dir = self.run_main(
            "--speakers", tws={"side_effect": colab.ColabError("x")})
        self.assertIsNone(code)
        self.assertFalse(os.path.exists(chunk_dir))
        self.assertIn("  Cleaned up chunk directory.\n", out)

    def test_plain_run_still_removes_the_whole_chunk_directory(self):          # R19
        chunk_dir = os.path.join(self.dir, "audio_chunks")
        os.makedirs(chunk_dir)
        with open(os.path.join(chunk_dir, "corrected_000.json"), "w") as f:   # from an earlier --speakers run
            f.write("{}")
        code, out, _, _, _ = self.run_main()
        self.assertIsNone(code)
        self.assertFalse(os.path.exists(chunk_dir))
        self.assertIn("  Cleaned up chunk directory.\n", out)

    def test_keep_chunks_keeps_everything_in_speakers_mode(self):
        code, _, _, _, chunk_dir = self.run_main("--speakers", "--keep-chunks")
        self.assertIsNone(code)
        self.assertEqual(os.listdir(chunk_dir), ["chunk_000.m4a"])

    def test_fallback_run_summarises_without_speaker_mode(self):
        code, _, _, gen, _ = self.run_main(
            "--speakers", tws={"side_effect": colab.ColabError("x")})
        self.assertIsNone(code)
        self.assertIs(gen.call_args.kwargs["speakers"], False)
        with open(os.path.join(self.dir, "summary.md")) as f:
            self.assertNotIn("pyannote", f.read())

    def test_no_transcribe_uses_the_flag_for_summary_mode(self):
        with open(os.path.join(self.dir, "full_transcript.txt"), "w") as f:
            f.write("[Segment 1 — 00:00]\n說話者A：hi\n\n")
        for flag, expected in (("--speakers", True), (None, False)):
            argv = ["--no-transcribe", "--no-concat", "--no-extract"] + ([flag] if flag else [])
            for name in ("combined.mp4", "audio.m4a"):
                open(os.path.join(self.dir, name), "w").close()
            code, _, _, gen, _ = self.run_main(*argv)
            self.assertIsNone(code)
            self.assertIs(gen.call_args.kwargs["speakers"], expected)


class FooterTest(unittest.TestCase):
    def test_footer_with_speakers_still_matches_gdoc_sync(self):
        b = cli.Backend("agy", "t", "s", speakers=True)
        self.assertRegex("\n---\n*" + b.footer + "*\n", gdoc_sync.FOOTER_RE)
        self.assertIn("pyannote", b.footer)
        self.assertTrue(b.footer.endswith(" + speakers by Breeze-ASR-25 and pyannote on Colab"))
        self.assertNotIn("\n", b.footer)

    def test_footer_without_speakers_is_unchanged(self):
        self.assertEqual(cli.Backend("agy", "t", "s").footer,
                         "Generated by recording_summary using t (transcription) + s (summary) via agy")


class TranscriptReloadTest(unittest.TestCase):
    def test_speaker_transcript_survives_no_transcribe_reload(self):
        transcripts = [(0.0, "說話者A：你好\n說話者B：嗨"), (600.0, "說話者A：繼續")]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "full_transcript.txt")
            with open(path, "w") as f:
                for i, (start, text) in enumerate(transcripts):
                    mins, secs = divmod(int(start), 60)
                    f.write(f"[Segment {i+1} — {mins:02d}:{secs:02d}]\n{text}\n\n")
            with open(path) as f:
                blocks = [b for b in f.read().split("\n\n") if b.strip()]
        self.assertEqual(len(blocks), 2)
        self.assertTrue(blocks[1].startswith("[Segment 2 — 10:00]"))


class ParseArgsTest(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, "argv", ["rs", *argv]), mock.patch.dict(os.environ, {}, clear=True):
            return cli.parse_args()

    def test_defaults_and_choices(self):
        a = self.parse()
        self.assertFalse(a.speakers)
        self.assertEqual(a.colab_gpu, "T4")
        self.assertEqual(self.parse("--speakers", "--colab-gpu", "L4").colab_gpu, "L4")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--colab-gpu", "V100")


if __name__ == "__main__":
    unittest.main()
