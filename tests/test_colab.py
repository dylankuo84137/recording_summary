"""Tests for the Colab draft runner; subprocess is mocked, no VM is ever started."""

import ast
import fcntl
import importlib.util
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recording_summary import colab, speakers

FAKE_COLAB = "/fake/bin/colab"
NOTICE = ("[colab] A new version of Colab CLI is available: 0.8.0 (current: 0.7.5)\n"
          "[colab] Run 'colab update' to update.\n"
          "[colab] To silence this check, set \"enable_update_check\": false in settings.json\n")
NEW_VM = "gpu-t4-new"
RESULT = {"meta": {"gpu": "Tesla T4", "audio_seconds": 600.0,
                   "asr_model": "MediaTek-Research/Breeze-ASR-25",
                   "diarization_model": "pyannote/speaker-diarization-community-1",
                   "timing": {"total": 222.8}},
          "segments": [{"start": 0.0, "end": 4.0, "text": "我們知道的故事嘛"}],
          "turns": [{"start": 0.0, "end": 4.2, "speaker": "SPEAKER_02"}]}


def recorded(result, local):
    """A fresh draft as run_draft caches it: the VM's result plus the local length it was made for."""
    return dict(result, meta=dict(result["meta"], local_duration=local))


def pkg_path(name):
    return os.path.join(os.path.dirname(os.path.abspath(colab.__file__)), name)


def done(cmd, stdout="", stderr=NOTICE, code=0):
    return subprocess.CompletedProcess(cmd, code, stdout=stdout, stderr=stderr)


class FakeColab:
    """Stands in for subprocess.run: a server-side set of VMs plus the CLI's local sessions.

    ``stop -s NAME`` only releases a VM the CLI recorded locally, like the real CLI, so a
    ``new`` that fails after the server assigned the VM can only be cleaned up by unassign.
    """

    def __init__(self, colab_py, server=()):
        self.colab_py = colab_py
        self.server = set(server)
        self.sessions = {}            # CLI-local session name -> endpoint
        self.calls = []
        self.failing = {}             # subcommand or helper action -> after_create
        self.flaky = {}               # helper action -> how many more calls fail (then it works)
        self.fail_stderr = "Traceback (most recent call last):\nRuntimeError: boom"
        self.during = {}              # subcommand or helper action -> hook run before it answers
        self.new_adds_vm = True
        self.hide_new_vm_once = False
        self.install_stdout = "[colab] Installing packages on rs (preferring uv)...\nInstallation Complete (via uv)!\n"
        self.exec_stdout = "[job] decode: 3.1s\n[job] DONE {}\n"
        self.exec_stderr = NOTICE
        self.download_text = json.dumps(RESULT, ensure_ascii=False)

    def fail(self, name, after_create=False):
        self.failing[name] = after_create

    def __call__(self, cmd, **kw):
        cmd = list(cmd)
        self.calls.append((cmd, kw))
        if cmd[0] == self.colab_py:
            return self._helper(cmd)
        assert cmd[0] == FAKE_COLAB and cmd[1] == "--config", cmd
        sub, name = cmd[3], cmd[5]
        if sub in self.during:
            self.during[sub]()
        if sub in self.failing:
            if sub == "new" and self.failing[sub]:
                self.server.add(NEW_VM)       # assigned server-side, never saved locally
            return done(cmd, stdout="[colab] Error", stderr=NOTICE + self.fail_stderr, code=1)
        if sub == "new" and self.new_adds_vm:
            self.server.add(NEW_VM)
            self.sessions[name] = NEW_VM
        elif sub == "stop" and name in self.sessions:
            self.server.discard(self.sessions.pop(name))
        elif sub == "install":
            return done(cmd, stdout=self.install_stdout)
        elif sub == "exec":
            return done(cmd, stdout=self.exec_stdout, stderr=self.exec_stderr)
        elif sub == "download":
            with open(cmd[-1], "w", encoding="utf-8") as f:
                f.write(self.download_text)
        return done(cmd)

    def _helper(self, cmd):
        assert cmd[1:3] == ["-I", pkg_path("colab_assignments.py")], cmd
        action = cmd[3]
        if action in self.during:
            self.during[action]()
        if action in self.failing or self.flaky.get(action):
            if self.flaky.get(action):
                self.flaky[action] -= 1
            return done(cmd, stderr="Traceback ...\nRefreshError: invalid_grant", code=1)
        if action == "list":
            listed = set(self.server)
            if self.hide_new_vm_once and NEW_VM in listed:
                self.hide_new_vm_once = False
                listed.discard(NEW_VM)
            return done(cmd, stdout=json.dumps(sorted(listed)) + "\n", stderr="")
        assert action == "unassign", cmd
        self.server -= set(cmd[4:])
        return done(cmd, stderr="")

    # -- views -------------------------------------------------------------------------------
    def cli_calls(self):
        return [c for c, _ in self.calls if c[0] == FAKE_COLAB]

    def subcommands(self):
        return [c[3] for c in self.cli_calls()]

    def cli(self, sub):
        return [c for c in self.cli_calls() if c[3] == sub]

    def helper_calls(self, action=None):
        return [c for c, _ in self.calls
                if c[0] == self.colab_py and (action is None or c[3] == action)]

    def unassigned(self):
        return [ep for c in self.helper_calls("unassign") for ep in c[4:]]


class ColabCase(unittest.TestCase):
    """Temp state/work dirs, env overrides, a fake colab and a patched sleep."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.state = os.path.join(self.tmp, "state")
        self.work = os.path.join(self.tmp, "work")
        os.makedirs(self.work)
        audio_dir = os.path.join(self.tmp, "錄音 資料")
        os.makedirs(audio_dir)
        self.audio = os.path.join(audio_dir, "11月25日 1432-教師會談冬季螺旋.m4a")
        open(self.audio, "wb").close()
        self.token = os.path.join(self.tmp, "hf_token")
        with open(self.token, "w") as f:
            f.write("hf_test\n")
        self.colab_py = os.path.join(self.tmp, "colab-python")
        open(self.colab_py, "w").close()

        self.addCleanup(mock.patch.stopall)
        mock.patch.dict(os.environ, {"RECORDING_SUMMARY_STATE": self.state,
                                     "HF_TOKEN_FILE": self.token,
                                     "COLAB_PYTHON": self.colab_py}).start()
        self.which = mock.patch.object(colab.shutil, "which", return_value=FAKE_COLAB).start()
        self.sleep = mock.patch.object(colab.time, "sleep").start()
        self.fake = FakeColab(self.colab_py)
        mock.patch.object(colab.subprocess, "run", self.fake).start()
        self.out = io.StringIO()

    def run_draft(self, prompt="提示", **kw):
        kw.setdefault("duration", 600)
        with redirect_stdout(self.out):
            return colab.run_draft(self.audio, self.work, prompt, **kw)

    def record(self):
        with open(os.path.join(self.state, "colab-owned.json"), encoding="utf-8") as f:
            return json.load(f)

    def write_record(self, endpoints):
        os.makedirs(self.state, exist_ok=True)
        with open(os.path.join(self.state, "colab-owned.json"), "w", encoding="utf-8") as f:
            json.dump(endpoints, f)

    def draft_path(self):
        return os.path.join(self.work, colab.DRAFT_FILE)


class RunDraftTest(ColabCase):
    # -- the normal run --------------------------------------------------------------------
    def test_success_runs_steps_in_order_and_releases_vm(self):
        raw = self.run_draft()
        self.assertEqual(self.fake.subcommands(),
                         ["new", "upload", "upload", "upload", "install", "exec", "download", "stop"])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(raw["segments"][0]["text"], "我們知道的故事嘛")
        self.assertTrue(os.path.exists(os.path.join(self.work, "colab_draft.json")))
        self.assertFalse(os.path.exists(self.draft_path() + ".part"))
        self.assertEqual(self.record(), [])
        self.assertIn("已釋放 VM", self.out.getvalue())

    def test_every_cli_call_uses_local_config_and_one_session_name(self):
        self.run_draft()
        config = os.path.join(self.state, "colab-sessions.json")
        names = set()
        for cmd in self.fake.cli_calls():
            self.assertEqual(cmd[1:3], ["--config", config])
            self.assertEqual(cmd[4], "-s")
            names.add(cmd[5])
        name, = names
        self.assertRegex(name, r"^rs-\d{8}-\d{6}$")
        self.assertEqual(self.fake.cli("new")[0][6:], ["--gpu", "T4"])
        self.assertEqual(self.fake.cli("install")[0][6:], ["pyannote.audio>=4.1,<5"])
        for _, kw in self.fake.calls:
            self.assertEqual((kw["capture_output"], kw["text"], kw["stdin"]),
                             (True, True, subprocess.DEVNULL))
            # child output is decoded as UTF-8 whatever the locale, and terminal signals
            # (Ctrl-C, SSH hangup) reach only this process, never a cleanup child
            self.assertEqual((kw["encoding"], kw["errors"]), ("utf-8", "replace"))
            self.assertIs(kw["start_new_session"], True)

    def test_uploads_audio_token_and_prompt_to_fixed_remote_paths(self):
        prompts = []

        def read(path):
            with open(path, encoding="utf-8") as f:
                return f.read()
        self.fake.during["upload"] = lambda: prompts.append(
            [read(c[6]) for c in self.fake.cli("upload") if c[7] == "/content/prompt.txt"])
        self.run_draft(prompt="教師會：冬季螺旋。阿明老師。")
        uploads = [c[6:] for c in self.fake.cli("upload")]
        self.assertEqual([u[1] for u in uploads], ["/content/in.m4a", "/content/hf_token",
                                                   "/content/prompt.txt"])
        self.assertEqual(uploads[1][0], self.token)
        self.assertEqual(prompts[-1], ["教師會：冬季螺旋。阿明老師。"])
        self.assertFalse(os.path.exists(uploads[2][0]))      # temp prompt file is removed

    def test_empty_prompt_is_not_uploaded(self):
        self.run_draft(prompt="")
        self.assertEqual([c[7] for c in self.fake.cli("upload")],
                         ["/content/in.m4a", "/content/hf_token"])

    def test_audio_path_with_spaces_and_chinese_is_one_argument(self):   # Review Focus 1
        self.run_draft()
        first = self.fake.cli("upload")[0]
        self.assertEqual(first[6:], [self.audio, "/content/in.m4a"])

    def test_exec_timeout_scales_with_duration(self):                    # Review Focus 5
        self.assertEqual(colab.exec_timeout(600), 1260)
        self.assertEqual(colab.exec_timeout(14400), 9540)
        self.run_draft(duration=600)
        exec_cmd, = self.fake.cli("exec")
        self.assertEqual(exec_cmd[6:], ["--timeout", "1260", "-f", pkg_path("colab_job.py")])
        self.assertTrue(os.path.isfile(exec_cmd[-1]))

    def test_claim_is_recorded_before_anything_else_runs_on_the_vm(self):
        seen = []
        self.fake.during["upload"] = lambda: seen.append(self.record())
        self.run_draft()
        self.assertEqual(seen[0], [NEW_VM])
        self.assertFalse(os.path.exists(os.path.join(self.state, "colab-owned.json.part")))

    # -- failures: our VM is always released, nothing else is touched ----------------------
    def test_new_failing_after_creating_vm_still_releases_it(self):    # the pilot's NFS-lock failure
        self.fake.fail("new", after_create=True)
        with self.assertRaises(colab.ColabError):
            self.run_draft(prompt="")
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.record(), [])
        self.assertNotIn("upload", self.fake.subcommands())

    def test_new_failing_without_a_vm_raises_and_releases_nothing(self):
        self.fake.fail("new")
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertEqual(self.fake.unassigned(), [])
        self.sleep.assert_called_once_with(5)              # F6: a failed `new` is listed twice
        self.assertEqual(len(self.fake.helper_calls("list")), 3)   # before, and twice after

    def test_failed_new_whose_vm_lands_late_is_still_claimed(self):         # F6
        self.fake.fail("new", after_create=True)
        self.fake.hide_new_vm_once = True                  # e.g. the CLI's own retries ran out
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.sleep.assert_called_once_with(5)
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_exec_failure_stops_vm_and_raises(self):
        self.fake.fail("exec")
        self.fake.fail_stderr = "Traceback (most recent call last):\nTimeoutError: timed out"
        with self.assertRaises(colab.ColabError) as cm:
            self.run_draft()
        self.assertIn("TimeoutError: timed out", str(cm.exception))
        self.assertNotIn("A new version", str(cm.exception))
        self.assertEqual(self.fake.subcommands()[-1], "stop")
        self.assertNotIn("download", self.fake.subcommands())
        self.assertEqual(self.fake.server, set())
        self.assertFalse(os.path.exists(self.draft_path()))

    def test_job_that_failed_on_the_vm_is_an_error_although_exec_exits_0(self):
        # `colab exec` turns a remote exception into kernel output, not an exit code.
        self.fake.exec_stdout = "[job] decode: 3.1s\n"
        self.fake.exec_stderr = NOTICE + "SystemExit: /content/hf_token missing\n"
        with self.assertRaises(colab.ColabError) as cm:
            self.run_draft()
        self.assertIn("hf_token missing", str(cm.exception))
        self.assertNotIn("download", self.fake.subcommands())
        self.assertEqual(self.fake.server, set())

    def test_unreadable_result_is_not_cached(self):
        self.fake.download_text = '{"segments": ['
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertFalse(os.path.exists(self.draft_path()))
        self.assertFalse(os.path.exists(self.draft_path() + ".part"))
        self.assertEqual(self.fake.server, set())

    def test_stop_failure_still_unassigns_the_vm(self):
        self.fake.fail("stop")
        raw = self.run_draft()
        self.assertEqual(raw, recorded(RESULT, 600))
        self.assertNotIn("失敗（colab stop", self.out.getvalue())   # Minor 8: no doubled prefix
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_vm_started_elsewhere_during_the_run_is_not_touched(self):
        self.fake.during["exec"] = lambda: self.fake.server.add("browser-vm")
        self.fake.fail("stop")             # force the unassign path to look at the listing
        self.run_draft()
        self.assertEqual(self.fake.server, {"browser-vm"})
        self.assertNotIn("browser-vm", self.fake.unassigned())

    def test_preexisting_vm_is_not_touched(self):
        self.fake.server = {"mine-before"}
        self.fake.fail("exec")
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertEqual(self.fake.server, {"mine-before"})
        self.assertNotIn("mine-before", self.fake.unassigned())
        self.assertEqual(self.record(), [])

    def test_leftover_from_interrupted_run_is_released_first(self):
        self.write_record(["gpu-old"])
        self.fake.server = {"gpu-old", "mine-before"}
        self.run_draft()
        order = [c[3] if c[0] == FAKE_COLAB else f"helper-{c[3]}" for c, _ in self.fake.calls]
        self.assertLess(order.index("helper-unassign"), order.index("new"))
        self.assertEqual(self.fake.helper_calls("unassign")[0][4:], ["gpu-old"])
        self.assertEqual(self.fake.server, {"mine-before"})
        self.assertEqual(self.record(), [])

    def test_leftover_already_gone_is_dropped_without_unassign(self):
        self.write_record(["gpu-gone"])
        self.run_draft()
        self.assertNotIn("gpu-gone", self.fake.unassigned())
        self.assertEqual(self.record(), [])

    def test_leftover_that_cannot_be_released_blocks_a_new_vm(self):
        self.write_record(["gpu-old"])
        self.fake.server = {"gpu-old"}
        self.fake.fail("unassign")
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertNotIn("new", self.fake.subcommands())
        self.assertEqual(self.record(), ["gpu-old"])

    def test_slow_listing_is_retried_after_5s(self):
        self.fake.hide_new_vm_once = True
        self.run_draft()
        self.sleep.assert_called_once_with(5)
        self.assertEqual(self.fake.server, set())
        self.assertIn("upload", self.fake.subcommands())

    def test_vm_that_never_shows_up_in_the_listing_stops_the_run(self):
        self.fake.new_adds_vm = False
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertNotIn("upload", self.fake.subcommands())
        self.assertEqual(self.fake.subcommands()[-1], "stop")

    def test_listing_failure_right_after_new_stops_the_run_and_stops_the_session(self):
        self.fake.during["new"] = lambda: self.fake.fail("list")
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertNotIn("upload", self.fake.subcommands())
        self.assertEqual(self.fake.subcommands()[-1], "stop")
        self.assertEqual(self.fake.server, set())          # `colab stop` released it
        self.assertIn("colab sessions", self.out.getvalue())

    def test_interrupt_during_new_still_claims_and_releases(self):
        def interrupted():
            self.fake.server.add(NEW_VM)
            raise KeyboardInterrupt
        self.fake.during["new"] = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.run_draft()
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_record_write_failure_after_new_names_the_real_cause(self):  # Minor 8
        os.makedirs(os.path.join(self.state, "colab-owned.json.part"))  # the atomic write fails
        with self.assertRaisesRegex(colab.ColabError, "寫不進 VM 紀錄檔"):
            self.run_draft()
        self.assertNotIn("upload", self.fake.subcommands())
        self.assertEqual(self.fake.server, set())

    def test_cached_run_leaves_the_record_to_a_run_holding_the_lock(self):  # Minor 8
        with open(self.draft_path(), "w", encoding="utf-8") as f:
            json.dump(RESULT, f)
        self.write_record([NEW_VM])
        self.fake.server = {NEW_VM}
        with open(os.path.join(self.state, "colab.lock"), "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.run_draft(), RESULT)
        self.assertEqual(self.fake.calls, [])
        self.assertIn("由它負責釋放", self.out.getvalue())
        self.assertNotIn("沒能釋放", self.out.getvalue())

    def test_interrupted_new_whose_vm_lands_late_is_still_claimed(self):   # Minor 2
        def interrupted():
            self.fake.server.add(NEW_VM)
            self.fake.hide_new_vm_once = True      # assigned, not listed yet
            raise KeyboardInterrupt
        self.fake.during["new"] = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.run_draft()
        self.sleep.assert_called_once_with(5)
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_new_killed_by_its_local_timeout_counts_as_interrupted(self):   # Minor 2
        def timed_out():
            self.fake.server.add(NEW_VM)
            self.fake.hide_new_vm_once = True
            raise subprocess.TimeoutExpired("colab", colab.STEP_TIMEOUT["new"])
        self.fake.during["new"] = timed_out
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.sleep.assert_called_once_with(5)
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())

    def test_interrupted_new_with_nothing_listed_warns_to_check(self):   # Minor 2
        def interrupted():
            raise KeyboardInterrupt
        self.fake.during["new"] = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.run_draft()
        self.sleep.assert_called_once_with(5)
        self.assertIn("colab sessions", self.out.getvalue())

    def test_unreadable_token_raises_before_any_vm(self):                # Minor 3
        with open(self.token, "wb") as f:
            f.write(b"\xff\xfe hf_")
        with self.assertRaisesRegex(colab.ColabError, "HF token"):
            self.run_draft()
        self.assertEqual(self.fake.calls, [])

    def test_prompt_file_failure_is_a_colab_error_and_releases(self):    # Minor 3
        with mock.patch.object(colab.tempfile, "mkstemp", side_effect=OSError(28, "No space")):
            with self.assertRaises(colab.ColabError):
                self.run_draft()
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_draft_rename_failure_is_a_colab_error_and_releases(self):   # Minor 3
        real = os.replace

        def replace(src, dst):
            if dst.endswith(colab.DRAFT_FILE):
                raise OSError(116, "Stale file handle")
            return real(src, dst)
        with mock.patch.object(colab.os, "replace", replace):
            with self.assertRaises(colab.ColabError):
                self.run_draft()
        self.assertFalse(os.path.exists(self.draft_path() + ".part"))
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_done_marker_echoed_in_a_traceback_is_not_success(self):    # Minor 4
        self.fake.exec_stdout = "[job] decode: 3.1s\n"
        self.fake.exec_stderr = (NOTICE + 'Traceback (most recent call last):\n'
                                 '    print("[job] DONE", json.dumps(meta))\n'
                                 'OSError: [Errno 28] No space left on device\n')
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertNotIn("download", self.fake.subcommands())

    def test_done_marker_must_start_a_stdout_line(self):                 # Minor 4
        self.fake.exec_stdout = 'echo: print("[job] DONE")\n'
        with self.assertRaises(colab.ColabError):
            self.run_draft()

    def test_failed_install_stops_before_the_long_job(self):             # Minor 5
        self.fake.install_stdout = "[colab] Installing packages on rs (preferring uv)...\n"
        self.fake.fail_stderr = ""
        with self.assertRaisesRegex(colab.ColabError, "pyannote"):
            self.run_draft()
        self.assertNotIn("exec", self.fake.subcommands())
        self.assertEqual(self.fake.server, set())

    def test_release_failure_keeps_vm_in_record_without_masking_the_error(self):
        self.fake.fail("exec")
        self.fake.fail_stderr = "RuntimeError: CUDA out of memory"
        self.fake.during["stop"] = lambda: (self.fake.fail("stop"), self.fake.fail("list"))
        with self.assertRaises(colab.ColabError) as cm:
            self.run_draft()
        self.assertIn("CUDA out of memory", str(cm.exception))
        self.assertEqual(self.record(), [NEW_VM])
        self.assertIn("colab sessions", self.out.getvalue())

    def test_release_failure_after_a_good_run_raises_and_keeps_the_draft(self):
        self.fake.during["stop"] = lambda: (self.fake.fail("stop"), self.fake.fail("unassign"))
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertEqual(self.record(), [NEW_VM])
        self.assertTrue(os.path.exists(self.draft_path()))

    def test_release_check_is_retried_after_a_transient_failure(self):      # F7
        self.fake.fail("stop")             # leave the release to the listing + unassign
        self.fake.during["stop"] = lambda: self.fake.flaky.update(list=1)
        self.assertEqual(self.run_draft(), recorded(RESULT, 600))
        self.assertEqual(self.sleep.call_args_list, [mock.call(5)])
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_release_check_backs_off_5s_then_15s(self):                     # F7
        self.fake.fail("stop")
        self.fake.during["stop"] = lambda: self.fake.flaky.update(unassign=2)
        self.assertEqual(self.run_draft(), recorded(RESULT, 600))
        self.assertEqual(self.sleep.call_args_list, [mock.call(5), mock.call(15)])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_release_check_gives_up_after_three_attempts(self):             # F7
        self.fake.during["stop"] = lambda: (self.fake.fail("stop"), self.fake.fail("list"))
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertEqual(self.sleep.call_args_list, [mock.call(5), mock.call(15)])
        self.assertEqual(len(self.fake.helper_calls("list")), 5)   # before + after new, 3 release checks
        self.assertEqual(self.record(), [NEW_VM])

    def test_release_check_is_retried_on_the_failure_path_too(self):        # F7
        self.fake.fail("exec")
        self.fake.fail_stderr = "RuntimeError: CUDA out of memory"
        self.fake.fail("stop")
        self.fake.during["stop"] = lambda: self.fake.flaky.update(list=1)
        with self.assertRaisesRegex(colab.ColabError, "CUDA out of memory"):
            self.run_draft()
        self.assertEqual(self.sleep.call_args_list, [mock.call(5)])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_downloaded_result_with_a_malformed_segment_is_not_cached(self):  # F9
        self.fake.download_text = json.dumps({"segments": [{"start": 0.0, "end": 1.0}], "turns": []})
        with self.assertRaisesRegex(colab.ColabError, "segments"):
            self.run_draft()
        self.assertFalse(os.path.exists(self.draft_path()))
        self.assertEqual(self.fake.server, set())

    def test_cached_draft_with_a_malformed_segment_or_turn_is_a_colab_error(self):   # F9
        bad_drafts = [
            {"segments": [{"start": "0", "end": 4.0, "text": "x"}], "turns": []},
            {"segments": [{"start": 0.0, "text": "x"}], "turns": []},
            {"segments": [{"start": 0.0, "end": 4.0, "text": None}], "turns": []},
            {"segments": ["x"], "turns": []},
            {"segments": [{"start": 0.0, "end": float("nan"), "text": "x"}], "turns": []},
            {"segments": [], "turns": [{"start": 0.0, "end": 1.0, "speaker": 0}]},
            {"segments": [], "turns": [{"start": 0.0, "end": True, "speaker": "SPEAKER_00"}]},
            {"segments": [], "turns": [{"end": 1.0, "speaker": "SPEAKER_00"}]},
        ]
        for bad in bad_drafts:
            with self.subTest(bad=bad):
                with open(self.draft_path(), "w", encoding="utf-8") as f:
                    json.dump(bad, f)
                with self.assertRaisesRegex(colab.ColabError, "colab_draft.json"):
                    self.run_draft()
        self.assertEqual(self.fake.calls, [])

    def test_second_run_while_locked_raises_without_starting_a_vm(self):
        os.makedirs(self.state)
        with open(os.path.join(self.state, "colab.lock"), "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(colab.ColabError, "另一個 --speakers 正在使用 Colab"):
                self.run_draft()
        self.assertEqual(self.fake.calls, [])

    def test_lock_is_released_after_a_run(self):
        self.fake.fail("exec")
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        with open(os.path.join(self.state, "colab.lock"), "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)   # would raise if still held

    # -- cache and prerequisites -------------------------------------------------------------
    def test_cached_draft_skips_colab_entirely(self):
        with open(self.draft_path(), "w", encoding="utf-8") as f:
            json.dump(RESULT, f)
        self.which.return_value = None
        self.assertEqual(self.run_draft(), RESULT)
        self.assertEqual(self.fake.calls, [])

    def write_cached(self, local=None, audio_seconds=600.0):
        meta = dict(RESULT["meta"], audio_seconds=audio_seconds)
        if local is not None:
            meta["local_duration"] = local
        raw = dict(RESULT, meta=meta)
        with open(self.draft_path(), "w", encoding="utf-8") as f:
            json.dump(raw, f)
        return raw

    def test_fresh_draft_records_the_local_length_outside_the_fingerprint(self):   # R19
        # The probe's ADTS .aac: ffprobe estimates 2394.5 s, the VM decodes 1800.1 s.
        vm_result = dict(RESULT, meta=dict(RESULT["meta"], audio_seconds=1800.1))
        self.fake.download_text = json.dumps(vm_result, ensure_ascii=False)
        raw = self.run_draft(duration=2394.5)
        self.assertEqual(raw, recorded(vm_result, 2394.5))
        with open(self.draft_path(), encoding="utf-8") as f:
            self.assertEqual(json.load(f), raw)
        self.assertEqual(speakers.draft_id(raw), speakers.draft_id(vm_result))
        calls = len(self.fake.calls)
        self.assertEqual(self.run_draft(duration=2394.5), raw)        # the cached rerun is accepted
        self.assertEqual(len(self.fake.calls), calls)

    def test_fresh_draft_with_an_unknown_local_length_records_none(self):           # R19
        raw = self.run_draft(duration=0)
        self.assertNotIn("local_duration", raw["meta"])

    def test_cached_draft_of_another_local_length_raises_without_starting_a_vm(self):   # F1/R19
        self.write_cached(local=600.0)
        with self.assertRaises(colab.ColabError) as cm:
            self.run_draft(duration=900.0)
        msg = str(cm.exception)
        for needle in ("600", "900", "colab_draft.json"):
            self.assertIn(needle, msg)
        self.assertEqual(self.fake.calls, [])
        self.assertTrue(os.path.exists(self.draft_path()))   # never deleted automatically

    def test_cached_length_check_compares_local_lengths_only(self):                 # F1/R19
        raw = self.write_cached(local=2394.5, audio_seconds=1800.1)
        self.assertEqual(self.run_draft(duration=2394.5), raw)
        self.assertEqual(self.run_draft(duration=2396.4), raw)      # within 2 s
        self.assertEqual(self.run_draft(duration=0), raw)           # local length unknown now
        raw = self.write_cached(local=None, audio_seconds=600.0)
        self.assertEqual(self.run_draft(duration=1200.0), raw)      # never compared with audio_seconds
        self.assertEqual(self.fake.calls, [])

    def test_cached_run_still_releases_a_vm_left_in_the_record(self):
        with open(self.draft_path(), "w", encoding="utf-8") as f:
            json.dump(RESULT, f)
        self.write_record([NEW_VM])
        self.fake.server = {NEW_VM, "browser-vm"}
        self.assertEqual(self.run_draft(), RESULT)
        self.assertEqual(self.fake.server, {"browser-vm"})
        self.assertEqual(self.fake.subcommands(), [])
        self.assertEqual(self.record(), [])

    def test_missing_colab_or_token_raises_before_any_vm(self):
        self.which.return_value = None
        with self.assertRaisesRegex(colab.ColabError, "colab"):
            self.run_draft()
        self.which.return_value = FAKE_COLAB
        os.remove(self.token)
        with self.assertRaisesRegex(colab.ColabError, "HF token"):
            self.run_draft()
        self.assertEqual(self.fake.calls, [])

    def test_missing_colab_python_raises_before_any_vm(self):
        os.remove(self.colab_py)
        with self.assertRaisesRegex(colab.ColabError, "Python"):
            self.run_draft()
        self.assertEqual(self.fake.calls, [])

    def test_colab_python_defaults_to_the_one_beside_the_real_colab(self):
        os.environ.pop("COLAB_PYTHON")
        bin_dir = os.path.join(self.tmp, "venv", "bin")
        os.makedirs(bin_dir)
        real = os.path.join(bin_dir, "colab")
        open(real, "w").close()
        os.symlink(os.path.join(self.tmp, "base-python"), os.path.join(bin_dir, "python"))
        link = os.path.join(self.tmp, "colab-link")
        os.symlink(real, link)
        self.which.return_value = link
        self.assertEqual(colab._colab_python(link), os.path.join(bin_dir, "python"))

    def test_unsupported_gpu_raises_before_any_vm(self):
        with self.assertRaises(colab.ColabError):
            self.run_draft(gpu="H100")
        self.assertEqual(self.fake.calls, [])

    def test_l4_is_passed_through(self):
        self.run_draft(gpu="L4")
        self.assertEqual(self.fake.cli("new")[0][6:], ["--gpu", "L4"])


class BrokenTerminal(io.StringIO):
    """stdout after an SSH drop: every write fails with EIO once ``broken`` is set."""
    broken = False

    def write(self, s):
        if self.broken:
            raise OSError(5, "Input/output error")
        return super().write(s)


class ReentrantTerminal(io.StringIO):
    """stdout re-entered by a signal handler mid-write: BufferedWriter raises RuntimeError."""
    broken = False

    def write(self, s):
        if self.broken:
            raise RuntimeError("reentrant call inside <_io.BufferedWriter name='<stdout>'>")
        return super().write(s)


class SayTest(unittest.TestCase):
    def test_say_never_raises_whatever_stdout_does(self):                    # F4
        for error in (OSError(5, "Input/output error"), RuntimeError("reentrant call")):
            term = ReentrantTerminal()
            term.write = mock.Mock(side_effect=error)
            with redirect_stdout(term):
                colab._say("x")


class KillsTest(unittest.TestCase):
    def test_signals_after_the_first_raise_are_held(self):                   # F5
        kills = colab._Kills()
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                kills.handle(signal.SIGTERM, None)
            kills.handle(signal.SIGHUP, None)       # still unwinding the first: must not raise
            self.assertEqual(kills.pending, signal.SIGHUP)
            with self.assertRaises(SystemExit) as cm:
                with kills.hold():
                    pass
        self.assertEqual(cm.exception.code, 128 + signal.SIGHUP)


class KillSignalTest(ColabCase):
    """A kill or a hangup goes through the same release path as an error."""

    def setUp(self):
        super().setUp()
        # Without run_draft's own handlers these turn a kill into a test failure, not a dead runner.
        for sig in (signal.SIGTERM, signal.SIGHUP):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))
            signal.signal(sig, self.unconverted)

    @staticmethod
    def unconverted(signum, frame):
        raise AssertionError(f"signal {signum} reached the caller's handler during run_draft")

    def kill_during(self, sub, sig, create=False, break_terminal=False):
        def hook():
            if create:
                self.fake.server.add(NEW_VM)
            if break_terminal:
                self.out.broken = True
            os.kill(os.getpid(), sig)
        self.fake.during[sub] = hook

    def test_sigterm_during_new_still_claims_and_releases(self):
        self.kill_during("new", signal.SIGTERM, create=True)
        with self.assertRaises(SystemExit) as cm:
            self.run_draft()
        self.assertEqual(cm.exception.code, 128 + signal.SIGTERM)
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_hangup_during_exec_releases_even_though_the_terminal_is_gone(self):
        self.out = BrokenTerminal()
        self.fake.fail("stop")             # leave the release to the record + unassign path
        self.kill_during("exec", signal.SIGHUP, break_terminal=True)
        with self.assertRaises(SystemExit) as cm:
            self.run_draft()
        self.assertEqual(cm.exception.code, 128 + signal.SIGHUP)
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_second_signal_during_release_waits_until_the_vm_is_released(self):   # Important 1
        self.kill_during("exec", signal.SIGHUP)
        self.fake.during["stop"] = lambda: (os.kill(os.getpid(), signal.SIGHUP),
                                            self.fake.fail("stop"))
        with self.assertRaises(SystemExit) as cm:
            self.run_draft()
        self.assertEqual(cm.exception.code, 128 + signal.SIGHUP)
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])
        self.assertIn("正在釋放 VM，請勿中斷", self.out.getvalue())

    def test_signal_during_success_path_release_waits_then_exits(self):         # Important 1
        self.fake.during["stop"] = lambda: (os.kill(os.getpid(), signal.SIGTERM),
                                            self.fake.fail("stop"))
        with self.assertRaises(SystemExit) as cm:
            self.run_draft()
        self.assertEqual(cm.exception.code, 128 + signal.SIGTERM)
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])
        self.assertTrue(os.path.exists(self.draft_path()))

    def test_signal_during_a_release_that_fails_still_exits(self):              # Important 1
        self.fake.during["stop"] = lambda: (os.kill(os.getpid(), signal.SIGTERM),
                                            self.fake.fail("stop"), self.fake.fail("unassign"))
        with self.assertRaises(SystemExit) as cm:
            self.run_draft()
        self.assertEqual(cm.exception.code, 128 + signal.SIGTERM)
        self.assertIsInstance(cm.exception.__context__, colab.ColabError)
        self.assertEqual(self.record(), [NEW_VM])

    def test_ctrl_c_during_release_waits_then_raises_keyboard_interrupt(self):  # Important 1
        self.fake.fail("exec")
        self.fake.during["stop"] = lambda: (os.kill(os.getpid(), signal.SIGINT),
                                            self.fake.fail("stop"))
        with self.assertRaises(KeyboardInterrupt):
            self.run_draft()
        self.assertEqual(self.fake.unassigned(), [NEW_VM])
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_signal_during_the_claim_listing_waits_for_the_record(self):        # Important 1
        lists = []

        def list_hook():
            lists.append(1)
            if len(lists) == 2:                # the listing right after `new`
                os.kill(os.getpid(), signal.SIGTERM)
        self.fake.during["list"] = list_hook
        with self.assertRaises(SystemExit):
            self.run_draft()
        self.assertNotIn("upload", self.fake.subcommands())
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_signal_message_on_a_reentrant_stdout_does_not_abort_the_release(self):   # F4
        self.out = ReentrantTerminal()
        self.kill_during("stop", signal.SIGTERM, break_terminal=True)
        with self.assertRaises(SystemExit) as cm:
            self.run_draft()
        self.assertEqual(cm.exception.code, 128 + signal.SIGTERM)
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_second_signal_before_the_release_starts_is_held(self):          # F5
        real_hold = colab._Kills.hold
        armed = []

        def hold(kills):
            if armed:                           # unwinding the first signal, before holding += 1
                armed.clear()
                os.kill(os.getpid(), signal.SIGHUP)
            return real_hold(kills)

        def first_kill():
            armed.append(1)
            os.kill(os.getpid(), signal.SIGTERM)
        self.fake.during["exec"] = first_kill
        with mock.patch.object(colab._Kills, "hold", hold):
            with self.assertRaises(SystemExit):
                self.run_draft()
        self.assertEqual(armed, [])
        self.assertEqual(self.fake.subcommands()[-1], "stop")
        self.assertEqual(self.fake.server, set())
        self.assertEqual(self.record(), [])

    def test_previous_handlers_are_restored_after_return_and_after_raise(self):
        sigint = signal.getsignal(signal.SIGINT)
        self.run_draft()
        self.assertIs(signal.getsignal(signal.SIGTERM), self.unconverted)
        self.assertIs(signal.getsignal(signal.SIGHUP), self.unconverted)
        self.assertIs(signal.getsignal(signal.SIGINT), sigint)
        os.remove(self.draft_path())
        self.fake.fail("exec")
        with self.assertRaises(colab.ColabError):
            self.run_draft()
        self.assertIs(signal.getsignal(signal.SIGTERM), self.unconverted)
        self.assertIs(signal.getsignal(signal.SIGHUP), self.unconverted)
        self.assertIs(signal.getsignal(signal.SIGINT), sigint)

    def test_handlers_are_converted_only_while_run_draft_runs(self):
        seen = []
        self.fake.during["exec"] = lambda: seen.append(
            (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)))
        self.run_draft()
        term, hup = seen[0]
        self.assertIsNot(term, self.unconverted)
        self.assertIsNot(hup, self.unconverted)

    def test_ignored_hangup_stays_ignored_for_nohup_runs(self):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        seen = []
        self.fake.during["exec"] = lambda: seen.append(signal.getsignal(signal.SIGHUP))
        self.run_draft()
        self.assertEqual(seen, [signal.SIG_IGN])
        self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)

    def test_outside_the_main_thread_handlers_are_left_alone(self):
        errors, seen = [], []
        self.fake.during["exec"] = lambda: seen.append(signal.getsignal(signal.SIGTERM))

        def work():
            try:
                self.run_draft()
            except BaseException as e:      # noqa: B902 - report anything to the test thread
                errors.append(e)
        t = threading.Thread(target=work)
        t.start()
        t.join()
        self.assertEqual(errors, [])
        self.assertEqual(seen, [self.unconverted])
        self.assertEqual(self.fake.server, set())


class AssignmentsHelperTest(unittest.TestCase):
    """colab_assignments.py against a stand-in colab_cli; it never talks to Colab."""

    def load_helper(self, client):
        common = types.ModuleType("colab_cli.common")
        common.state = types.SimpleNamespace(auth_provider=None, client=client)
        pkg = types.ModuleType("colab_cli")
        pkg.common = common
        mock.patch.dict(sys.modules, {"colab_cli": pkg, "colab_cli.common": common}).start()
        self.addCleanup(mock.patch.stopall)
        spec = importlib.util.spec_from_file_location("colab_assignments_under_test",
                                                      pkg_path("colab_assignments.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, common.state

    def test_list_prints_sorted_endpoints_as_json(self):
        client = mock.Mock()
        client.list_assignments.return_value = [types.SimpleNamespace(endpoint="b"),
                                                types.SimpleNamespace(endpoint="a")]
        helper, state = self.load_helper(client)
        out = io.StringIO()
        with redirect_stdout(out):
            helper.main(["list"])
        self.assertEqual(json.loads(out.getvalue()), ["a", "b"])
        self.assertEqual(state.auth_provider, "oauth2")

    def test_unassign_tries_every_endpoint_and_exits_nonzero_on_any_failure(self):
        client = mock.Mock()
        client.unassign.side_effect = [RuntimeError("409"), None]
        helper, _ = self.load_helper(client)
        with redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                helper.main(["unassign", "x", "y"])
        self.assertNotIn(cm.exception.code, (0, None))
        self.assertEqual([c.args for c in client.unassign.call_args_list], [("x",), ("y",)])

    def test_unknown_command_exits_nonzero(self):
        helper, _ = self.load_helper(mock.Mock())
        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                helper.main(["unassign"])
        self.assertNotIn(cm.exception.code, (0, None))


class VmScriptsTest(unittest.TestCase):
    def test_vm_job_and_helper_are_valid_python(self):
        for name in ("colab_job.py", "colab_assignments.py"):
            with open(pkg_path(name), encoding="utf-8") as f:
                ast.parse(f.read())

    def test_vm_job_uses_the_agreed_generate_kwargs_and_paths(self):
        with open(pkg_path("colab_job.py"), encoding="utf-8") as f:
            src = f.read()
        for needle in ('"condition_on_prev_tokens": True', '"compression_ratio_threshold": 2.4',
                       '"logprob_threshold": -1.0', '"no_speech_threshold": 0.6',
                       '"temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)', '"all-segments"',
                       "/content/hf_token", "/content/prompt.txt", "/content/out",
                       "MediaTek-Research/Breeze-ASR-25",
                       "pyannote/speaker-diarization-community-1", colab.JOB_DONE):
            self.assertIn(needle, src)
        self.assertTrue(re.search(r"get_prompt_ids\(.*\)\)\s*>\s*PROMPT_MAX_TOKENS", src))


if __name__ == "__main__":
    unittest.main()
