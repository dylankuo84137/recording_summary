"""Colab draft: Breeze-ASR-25 + pyannote over the whole recording on a Colab GPU VM.

``run_draft`` starts a VM, uploads the audio, HF token and Whisper prompt, runs
``colab_job.py`` there, downloads the raw result and caches it as ``work_dir/colab_draft.json``;
once that file exists no VM is started again.

VM safety. A VM left running burns the owner's paid compute units, and releasing a VM the
owner started in the browser destroys their work, so only VMs this module can show it started
are ever released:

* Claim: the account's VMs are listed right before and right after ``colab new``; whatever
  appeared in those few seconds is ours, even when ``new`` failed after the server had already
  assigned the VM. The claim goes straight into an ownership record (atomic replace) because
  that record is the only thing that survives a crash or a kill.
* Release: on every way out, ``colab stop`` runs, then each recorded VM that is still listed is
  unassigned and dropped from the record. A run that was killed leaves its VM in the record and
  the next run releases it before doing anything else.
* One run at a time: an exclusive ``flock`` keeps two runs from claiming each other's VMs.
* Kills: while ``run_draft`` runs (main thread only), SIGTERM and SIGHUP raise ``SystemExit``,
  so a kill, a Bash timeout or an SSH drop goes through the same claim and release code as an
  error. Only SIGKILL skips it; the record then carries the VM to the next run, except during
  the seconds of ``colab new`` itself, before the claim is written.

Listing and unassigning go through ``colab_assignments.py`` under the colab CLI's own Python:
the CLI has no command that prints bare endpoints, and ``colab sessions`` reports an auth
failure as "no VMs". All state (the CLI's session file, the record, the lock) lives on local
disk; the CLI's file lock fails on NFS, which once left a VM running with no local record.
"""

import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from datetime import datetime

DRAFT_FILE = "colab_draft.json"
GPUS = ("T4", "L4", "A100")
PYANNOTE = "pyannote.audio>=4.1,<5"
SESSIONS_FILE = "colab-sessions.json"
OWNED_FILE = "colab-owned.json"
LOCK_FILE = "colab.lock"
REMOTE_AUDIO = "/content/in"            # + the local file's extension
REMOTE_TOKEN = "/content/hf_token"
REMOTE_PROMPT = "/content/prompt.txt"
REMOTE_RESULT = "/content/out/result.json"
JOB_DONE = "[job] DONE"                 # colab_job.py's last line; `colab exec` exits 0 either way
CLAIM_RETRY_SEC = 5
ERROR_TAIL = 300

_HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(_HERE, "colab_job.py")
HELPER = os.path.join(_HERE, "colab_assignments.py")

# Local wall-clock limits, so a hung CLI call cannot keep a VM alive indefinitely.
HELPER_TIMEOUT = 180
STEP_TIMEOUT = {"new": 900, "upload": 3600, "install": 1800, "download": 900, "stop": 300}
EXEC_GRACE = 600                        # on top of exec's own --timeout

_CLI_NOISE = ("[colab] A new version of Colab CLI", "[colab] Run 'colab update'",
              "[colab] To silence this check")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
KILL_SIGNALS = (signal.SIGTERM, signal.SIGHUP)


class ColabError(Exception):
    """Any reason the Colab step could not deliver a draft."""


def _say(line):
    """Progress line. After an SSH drop the terminal is gone; that must not abort the cleanup."""
    try:
        print(line, flush=True)
    except OSError:
        pass


def _exit_on_signal(signum, frame):
    _say(f"  ⚠ 收到 {signal.Signals(signum).name}，先釋放 Colab VM 再結束")
    raise SystemExit(128 + signum)


@contextlib.contextmanager
def _kills_raise():
    """Turn SIGTERM/SIGHUP into SystemExit so the VM is released on the way out."""
    if threading.current_thread() is not threading.main_thread():
        yield                          # signal handlers can only be set from the main thread
        return
    previous = {}
    try:
        for sig in KILL_SIGNALS:
            old = signal.getsignal(sig)
            if old == signal.SIG_IGN:  # e.g. nohup: the owner asked this run to survive it
                continue
            previous[sig] = old
            signal.signal(sig, _exit_on_signal)
        yield
    finally:
        for sig, old in previous.items():
            signal.signal(sig, signal.SIG_DFL if old is None else old)


def exec_timeout(duration):
    """Seconds ``colab exec`` may run: 15 minutes of model loading plus 0.6 x the audio."""
    return int(900 + 0.6 * duration)


def _state_dir():
    return (os.environ.get("RECORDING_SUMMARY_STATE")
            or os.path.join(os.path.expanduser("~"), ".local", "state", "recording_summary"))


def _token_file():
    return (os.environ.get("HF_TOKEN_FILE")
            or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "token"))


def _colab_python(colab_bin):
    # The python beside the real colab script is a venv symlink to a base interpreter that
    # lacks colab_cli, so it must not be resolved itself.
    return (os.environ.get("COLAB_PYTHON")
            or os.path.join(os.path.dirname(os.path.realpath(colab_bin)), "python"))


def _colab_paths():
    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise ColabError("找不到 colab 指令（請先安裝並登入 Colab CLI）")
    py = _colab_python(colab_bin)
    if not os.path.exists(py):
        raise ColabError(f"找不到 Colab CLI 的 Python（{py}）")
    return colab_bin, py


def _tail(r):
    err = "\n".join(line for line in (r.stderr or "").splitlines()
                    if line.strip() and not line.startswith(_CLI_NOISE))
    # The CLI prints its own failure reasons on stdout; stderr is mostly the update notice.
    return _ANSI.sub("", err or (r.stdout or "").strip())[-ERROR_TAIL:]


def _run(cmd, timeout=None, what=None):
    """Run one command; only a non-zero exit (not stderr chatter) counts as failure."""
    what = what or os.path.basename(cmd[0])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ColabError(f"{what} 超過 {timeout} 秒沒有結束") from None
    except OSError as e:
        raise ColabError(f"無法執行 {what}：{e}") from None
    if r.returncode != 0:
        raise ColabError(f"{what} 失敗（exit {r.returncode}）：{_tail(r)}")
    return r


def _load_owned(path):
    if not os.path.exists(path):
        return set()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise ColabError(f"VM 紀錄檔 {path} 讀不了（{e}）；請用 colab sessions 檢查後再刪掉它") from None
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ColabError(f"VM 紀錄檔 {path} 格式不對；請用 colab sessions 檢查後再刪掉它")
    return set(data)


def _save_owned(path, endpoints):
    # Atomic: a torn record after a crash would hide a VM that is still running.
    part = path + ".part"
    try:
        with open(part, "w", encoding="utf-8") as f:
            json.dump(sorted(endpoints), f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
    except OSError as e:
        raise ColabError(f"寫不進 VM 紀錄檔 {path}：{e}") from None


@contextlib.contextmanager
def _exclusive(state):
    path = os.path.join(state, LOCK_FILE)
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as e:
        raise ColabError(f"無法開啟鎖檔 {path}：{e}") from None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ColabError("另一個 --speakers 正在使用 Colab") from None
        except OSError as e:
            raise ColabError(f"無法鎖定 {path}：{e}") from None
        yield
    finally:
        os.close(fd)        # closing the descriptor releases the lock


def _read_draft(path):
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError) as e:
        raise ColabError(f"Colab 結果 {os.path.basename(path)} 讀不了：{e}") from None
    if not (isinstance(raw, dict) and isinstance(raw.get("segments"), list)
            and isinstance(raw.get("turns"), list)):
        raise ColabError(f"Colab 結果 {os.path.basename(path)} 缺 segments 或 turns")
    return raw


class _Colab:
    """One locked Colab session: CLI calls, the ownership record, claim and release."""

    def __init__(self, colab_bin, py, state):
        self.colab_bin, self.py, self.state = colab_bin, py, state
        self.config = os.path.join(state, SESSIONS_FILE)
        self.record = os.path.join(state, OWNED_FILE)
        self.owned = set()          # VMs this run claimed (mirrored in the record)
        self.claimed = False        # True once the record is known to cover what `new` started

    def cli(self, sub, name, *args, timeout):
        return _run([self.colab_bin, "--config", self.config, sub, "-s", name, *args], timeout,
                    what=f"colab {sub}")

    def listed(self):
        r = _run([self.py, "-I", HELPER, "list"], HELPER_TIMEOUT, what="VM 清單")
        try:
            endpoints = json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            endpoints = None
        if not isinstance(endpoints, list) or not all(isinstance(e, str) for e in endpoints):
            raise ColabError(f"看不懂 VM 清單：{r.stdout.strip()[-ERROR_TAIL:]}")
        return set(endpoints)

    def unassign(self, endpoints):
        _run([self.py, "-I", HELPER, "unassign", *sorted(endpoints)], HELPER_TIMEOUT,
             what="unassign")

    def release_leftovers(self):
        """Release VMs an earlier, interrupted run recorded; raise if any cannot be released."""
        left = _load_owned(self.record)
        if not left:
            return
        still = left & self.listed()
        if still:
            _say(f"  Colab: 釋放上次中斷留下的 VM（{', '.join(sorted(still))}）")
            self.unassign(still)
        _save_owned(self.record, set())

    def draft(self, audio_path, draft_path, token, prompt, gpu, duration):
        name = "rs-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        before = self.listed()          # nothing started yet: a failure here simply aborts
        _say(f"  Colab: 開 {gpu} VM {name}")
        try:
            self.start(name, gpu, before)
            raw = self.job(name, audio_path, draft_path, token, prompt, duration)
        except BaseException:
            self.finish(name, failing=True)
            raise
        self.finish(name, failing=False)
        return raw

    def start(self, name, gpu, before):
        new_ok = False
        try:
            self.cli("new", name, "--gpu", gpu, timeout=STEP_TIMEOUT["new"])
            new_ok = True
        finally:
            # Also on failure or Ctrl-C: the server may have assigned the VM anyway.
            self.claim(before, new_ok)
        if not self.claimed:
            raise ColabError("VM 開了，但無法確認是哪一台，為了安全先關掉")

    def claim(self, before, new_ok):
        """Record every VM that appeared during ``new``. Never raises; sets ``self.claimed``."""
        after, error = None, None
        for attempt in range(2):
            try:
                after = self.listed()
            except ColabError as e:
                after, error = None, e
            if after is not None and (after - before or not new_ok):
                break
            if attempt == 0:
                time.sleep(CLAIM_RETRY_SEC)
        if after is None:
            _say(f"  ⚠ Colab: 列不出 VM 清單（{error}）")
            return
        self.owned |= after - before      # finish() releases these even if the save fails
        try:
            _save_owned(self.record, self.owned)
        except ColabError as e:
            _say(f"  ⚠ Colab: {e}")
            return
        self.claimed = bool(after - before) or not new_ok

    def job(self, name, audio_path, draft_path, token, prompt, duration):
        _say("  Colab: 上傳音檔")
        ext = os.path.splitext(audio_path)[1] or ".audio"
        self.cli("upload", name, os.path.abspath(audio_path), REMOTE_AUDIO + ext,
                 timeout=STEP_TIMEOUT["upload"])
        self.cli("upload", name, token, REMOTE_TOKEN, timeout=STEP_TIMEOUT["upload"])
        if prompt.strip():
            fd, path = tempfile.mkstemp(prefix="colab-prompt-", suffix=".txt", dir=self.state)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(prompt)
                self.cli("upload", name, path, REMOTE_PROMPT, timeout=STEP_TIMEOUT["upload"])
            finally:
                os.remove(path)

        _say("  Colab: 安裝 pyannote")
        self.cli("install", name, PYANNOTE, timeout=STEP_TIMEOUT["install"])

        limit = exec_timeout(duration)
        _say(f"  Colab: 執行分人作業（timeout {limit}s）")
        r = self.cli("exec", name, "--timeout", str(limit), "-f", JOB, timeout=limit + EXEC_GRACE)
        if JOB_DONE not in (r.stdout or "") + (r.stderr or ""):
            # An exception on the VM is only kernel output; `colab exec` still exits 0.
            raise ColabError(f"VM 上的分人作業沒有完成：{_tail(r)}")

        _say("  Colab: 下載結果")
        part = draft_path + ".part"
        try:
            self.cli("download", name, REMOTE_RESULT, part, timeout=STEP_TIMEOUT["download"])
            raw = _read_draft(part)
            os.replace(part, draft_path)
        finally:
            if os.path.exists(part):
                os.remove(part)
        return raw

    def finish(self, name, failing):
        """Stop the session and unassign every recorded VM still listed.

        If that cannot be confirmed, the VMs stay in the record for the next run. The error is
        raised only when nothing else is already propagating, so it never masks the cause.
        """
        try:
            self.cli("stop", name, timeout=STEP_TIMEOUT["stop"])
        except ColabError as e:
            _say(f"  ⚠ Colab: colab stop 失敗（{e}），改用 unassign 釋放")
        held = sorted(self.owned)
        try:
            if self.owned:
                still = self.owned & self.listed()
                if still:
                    self.unassign(still)
                self.owned = set()
                _save_owned(self.record, self.owned)
        except ColabError as e:
            _say(f"  ⚠ Colab: 無法確認 VM 已釋放（{e}）。紀錄留在 {self.record}，下次執行會再釋放；"
                 "也請用 colab sessions 檢查。")
            if not failing:
                raise ColabError(f"無法確認 VM 已釋放：{e}") from None
            return
        if not self.claimed:
            _say("  ⚠ Colab: 無法確認這次開的 VM 都已釋放，請用 colab sessions 檢查。")
        elif held:
            _say(f"  Colab: 已釋放 VM（{', '.join(held)}）")


def _release_leftovers_only():
    """For a cached run: still release VMs an earlier run recorded but could not release."""
    state = _state_dir()
    try:
        if not _load_owned(os.path.join(state, OWNED_FILE)):
            return
        colab_bin, py = _colab_paths()
        with _exclusive(state):
            _Colab(colab_bin, py, state).release_leftovers()
    except ColabError as e:
        _say(f"  ⚠ Colab: 上次留下的 VM 沒能釋放（{e}），請用 colab sessions 檢查。")


def run_draft(audio_path, work_dir, prompt, gpu="T4", duration=0.0):
    """Return the raw Colab result ``{"meta", "segments", "turns"}`` for the whole recording.

    Cached as ``work_dir/colab_draft.json``. Raises ``ColabError`` (reason in Chinese) when the
    draft cannot be produced, and ``SystemExit`` on SIGTERM/SIGHUP; the VM this call started is
    released on every way out except SIGKILL.
    """
    with _kills_raise():
        return _run_draft(audio_path, work_dir, prompt, gpu, duration)


def _run_draft(audio_path, work_dir, prompt, gpu, duration):
    draft_path = os.path.join(work_dir, DRAFT_FILE)
    if os.path.exists(draft_path):
        raw = _read_draft(draft_path)
        _release_leftovers_only()
        return raw

    if gpu not in GPUS:     # the CLI silently turns an unknown GPU name into an A100
        raise ColabError(f"不支援的 GPU {gpu}（可用 {'、'.join(GPUS)}）")
    if not os.path.isfile(audio_path):
        raise ColabError(f"找不到音檔 {audio_path}")
    colab_bin, py = _colab_paths()
    token = _token_file()
    if not os.path.isfile(token):
        raise ColabError(f"沒有 HF token（{token}）")
    with open(token, encoding="utf-8") as f:
        if not f.read().strip():
            raise ColabError(f"HF token 檔是空的（{token}）")

    state = _state_dir()
    try:
        os.makedirs(state, exist_ok=True)
    except OSError as e:
        raise ColabError(f"無法建立 Colab 狀態資料夾 {state}：{e}") from None
    with _exclusive(state):
        session = _Colab(colab_bin, py, state)
        session.release_leftovers()
        return session.draft(audio_path, draft_path, token, prompt, gpu, duration)
