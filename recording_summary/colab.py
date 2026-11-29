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
  unassigned and dropped from the record (tried up to three times, so one transient error does
  not leave the VM running). A run that was killed leaves its VM in the record and the next run
  releases it before doing anything else.
* One run at a time: an exclusive ``flock`` keeps two runs from claiming each other's VMs.
* Kills: while ``run_draft`` runs (main thread only), SIGTERM and SIGHUP raise ``SystemExit``
  and SIGINT ``KeyboardInterrupt``, so a kill, a Bash timeout, an SSH drop or Ctrl-C goes
  through the same claim and release code as an error. While the claim or the release itself
  is running, and once one signal has already been raised, these signals are held and acted on
  once the claim or release is done, so a second Ctrl-C or the extra SIGHUP bash sends on exit
  cannot abandon a half-done release; CLI children run in their own session, so terminal
  signals never kill them mid-release. Only SIGKILL skips all this: the record then carries the
  VM to the next run, except during the seconds of ``colab new`` itself, before the claim is
  written.

Listing and unassigning go through ``colab_assignments.py`` under the colab CLI's own Python:
the CLI has no command that prints bare endpoints, and ``colab sessions`` reports an auth
failure as "no VMs". All state (the CLI's session file, the record, the lock) lives on local
disk; the CLI's file lock fails on NFS, which once left a VM running with no local record.
"""

import contextlib
import fcntl
import json
import math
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
INSTALL_DONE = "Installation Complete"  # `colab install` also exits 0 when pip fails on the VM
CLAIM_RETRY_SEC = 5
RELEASE_RETRY_SEC = (5, 15)             # pauses before the 2nd and 3rd release check
LENGTH_TOLERANCE_SEC = 2                # cached draft vs this audio: beyond this the draft is stale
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
KILL_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


class ColabError(Exception):
    """Any reason the Colab step could not deliver a draft."""


class _Timeout(ColabError):
    """A command overran its local limit and was killed mid-way."""


def _say(line):
    """Progress line that never raises.

    After an SSH drop the terminal is gone (OSError), and a signal handler that prints while
    the main code is mid-write re-enters the buffered writer (RuntimeError); neither may
    abort the cleanup.
    """
    try:
        print(line, flush=True)
    except Exception:
        pass


def _exception_for(signum):
    return KeyboardInterrupt() if signum == signal.SIGINT else SystemExit(128 + signum)


class _Kills:
    """SIGTERM, SIGHUP and SIGINT during one ``run_draft`` call.

    The first one raises at once, so the claim and release code runs on the way out. Inside
    ``hold()`` (the claim and the release) they are only noted and raised when the block ends.
    Once one has been raised, later ones are noted the same way even outside ``hold()``: the
    first exception is already driving the claim and release, and a second raise in the gap
    before the next ``hold()`` would skip them.
    """

    def __init__(self):
        self.holding = 0
        self.pending = None
        self.fired = False

    def handle(self, signum, frame):
        name = signal.Signals(signum).name
        if self.holding or self.fired:
            if self.pending is None:
                self.pending = signum
            _say(f"  Colab: 收到 {name}，正在釋放 VM，請勿中斷…")
            return
        _say(f"  ⚠ 收到 {name}，先釋放 Colab VM 再結束")
        self.fired = True
        raise _exception_for(signum)

    @contextlib.contextmanager
    def hold(self):
        self.holding += 1
        try:
            yield
        finally:
            self.holding -= 1
            if not self.holding and self.pending is not None:
                signum, self.pending = self.pending, None
                self.fired = True
                raise _exception_for(signum)

    @contextlib.contextmanager
    def installed(self):
        """Route the signals to ``handle`` for the duration; restore the old handlers after."""
        if threading.current_thread() is not threading.main_thread():
            yield                          # handlers can only be set from the main thread
            return
        previous = {}
        try:
            for sig in KILL_SIGNALS:
                old = signal.getsignal(sig)
                if old == signal.SIG_IGN:  # e.g. nohup: the owner asked this run to survive it
                    continue
                previous[sig] = old
                signal.signal(sig, self.handle)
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


def _has_line(text, marker):
    return any(line.startswith(marker) for line in (text or "").splitlines())


def _run(cmd, timeout=None, what=None):
    """Run one command; only a non-zero exit (not stderr chatter) counts as failure.

    The child gets its own session, so Ctrl-C or a terminal hangup reaches only this process,
    which decides what to do (and never loses a cleanup call to a signal meant for it).
    """
    what = what or os.path.basename(cmd[0])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", stdin=subprocess.DEVNULL, timeout=timeout,
                           start_new_session=True)
    except subprocess.TimeoutExpired:
        raise _Timeout(f"{what} 超過 {timeout} 秒沒有結束") from None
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


class _Busy(ColabError):
    """Another run holds the lock."""


def _temp_prompt(directory, text):
    path = None
    try:
        fd, path = tempfile.mkstemp(prefix="colab-prompt-", suffix=".txt", dir=directory)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        return path
    except OSError as e:
        if path:
            with contextlib.suppress(OSError):
                os.remove(path)
        raise ColabError(f"寫不出 Whisper 提示暫存檔：{e}") from None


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
            raise _Busy("另一個 --speakers 正在使用 Colab") from None
        except OSError as e:
            raise ColabError(f"無法鎖定 {path}：{e}") from None
        yield
    finally:
        os.close(fd)        # closing the descriptor releases the lock


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _read_draft(path):
    """Load and validate a Colab result, so a malformed item is a ColabError, not a crash later."""
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError) as e:
        raise ColabError(f"Colab 結果 {name} 讀不了：{e}") from None
    if not (isinstance(raw, dict) and isinstance(raw.get("segments"), list)
            and isinstance(raw.get("turns"), list)):
        raise ColabError(f"Colab 結果 {name} 缺 segments 或 turns")
    for key, label in (("segments", "text"), ("turns", "speaker")):
        for i, item in enumerate(raw[key]):
            if not (isinstance(item, dict) and _number(item.get("start")) and _number(item.get("end"))
                    and isinstance(item.get(label), str)):
                raise ColabError(f"Colab 結果 {name} 的 {key}[{i}] 格式不對：{str(item)[:ERROR_TAIL]}")
    return raw


class _Colab:
    """One locked Colab session: CLI calls, the ownership record, claim and release."""

    def __init__(self, colab_bin, py, state, kills=None):
        self.colab_bin, self.py, self.state = colab_bin, py, state
        self.kills = kills or _Kills()
        self.config = os.path.join(state, SESSIONS_FILE)
        self.record = os.path.join(state, OWNED_FILE)
        self.owned = set()          # VMs this run claimed (mirrored in the record)
        self.claimed = False        # True once the record is known to cover what `new` started
        self.claim_problem = ""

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
        ok = False
        try:
            self.start(name, gpu, before)
            raw = self.job(name, audio_path, draft_path, token, prompt, duration)
            ok = True
        finally:
            with self.kills.hold():
                self.finish(name, failing=not ok)
        return raw

    def start(self, name, gpu, before):
        outcome = "interrupted"
        try:
            self.cli("new", name, "--gpu", gpu, timeout=STEP_TIMEOUT["new"])
            outcome = "ok"
        except _Timeout:
            raise                          # killed mid-way: still "interrupted"
        except ColabError:
            outcome = "failed"
            raise
        finally:
            # Also on failure or a kill: the server may have assigned the VM anyway.
            with self.kills.hold():
                self.claim(before, outcome)
        if not self.claimed:
            raise ColabError(f"{self.claim_problem}；為了安全先關掉這次開的 VM")

    def claim(self, before, outcome):
        """Record every VM that appeared during ``new``; sets ``claimed`` / ``claim_problem``.

        ``outcome`` is "ok", "failed" (non-zero exit) or "interrupted" (a kill or a timeout,
        whose assignment may still be landing). Whatever the outcome, a listing that shows
        nothing new is repeated once after 5 s: a ``new`` that failed after the CLI's own
        retries ran out can still have its assignment land late. Listing and record failures
        are reported, not raised, so the release that follows still runs.
        """
        expect_vm = outcome != "failed"
        after, error = None, None
        for attempt in range(2):
            try:
                after = self.listed()
            except ColabError as e:
                after, error = None, e
            if after is not None and after - before:
                break
            if attempt == 0:
                time.sleep(CLAIM_RETRY_SEC)
        if after is None:
            self.claim_problem = f"列不出 VM 清單（{error}）"
            _say(f"  ⚠ Colab: {self.claim_problem}")
            return
        self.owned |= after - before      # finish() releases these even if the save fails
        try:
            _save_owned(self.record, self.owned)
        except ColabError as e:
            self.claim_problem = str(e)
            _say(f"  ⚠ Colab: {e}")
            return
        if after - before or not expect_vm:
            self.claimed = True
        else:
            self.claim_problem = "VM 清單裡找不到這次開的 VM"

    def release_owned(self):
        """Unassign every owned VM still listed and empty the record; None once confirmed.

        Tried up to three times (5 s, then 15 s apart): one transient listing or unassign error
        would otherwise send a good run into the fallback and leave its VM to the next run.
        """
        error = None
        for pause in (0,) + RELEASE_RETRY_SEC:
            if pause:
                _say(f"  Colab: {pause} 秒後再確認一次 VM 是否已釋放（{error}）")
                time.sleep(pause)
            try:
                if self.owned:
                    still = self.owned & self.listed()
                    if still:
                        self.unassign(still)
                    _save_owned(self.record, set())
                    self.owned = set()
                return None
            except ColabError as e:
                error = e
        return error

    def job(self, name, audio_path, draft_path, token, prompt, duration):
        _say("  Colab: 上傳音檔")
        ext = os.path.splitext(audio_path)[1] or ".audio"
        self.cli("upload", name, os.path.abspath(audio_path), REMOTE_AUDIO + ext,
                 timeout=STEP_TIMEOUT["upload"])
        self.cli("upload", name, token, REMOTE_TOKEN, timeout=STEP_TIMEOUT["upload"])
        if prompt.strip():
            path = _temp_prompt(self.state, prompt)
            try:
                self.cli("upload", name, path, REMOTE_PROMPT, timeout=STEP_TIMEOUT["upload"])
            finally:
                with contextlib.suppress(OSError):
                    os.remove(path)

        _say("  Colab: 安裝 pyannote")
        r = self.cli("install", name, PYANNOTE, timeout=STEP_TIMEOUT["install"])
        if not _has_line(r.stdout, INSTALL_DONE):
            raise ColabError(f"VM 上安裝 pyannote 失敗：{_tail(r)}")

        limit = exec_timeout(duration)
        _say(f"  Colab: 執行分人作業（timeout {limit}s）")
        r = self.cli("exec", name, "--timeout", str(limit), "-f", JOB, timeout=limit + EXEC_GRACE)
        if not _has_line(r.stdout, JOB_DONE):
            # An exception on the VM is only kernel output; `colab exec` still exits 0. The
            # marker must start a stdout line: a traceback on stderr can quote the print call.
            raise ColabError(f"VM 上的分人作業沒有完成：{_tail(r)}")

        _say("  Colab: 下載結果")
        part = draft_path + ".part"
        try:
            self.cli("download", name, REMOTE_RESULT, part, timeout=STEP_TIMEOUT["download"])
            raw = _read_draft(part)
            if duration > 0:
                _record_local_length(raw, part, duration)
            try:
                os.replace(part, draft_path)
            except OSError as e:
                raise ColabError(f"存不了 {DRAFT_FILE}：{e}") from None
        finally:
            with contextlib.suppress(OSError):
                os.remove(part)
        return raw

    def finish(self, name, failing):
        """Stop the session and unassign every recorded VM still listed.

        If that cannot be confirmed, the VMs stay in the record for the next run. The error is
        raised only when nothing else is already propagating, so it never masks the cause.
        """
        _say("  Colab: 正在釋放 VM，請勿中斷…")
        try:
            self.cli("stop", name, timeout=STEP_TIMEOUT["stop"])
        except ColabError as e:
            _say(f"  ⚠ Colab: {e}；改用 unassign 釋放")
        held = sorted(self.owned)
        error = self.release_owned()
        if error is not None:
            _say(f"  ⚠ Colab: 無法確認 VM 已釋放（{error}）。紀錄留在 {self.record}，下次執行會再釋放；"
                 "也請用 colab sessions 檢查。")
            if not failing:
                raise ColabError(f"無法確認 VM 已釋放：{error}") from None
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
    except _Busy:
        _say("  Colab: 另一個 --speakers 正在使用 Colab，紀錄裡的 VM 由它負責釋放")
    except ColabError as e:
        _say(f"  ⚠ Colab: 上次留下的 VM 沒能釋放（{e}），請用 colab sessions 檢查。")


def run_draft(audio_path, work_dir, prompt, gpu="T4", duration=0.0):
    """Return the raw Colab result ``{"meta", "segments", "turns"}`` for the whole recording.

    Cached as ``work_dir/colab_draft.json`` with ``duration`` (the local length) recorded as
    ``meta.local_duration``; a cached draft whose recorded length differs from ``duration`` by
    more than 2 s is stale and raises ``ColabError`` without starting a VM.
    Raises ``ColabError`` (reason in Chinese) when the draft cannot be produced, ``SystemExit``
    on SIGTERM/SIGHUP and ``KeyboardInterrupt`` on SIGINT; the VM this call started is released
    on every way out except SIGKILL.
    """
    kills = _Kills()
    with kills.installed():
        return _run_draft(audio_path, work_dir, prompt, gpu, duration, kills)


def _record_local_length(raw, path, duration):
    """Store the local length the draft was made for as ``meta.local_duration`` and rewrite ``path``.

    A cached rerun compares it with the same local measurement, never with the VM's decoded
    ``audio_seconds``: ffprobe only estimates the length of some .aac / .mp3 files (minutes
    off). ``speakers.draft_id`` hashes segments and turns only, so this does not change it.
    """
    meta = raw.get("meta")
    if not isinstance(meta, dict):
        meta = raw["meta"] = {}
    meta["local_duration"] = round(float(duration), 2)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=1)
    except OSError as e:
        raise ColabError(f"存不了 {DRAFT_FILE}：{e}") from None


def _check_length(raw, duration):
    """A cached draft made for audio more than 2 s longer or shorter than this one is stale.

    Like with like: ``duration`` against the local length recorded at download time. A draft
    without that record is not checked. Never redone automatically: a metadata quirk must not
    cost a VM run.
    """
    meta = raw.get("meta")
    cached = meta.get("local_duration") if isinstance(meta, dict) else None
    if not (duration > 0 and _number(cached)):
        return
    if abs(cached - duration) > LENGTH_TOLERANCE_SEC:
        raise ColabError(f"{DRAFT_FILE} 是 {cached:.1f} 秒音檔的結果，這次的音檔是 {duration:.1f} 秒；"
                         f"若音檔換過，請刪掉 {DRAFT_FILE} 後重跑")


def _run_draft(audio_path, work_dir, prompt, gpu, duration, kills):
    draft_path = os.path.join(work_dir, DRAFT_FILE)
    if os.path.exists(draft_path):
        raw = _read_draft(draft_path)
        _release_leftovers_only()
        _check_length(raw, duration)
        return raw

    if gpu not in GPUS:     # the CLI silently turns an unknown GPU name into an A100
        raise ColabError(f"不支援的 GPU {gpu}（可用 {'、'.join(GPUS)}）")
    if not os.path.isfile(audio_path):
        raise ColabError(f"找不到音檔 {audio_path}")
    colab_bin, py = _colab_paths()
    token = _token_file()
    if not os.path.isfile(token):
        raise ColabError(f"沒有 HF token（{token}）")
    try:
        with open(token, encoding="utf-8") as f:
            token_text = f.read().strip()
    except (OSError, ValueError) as e:
        raise ColabError(f"讀不了 HF token（{token}）：{e}") from None
    if not token_text:
        raise ColabError(f"HF token 檔是空的（{token}）")

    state = _state_dir()
    try:
        os.makedirs(state, exist_ok=True)
    except OSError as e:
        raise ColabError(f"無法建立 Colab 狀態資料夾 {state}：{e}") from None
    with _exclusive(state):
        session = _Colab(colab_bin, py, state, kills)
        session.release_leftovers()
        return session.draft(audio_path, draft_path, token, prompt, gpu, duration)
