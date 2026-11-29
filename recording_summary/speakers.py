"""Speaker mode: draft lines from a Colab result, chunk splitting, correction parsing, transcript text.

Pure logic only. The Colab VM returns whole-recording ``segments`` (Breeze-ASR text) and
``turns`` (pyannote speaker turns); this module merges them into ``Line`` objects, hands
chunk-sized drafts to agy for correction, and renders the named transcript.
"""

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, replace

GAP_SECONDS = 1.5          # a longer silence starts a new transcript line
MAX_LINE_CHARS = 80        # merged same-speaker text is cut before it exceeds this
PROMPT_MAX_CHARS = 120     # Whisper prompt budget
SENTENCE_END = "，。！？、；：…"
TAB = r"(?:\t|<[Tt][Aa][Bb]>|\\t)"   # a tab, or the prompts' <TAB> notation / a literal \t echoed back
TAB_RE = re.compile(TAB)
CORRECTION_RE = re.compile(rf"^L(\d+)\s*(?:{TAB}|[|｜:：])?\s*(.*)$")
ECHO_TIME_RE = re.compile(rf"^\[\d{{1,2}}:\d{{2}}:\d{{2}}\](?:{TAB}| )*")          # draft column agy sometimes echoes back
ECHO_SPEAKER_RE = re.compile(rf"^說話者[A-Za-z0-9]+(?:(?:{TAB}| )+|\s*[：:]\s*|$)")  # ... and the speaker column
# A row that belongs to another line although CORRECTION_RE cannot read its id: a malformed id
# (fullwidth Ｌ, lowercase l) or a draft row echoed without its id. Never glued onto a line.
ID_LIKE_RE = re.compile(rf"^(?:[Ｌl]\d+|\[\d{{1,2}}:\d{{2}}:\d{{2}}\](?:{TAB}| )*說話者[A-Za-z0-9]+)")
TSV_HEADER = ["代號", "建議名字", "依據", "代表發言", "確認名字"]
SAMPLE_COUNT = 3           # representative lines shown per speaker in speakers.tsv
SAMPLE_CHARS = 40
PROPOSAL_LETTER_RE = re.compile(r"^(?:說話者)?([A-Za-z]|\d+)$")
CELL_BREAKS_RE = re.compile("[\t\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")   # tab + everything str.splitlines splits on


@dataclass
class Line:
    id: str
    start: float
    end: float
    speaker: str          # letter label such as "B"
    text: str
    corrected: bool = False


def draft_id(raw: dict) -> str:
    """Fingerprint of a Colab draft: 16 hex chars of the sha1 of its segments and turns.

    Correction caches and speakers.tsv record it, so a redone draft (pyannote may number the
    voices differently) never inherits text or names that were tied to another draft's letters.
    """
    canon = json.dumps({"segments": raw["segments"], "turns": raw["turns"]},
                       sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()[:16]


def hms(sec: float) -> str:
    """Format seconds as HH:MM:SS (fractions truncated)."""
    sec = int(max(sec, 0))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _letter(index: int) -> str:
    """Label for the index-th (0-based) distinct speaker: A-Z, then 27, 28, ..."""
    return chr(ord("A") + index) if index < 26 else str(index + 1)


def _raw_speaker(start: float, end: float, turns: list[dict]) -> str | None:
    """Raw label with the most overlap; else the nearest turn's label; None without turns."""
    overlap: dict[str, float] = {}
    for t in turns:
        secs = min(end, t["end"]) - max(start, t["start"])
        if secs > 0:
            overlap[t["speaker"]] = overlap.get(t["speaker"], 0.0) + secs
    if overlap:
        return max(overlap, key=overlap.get)   # ties: first label seen
    if not turns:
        return None
    return min(turns, key=lambda t: max(t["start"] - end, start - t["end"], 0.0))["speaker"]


def build_lines(raw: dict) -> list[Line]:
    """Merge Colab segments and speaker turns into draft lines with letter labels."""
    turns = raw.get("turns") or []
    letters: dict[str, str] = {}
    lines: list[Line] = []
    for seg in raw.get("segments") or []:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        label = _raw_speaker(seg["start"], seg["end"], turns)
        if label is None:
            label = ""        # no diarization at all: a single anonymous speaker
        if label not in letters:
            letters[label] = _letter(len(letters))
        lines.append(Line(f"L{len(lines) + 1:04d}", seg["start"], seg["end"], letters[label], text))
    return lines


def split_by_chunk(lines: list[Line], chunk_seconds: int, num_chunks: int) -> list[list[Line]]:
    """Group lines by the chunk their start time falls in; late lines clamp to the last chunk."""
    parts: list[list[Line]] = [[] for _ in range(num_chunks)]
    for line in lines:
        parts[min(int(line.start // chunk_seconds), num_chunks - 1)].append(line)
    return parts


def display_name(letter: str, names: dict[str, str]) -> str:
    """Confirmed name, ``與會者`` for ``-``, else the placeholder ``說話者<letter>``."""
    name = (names.get(letter) or "").strip()
    if name == "-":
        return "與會者"
    return name or f"說話者{letter}"


def draft_text(lines: list[Line]) -> str:
    """Tab-separated draft for agy: id, [time], speaker label, text."""
    return "\n".join(f"{l.id}\t[{hms(l.start)}]\t說話者{l.speaker}\t{l.text}" for l in lines)


def _strip_echo(text: str) -> str:
    """Drop an echoed ``[hh:mm:ss]`` and ``說話者X`` column from the front of a reply text."""
    return ECHO_SPEAKER_RE.sub("", ECHO_TIME_RE.sub("", text.strip(), count=1), count=1).strip()


def _join(text: str, more: str) -> str:
    """Glue a wrapped row back on: a space between two ASCII words, nothing inside CJK text."""
    if text and text[-1].isascii() and not text[-1].isspace() and more[:1].isascii():
        return f"{text} {more}"
    return text + more


def apply_corrections(lines: list[Line], reply: str) -> list[Line]:
    """Apply agy's corrected texts by line id; unknown ids and empty texts keep the draft.

    A non-empty row without an id continues the row above it (agy sometimes wraps a long
    line), with any echoed time or speaker column dropped. A blank row, a code fence or a
    ``===`` marker ends that, so prose after the rows is not glued onto the last line; a row
    that looks like another line's (``ID_LIKE_RE``) is dropped and ends it too.
    """
    fixes: dict[str, str] = {}
    last = None
    for row in reply.splitlines():
        row = row.strip()
        if not row or row.startswith(("```", "===")):
            last = None
            continue
        m = CORRECTION_RE.match(row)
        if not m:
            if ID_LIKE_RE.match(row):
                last = None            # rows after it belong to that line, not to ours
            elif last is not None and (more := _strip_echo(row)):
                fixes[last] = _join(fixes.get(last, ""), more)
            continue
        last = f"L{int(m.group(1)):04d}"
        text = _strip_echo(m.group(2))
        if text:
            fixes[last] = text
    return [replace(l, text=fixes[l.id], corrected=True) if l.id in fixes else replace(l) for l in lines]


def format_segment(lines: list[Line], names: dict[str, str]) -> str:
    """Render lines as ``[hh:mm:ss] name：text`` rows, merging short same-speaker neighbours."""
    rows: list[list] = []     # [start, speaker, text, end]
    for l in lines:
        if rows:
            start, spk, text, end = rows[-1]
            if spk == l.speaker and l.start - end <= GAP_SECONDS:
                joined = text + ("" if text[-1] in SENTENCE_END else "，") + l.text
                if len(joined) <= MAX_LINE_CHARS:
                    rows[-1] = [start, spk, joined, l.end]
                    continue
        rows.append([l.start, l.speaker, l.text, l.end])
    return "\n".join(f"[{hms(s)}] {display_name(spk, names)}：{t}" for s, spk, t, _ in rows)


def save_lines(path: str, lines: list[Line], draft: str) -> None:
    """Write ``{"draft": id, "lines": [...]}`` atomically (temp file, then rename).

    ``draft`` is the ``draft_id`` the lines were corrected from; an interrupted save never
    leaves a truncated file.
    """
    tmp = path + ".part"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"draft": draft, "lines": [asdict(l) for l in lines]}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_lines(path: str) -> tuple[str | None, list[Line]]:
    """``(draft id, lines)``; a list-shaped file from before draft ids has the id None."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return None, [Line(**d) for d in data]
    return data.get("draft"), [Line(**d) for d in data["lines"]]


def whisper_prompt(context_answers: dict) -> str:
    """Whisper prompt from title, speaker and notes (audience excluded), capped at 120 chars."""
    parts = [str(context_answers.get(k) or "").strip() for k in ("title", "speaker", "notes")]
    return re.sub(r"\s+", " ", "。".join(p for p in parts if p)).strip()[:PROMPT_MAX_CHARS]


@dataclass
class SpeakerRow:
    letter: str
    suggestion: str
    evidence: str
    samples: str
    confirmed: str


def letters_in(lines: list[Line]) -> list[str]:
    """Speaker letters in order of first appearance."""
    return list(dict.fromkeys(l.speaker for l in lines))


def parse_proposals(reply: str) -> dict[str, tuple[str, str]]:
    """Parse agy's name proposals (``letter<TAB>name<TAB>evidence`` rows) into ``letter -> (name, evidence)``.

    Tolerates code fences, blank lines, header/prose rows, a leading ``說話者`` before the letter,
    and ``<TAB>`` or a literal ``\\t`` echoed from the prompt instead of a tab.
    """
    out: dict[str, tuple[str, str]] = {}
    for row in reply.splitlines():
        row = row.strip()
        if not row or row.startswith("```"):
            continue
        cells = [c.strip() for c in TAB_RE.split(row)]
        m = PROPOSAL_LETTER_RE.match(cells[0])
        if not m:
            continue
        out[m.group(1).upper()] = (cells[1] if len(cells) > 1 else "", " ".join(c for c in cells[2:] if c))
    return out


def _cell(text: str) -> str:
    """Make text safe for one TSV cell: no tab or line break may survive."""
    return CELL_BREAKS_RE.sub(" ", text).strip()


def _samples(lines: list[Line], letter: str) -> str:
    """Up to three of the speaker's longest lines, shown in time order, cut to 40 chars each."""
    mine = [l for l in lines if l.speaker == letter]
    longest = sorted(mine, key=lambda l: -len(l.text))[:SAMPLE_COUNT]
    return " ／ ".join(f"[{hms(l.start)}] {_cell(l.text)[:SAMPLE_CHARS]}" for l in sorted(longest, key=lambda l: l.start))


def _write_rows(path: str, rows: list[SpeakerRow]) -> None:
    out = ["\t".join(TSV_HEADER)]
    out += ["\t".join(_cell(c) for c in (r.letter, r.suggestion, r.evidence, r.samples, r.confirmed)) for r in rows]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def write_speakers_tsv(path: str, lines: list[Line], proposals: dict[str, tuple[str, str]]) -> None:
    """Write speakers.tsv with one unconfirmed row per speaker; proposals only pre-fill suggestions."""
    rows = []
    for letter in letters_in(lines):
        name, evidence = proposals.get(letter, ("", ""))
        rows.append(SpeakerRow(letter, name, evidence, _samples(lines, letter), ""))
    _write_rows(path, rows)


def read_rows(path: str) -> list[SpeakerRow]:
    """Read speakers.tsv as saved by an editor or spreadsheet (BOM, CRLF, padding, reordered rows)."""
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    rows = []
    for raw in text.splitlines():
        cells = [c.strip() for c in raw.split("\t")][:len(TSV_HEADER)]
        cells += [""] * (len(TSV_HEADER) - len(cells))
        if not cells[0] or cells[0] == TSV_HEADER[0]:
            continue
        rows.append(SpeakerRow(*cells))
    return rows


def read_confirmed_names(path: str) -> dict[str, str] | None:
    """``letter -> name`` once every row has a confirmed name (``-`` becomes ``與會者``); else None."""
    rows = read_rows(path)
    if not rows or any(not r.confirmed for r in rows):
        return None
    return {r.letter: display_name(r.letter, {r.letter: r.confirmed}) for r in rows}


def confirm_in_terminal(path: str, input_fn=input, print_fn=print) -> dict[str, str]:
    """Ask for each speaker's name and write the answers back to the TSV.

    Enter keeps a name already typed into the file, else accepts the suggestion, else 與會者.
    """
    rows = read_rows(path)
    for r in rows:
        evidence = f"（{r.evidence}）" if r.evidence else ""
        print_fn(f"說話者{r.letter} — 建議：{r.suggestion or '（無）'}{evidence}")
        if r.samples:
            print_fn(f"  代表發言：{r.samples}")
        # input_fn takes no prompt so a plain iterator can stand in for it
        if r.confirmed:
            print_fn(f"名字 [Enter=保留「{display_name(r.letter, {r.letter: r.confirmed})}」, -=與會者]:")
        else:
            print_fn("名字 [Enter=接受建議, -=與會者]:")
        answer = _cell(input_fn())
        r.confirmed = "與會者" if answer == "-" else answer or r.confirmed or r.suggestion or "與會者"
    _write_rows(path, rows)
    return {r.letter: display_name(r.letter, {r.letter: r.confirmed}) for r in rows}
