"""Speaker mode: draft lines from a Colab result, chunk splitting, correction parsing, transcript text.

Pure logic only. The Colab VM returns whole-recording ``segments`` (Breeze-ASR text) and
``turns`` (pyannote speaker turns); this module merges them into ``Line`` objects, hands
chunk-sized drafts to agy for correction, and renders the named transcript.
"""

import json
import re
from dataclasses import asdict, dataclass, replace

GAP_SECONDS = 1.5          # a longer silence starts a new transcript line
MAX_LINE_CHARS = 80        # merged same-speaker text is cut before it exceeds this
PROMPT_MAX_CHARS = 120     # Whisper prompt budget
SENTENCE_END = "，。！？、；：…"
CORRECTION_RE = re.compile(r"^L(\d+)\s*[\t|｜:：]?\s*(.*)$")


@dataclass
class Line:
    id: str
    start: float
    end: float
    speaker: str          # letter label such as "B"
    text: str
    corrected: bool = False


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


def apply_corrections(lines: list[Line], reply: str) -> list[Line]:
    """Apply agy's corrected texts by line id; unknown ids and empty texts keep the draft."""
    fixes: dict[str, str] = {}
    for row in reply.splitlines():
        row = row.strip()
        if row.startswith("```"):
            continue
        m = CORRECTION_RE.match(row)
        if not m:
            continue
        text = m.group(2).strip()
        if text:
            fixes[f"L{int(m.group(1)):04d}"] = text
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


def save_lines(path: str, lines: list[Line]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(l) for l in lines], f, ensure_ascii=False, indent=1)


def load_lines(path: str) -> list[Line]:
    with open(path, encoding="utf-8") as f:
        return [Line(**d) for d in json.load(f)]


def whisper_prompt(context_answers: dict) -> str:
    """Whisper prompt from title, speaker and notes (audience excluded), capped at 120 chars."""
    parts = [str(context_answers.get(k) or "").strip() for k in ("title", "speaker", "notes")]
    return re.sub(r"\s+", " ", "。".join(p for p in parts if p)).strip()[:PROMPT_MAX_CHARS]
