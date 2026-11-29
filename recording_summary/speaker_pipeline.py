"""Speaker mode orchestration: Colab draft -> agy correction per chunk -> owner-confirmed names.

Returns the same ``[(start_sec, text)]`` shape as ``api.transcribe_all`` so the summary step
does not care which mode produced the transcript. Names never reach the text before the owner
has confirmed them in ``speakers.tsv``.
"""

import os

from . import agy, colab, speakers
from .pipeline import get_duration

UNCORRECTED_NOTE = "（未校正：agy 校正失敗，以下為 Colab 草稿）"
NO_SPEECH = "（這段沒有語音）"
SPEAKERS_TSV = "speakers.tsv"


class NeedsSpeakerNames(Exception):
    """speakers.tsv is written but not fully confirmed, and there is no terminal to ask in."""

    def __init__(self, path):
        super().__init__(path)
        self.path = path


def _mmss(start_sec):
    mins, secs = divmod(int(start_sec), 60)
    return f"{mins:02d}:{secs:02d}"


def _load_cache(path, draft_lines):
    """Cached corrected lines, or None on a miss (absent, unreadable, or ids differ from the draft)."""
    if not os.path.exists(path):
        return None
    try:
        cached = speakers.load_lines(path)
    except Exception as e:
        print(f"  警告：{os.path.basename(path)} 讀不了（{e}），重新校正", flush=True)
        return None
    if [l.id for l in cached] != [l.id for l in draft_lines]:
        print(f"  警告：{os.path.basename(path)} 與這次的草稿對不上，重新校正", flush=True)
        return None
    return cached


def _correct_chunks(chunks, parts, chunk_dir, context, source_langs, correct_model):
    """Per chunk: (lines, uncorrected). Caches successful corrections as corrected_NNN.json."""
    results = []
    for (chunk_index, start_sec, filepath), draft_lines in zip(chunks, parts):
        when = f"chunk {chunk_index:02d} ({_mmss(start_sec)})"
        if not draft_lines:        # nothing to correct, nothing worth caching
            results.append(([], False))
            continue
        cache_file = os.path.join(chunk_dir, f"corrected_{chunk_index:03d}.json")
        cached = _load_cache(cache_file, draft_lines)
        if cached is not None:
            print(f"  [cached] 校正 {when}", flush=True)
            results.append((cached, False))
            continue
        print(f"  校正 {when}...", end=" ", flush=True)
        try:
            reply = agy.correct_chunk(correct_model, chunk_index, start_sec, filepath,
                                      speakers.draft_text(draft_lines), context, source_langs)
            fixed = speakers.apply_corrections(draft_lines, reply)
            done = sum(1 for l in fixed if l.corrected)
            if not done:       # prose, a refusal or unparseable rows: nothing was corrected
                raise ValueError("agy 的回覆裡沒有可用的校正行")
        except Exception as e:
            print(f"✗ 校正失敗，保留 Colab 草稿：{e}", flush=True)
            results.append((draft_lines, True))
            continue
        print(f"✓ ({len(fixed)} 行，{done} 行已校正)", flush=True)
        try:
            speakers.save_lines(cache_file, fixed)
        except OSError as e:       # the correction itself is good; only the cache is lost
            print(f"  警告：寫不了 {os.path.basename(cache_file)}（{e}），下次會重新校正", flush=True)
        results.append((fixed, False))
    return results


def _tsv_covers(path, all_lines):
    try:
        have = {r.letter for r in speakers.read_rows(path)}
    except Exception:
        return False
    return set(speakers.letters_in(all_lines)) <= have


def _confirmed_names(work_dir, all_lines, context, names_model, interactive):
    path = os.path.join(work_dir, SPEAKERS_TSV)
    if not (os.path.exists(path) and _tsv_covers(path, all_lines)):
        # missing, or stale (an earlier run saw fewer speakers): propose again and ask again
        try:
            proposals = speakers.parse_proposals(
                agy.propose_speaker_names(names_model, speakers.format_segment(all_lines, {}), context, work_dir))
        except Exception as e:
            print(f"  ✗ 說話者名字建議失敗，建議欄留空：{e}", flush=True)
            proposals = {}
        speakers.write_speakers_tsv(path, all_lines, proposals)
        print(f"  已寫入 {path}（{len(speakers.letters_in(all_lines))} 位說話者）", flush=True)
    names = speakers.read_confirmed_names(path)
    if names is not None:
        return names
    if interactive:
        return speakers.confirm_in_terminal(path)
    raise NeedsSpeakerNames(path)


def transcribe_with_speakers(audio_file, chunks, chunk_dir, work_dir, context, context_answers,
                             source_langs, correct_model, names_model, chunk_seconds, gpu, interactive):
    """Transcribe with speaker labels; ``chunks`` are ``(chunk_index, start_sec, filepath)`` as for api.transcribe_all.

    ``colab.ColabError`` propagates so the caller can fall back. Raises ``NeedsSpeakerNames`` when
    names are unconfirmed and ``interactive`` is false.
    """
    raw = colab.run_draft(audio_file, work_dir, speakers.whisper_prompt(context_answers), gpu,
                          get_duration(audio_file))
    draft = speakers.split_by_chunk(speakers.build_lines(raw), chunk_seconds, len(chunks))
    corrected = _correct_chunks(chunks, draft, chunk_dir, context, source_langs, correct_model)

    all_lines = [l for lines, _ in corrected for l in lines]
    names = _confirmed_names(work_dir, all_lines, context, names_model, interactive) if all_lines else {}

    transcripts = []
    for (_, start_sec, _), (lines, uncorrected) in zip(chunks, corrected):
        if not lines:
            transcripts.append((start_sec, NO_SPEECH))
            continue
        text = speakers.format_segment(lines, names)
        transcripts.append((start_sec, f"{UNCORRECTED_NOTE}\n{text}" if uncorrected else text))
    return transcripts
