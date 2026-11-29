# recording_summary

An end-to-end pipeline that turns video/audio recordings into structured summaries using Gemini — by default through the Antigravity CLI (`agy`) on a Gemini subscription, with the OpenRouter API as a fallback — transcribed, summarized, and ready to publish to Google Docs, with edits made there synced back.

## Features

- Concatenates multiple video or audio files into a single source
- Extracts audio from video files using FFmpeg
- Splits audio into manageable chunks for transcription
- Transcribes each chunk with multilingual support (default: English + Traditional Chinese)
- Generates a structured bilingual markdown summary with Obsidian-compatible frontmatter
- Converts the summary into Google Docs-friendly markdown, and syncs edits made in Google Docs back to the local file

## Requirements

**Python dependencies:**

```bash
pip3 install -r requirements.txt
```

**System dependency** (must be installed separately):

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
apt install ffmpeg
```

## Setup

### Default backend: agy (Gemini subscription)

Install the Antigravity CLI and sign in once (`agy`); `agy models` lists the model ids.
No API key is needed. Each chunk is handed to `agy -p` headless with a JSON schema; agy
reads the audio file itself (permissions are never loosened — any shell command it tries
is auto-denied), and every agy conversation is deleted as soon as its answer is read,
because it stores a copy of the audio (~15 MB per 10-minute chunk).

Defaults: `gemini-4-neon-medium` for transcription, `gemini-4-neon-high` for the summary.
Override both with `--model`, or each with `AGY_TRANSCRIBE_MODEL` / `AGY_SUMMARY_MODEL`.
Measured on a 32-minute Mandarin meeting: about 1 minute per 10-minute chunk.

### Fallback backend: OpenRouter

Use `--backend openrouter` (or `RECORDING_SUMMARY_BACKEND=openrouter`) when the
subscription quota runs out or agy is unavailable. Set your OpenRouter API key as an
environment variable, or place it in a `.env` file:

```bash
export OPENROUTER_API_KEY=your_key_here
```

Or create a `.env` file in the project root or current directory:

```
OPENROUTER_API_KEY=your_key_here
```

You can also set a default OpenRouter model in the same `.env` (overridden by `--model`):

```
OPENROUTER_MODEL=google/gemini-2.5-pro
```

## Usage

```bash
python3 recording_to_summary.py [video_dir] [options]
```

`video_dir` is the directory containing your video or audio files. Defaults to the current directory.

When run, the pipeline will interactively prompt you for recording context (title, speaker, audience, etc.) to improve transcription and summary quality.

### Examples

```bash
# Summarize videos in current directory
python3 recording_to_summary.py

# Summarize videos in a specific directory
python3 recording_to_summary.py /path/to/recordings

# Use a specific model and output language
python3 recording_to_summary.py /path/to/recordings --model gemini-4-neon-high --summary-lang English

# Fall back to OpenRouter (pay-per-use) when the Gemini subscription quota runs out
python3 recording_to_summary.py /path/to/recordings --backend openrouter --model google/gemini-2.5-pro

# Resume from existing transcript (skip transcription step)
python3 recording_to_summary.py /path/to/recordings --no-transcribe
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `video_dir` | `.` | Directory containing video/audio source files |
| `--backend` | `$RECORDING_SUMMARY_BACKEND`, else `agy` | `agy` (Gemini subscription) or `openrouter` (fallback) |
| `--api-key` | env var | OpenRouter API key, openrouter backend only (or use `OPENROUTER_API_KEY`) |
| `--model` | see Setup | Model for both steps. agy: `gemini-4-neon-medium` / `gemini-4-neon-high`; openrouter: `$OPENROUTER_MODEL`, else `google/gemini-2.5-flash` |
| `--chunk` | `600` | Audio chunk size in seconds |
| `--source-lang` | `English,Traditional Chinese` | Languages spoken in the audio |
| `--summary-lang` | `Traditional Chinese` | Output language for the summary |
| `--timestamps` | off | Annotate audio timestamps in the Detailed Breakdown |
| `--speakers` | off | Label who said what (Colab GPU + agy; agy backend only) — see 說話者標記 below |
| `--colab-gpu` | `T4` | GPU for the `--speakers` Colab step: `T4`, `L4` or `A100` |
| `--output` | `summary.md` | Output filename for the summary (written to `video_dir`, next to the source files) |
| `--work-dir` | `video_dir` | Working directory for intermediate files (the summary is not affected) |
| `--keep-chunks` | off | Keep intermediate audio chunk files after completion |
| `--no-concat` | off | Skip concat step; use existing `combined.mp4` |
| `--no-extract` | off | Skip audio extraction; use existing `audio.m4a` |
| `--no-transcribe` | off | Skip transcription; use existing `full_transcript.txt` |

### Supported Formats

**Video:** `.mp4`, `.mov`, `.mkv`, `.avi`, `.m4v`, `.mts`, `.ts`

**Audio:** `.m4a`, `.mp3`, `.wav`, `.aac`, `.flac`, `.ogg`, `.opus`, `.wma`

## 說話者標記（--speakers）

`--speakers` is an opt-in mode that labels who said what. Without the flag nothing changes.
It works with the agy backend only; `--speakers --backend openrouter` prints
`ERROR: --speakers 目前只支援 agy 後端。` and exits with code 1.

**Prerequisites**

- The `colab` CLI installed and signed in to the Google account whose compute units pay for the VM.
- A Hugging Face token in `~/.cache/huggingface/token` (override the path with `HF_TOKEN_FILE`), from an
  account that has accepted the terms of `pyannote/speaker-diarization-community-1`.

**Flow**

1. **Colab draft** — one Colab GPU VM runs Breeze-ASR-25 (transcription) and pyannote (diarization)
   over the whole recording. The result is cached as `colab_draft.json`.
2. **agy correction** — each audio chunk's draft is corrected by agy against the audio itself; results
   are cached as `audio_chunks/corrected_NNN.json`. They hold speaker letters, not names, so renaming a
   speaker never needs a new correction.
3. **Name proposals** — agy proposes a name for each speaker from the transcript and the recording context.
4. **`speakers.tsv`** — one row per speaker with the columns 代號 / 建議名字 / 依據 / 代表發言 / 確認名字.
   Fill in 確認名字 (`-` means 與會者, a generic participant). In a terminal the pipeline asks you to confirm
   right there. When stdin is not a terminal it prints `請確認 speakers.tsv 的名字後用同一個指令重跑`
   and the file's path, then exits with code `3`; edit the file and run the same command again.
   Names never reach the summary until they are confirmed.

**Reruns.** A rerun reuses `colab_draft.json`, the `corrected_NNN.json` files and `speakers.tsv`, so it
neither starts a VM nor calls agy again for work that is done. The exit-3 stop does not clean up
`audio_chunks/`, and a finished `--speakers` run without `--keep-chunks` (also one that fell back)
deletes everything there except the `corrected_NNN.json` files, so after renaming a speaker in
`speakers.tsv` a rerun of the same command only rebuilds the transcript and the summary.

Each `corrected_NNN.json`, and `speakers.tsv` through its sidecar `speakers.tsv.draft`, records which
Colab draft it was made from. Delete `colab_draft.json` to redo the Colab step: the next run starts a VM,
then corrects every chunk again and, because a new draft can number the voices differently, moves the
old table to `speakers.tsv.bak` (replacing an older one), proposes names again and asks you to confirm
them again (exit 3 when stdin is not a terminal). A `speakers.tsv` without its sidecar is treated the same
way. The draft also records the audio length measured locally when it was made (`meta.local_duration`);
if this run's audio is more than 2 s longer or shorter, the Colab step stops with an error naming both
lengths and the run falls back to plain transcription. It never starts a VM by itself for that, so delete
`colab_draft.json` if the audio really changed.

**Fallback.** If the Colab step fails (no token, no GPU available, a job error), the pipeline prints
`⚠ Colab 分人失敗（<reason>），改用一般 agy 轉錄。` and carries on with the plain agy transcription,
without speaker labels. The summary and its footer then do not mention speakers.

**VM safety.** A VM left running burns compute units, so the tool keeps a record of the VMs it
started in `~/.local/state/recording_summary/` (override with `RECORDING_SUMMARY_STATE`; never on NFS)
and releases them on every way out. Only VMs this tool started are ever released — a VM you opened in the
browser is left alone. A VM left behind by a killed run is released at the start of the next one.
Run one `--speakers` job at a time. To check, use `colab usage` and `colab sessions`.

**Cost.** Roughly 3 minutes of fixed overhead plus about 2.6 minutes of T4 time per 10 minutes of
audio, so a one-hour meeting is on the order of 0.5 compute units. This is an estimate, not a quote.

**Running from Claude Code.** Run the whole command in the background: the Colab step alone can exceed
the 10-minute foreground limit of the Bash tool.

With `--speakers` each transcript line reads `[hh:mm:ss] 名字：…` with the confirmed name (`-` shows as
與會者), the summary attributes statements to speakers, and its footer ends with
`+ speakers by Breeze-ASR-25 and pyannote on Colab`. With `--no-transcribe`
the flag tells the summary step that the existing `full_transcript.txt` is a speaker transcript.

## Project Structure

```
recording_summary/
├── recording_to_summary.py     # Entry point
├── requirements.txt
├── .gitignore
└── recording_summary/          # Main package
    ├── __init__.py
    ├── cli.py                # CLI argument parsing and pipeline orchestration
    ├── pipeline.py           # FFmpeg-based media processing
    ├── agy.py                # Antigravity CLI (agy) backend — default
    ├── api.py                # OpenRouter API client — fallback; shared chunk caching
    ├── speakers.py           # --speakers: draft lines, speaker labels, speakers.tsv
    ├── speaker_pipeline.py   # --speakers: correction per chunk, name proposals, confirmation
    ├── colab.py              # --speakers: Colab VM lifecycle (draft, claim, release)
    ├── colab_job.py          # --speakers: script that runs on the Colab VM
    ├── colab_assignments.py  # --speakers: list/unassign helper under the colab CLI's Python
    ├── prompts.py            # Prompt template loader
    ├── gdoc.py               # Summary markdown → Google Docs converter
    ├── gdoc_sync.py          # Google Docs → summary markdown (reverse sync)
    └── prompts/
        ├── transcribe.yaml   # Transcription prompt template
        ├── correct.yaml      # --speakers: per-chunk correction prompt
        ├── name_speakers.yaml  # --speakers: speaker name proposal prompt
        └── summary.yaml      # Summary structure template
```

## Pipeline Steps

1. **Concat** — Merges all source files into `combined.mp4`
2. **Extract** — Pulls audio into `audio.m4a` via FFmpeg
3. **Split** — Divides audio into `audio_chunks/chunk_NNN.m4a` files
4. **Transcribe** — Sends each chunk to agy (or the API); caches results as `transcript_NNN.txt`. With `--speakers`, instead: a Colab draft of the whole recording (`colab_draft.json`), an agy correction per chunk (`corrected_NNN.json`) and owner-confirmed names (`speakers.tsv`), falling back to the plain agy transcription if the Colab step fails — see 說話者標記 above
5. **Merge** — Combines chunk transcripts into `full_transcript.txt`
6. **Summarize** — Sends full transcript + context to agy (or the API); writes `summary.md`. With agy, a prompt over 100 KB is written to `summary_request.md` in the working directory and agy reads it from there

Intermediate files are stored in the working directory. Audio chunks are deleted after transcription by default (use `--keep-chunks` to retain them); after a `--speakers` run the `corrected_NNN.json` files in `audio_chunks/` are kept. Use `--no-concat`, `--no-extract`, or `--no-transcribe` to resume a pipeline from a checkpoint.

## Summary Output Format

The generated `summary.md` is Obsidian-friendly: the recording context you entered
is written as a YAML frontmatter block, followed by a `# Recording Summary` heading,
the summary body, and a footer noting the model used.

The body follows a structured bilingual (Chinese/English) template, with each
top-level section as a level-2 (`##`) heading:

1. **概述 / Overview** — 2–3 sentence summary
2. **核心觀點 / Key Points** — Bulleted list of main ideas
3. **內容詳述 / Detailed Breakdown** — Organized by theme, one `###` sub-heading per theme (with optional timestamps via `--timestamps`)
4. **重要引言或案例 / Notable Quotes/Examples** — Key quotes or examples, if any
5. **行動建議與結論 / Action Items/Takeaways** — Concrete next steps or conclusions

### Converting for Google Docs

Google Docs' Markdown import does not understand YAML frontmatter and only styles
real Markdown headings. The `gdoc` module rewrites a summary into Google Docs-friendly
Markdown — lifting the frontmatter into a visible title + metadata block and promoting
any leftover bold section titles to real headings:

```bash
python3 -m recording_summary.gdoc summary.md > summary.gdoc.md
```

Paste the result (or import the file) into Google Docs to get a proper title,
metadata, and heading outline.

### Syncing Google Docs edits back

Once a summary lives in Google Docs, `gdoc_sync` pulls edits made there back
into the local `summary.md`:

```bash
# first time: point it at the doc; the id is recorded in the frontmatter
python3 -m recording_summary.gdoc_sync summary.md --doc-id 1AbC_dEfGh

# afterwards, the id comes from the file itself
python3 -m recording_summary.gdoc_sync summary.md
```

It exports the doc as Markdown via the `gws` CLI,
rebuilds it in the local format, shows a unified diff, and only overwrites
`summary.md` once you confirm.

| Option | Description |
|--------|-------------|
| `path` | Local summary markdown file to update |
| `--doc-id` | Google Docs file id; recorded as `gdoc_id` in the frontmatter for later runs |
| `--from-file` | Use an already-exported markdown file instead of calling `gws` |
| `-y`, `--yes` | Apply without confirming |

The document's metadata block is the source of truth: renaming a label in
Google Docs renames the frontmatter field, adding one adds a field, and
removing one removes it. Labels the pipeline knows keep their canonical keys
(`**講者：**` ↔ `speaker`); any other label becomes a field under its own name,
and `gdoc.py` renders those back out on the next upload. The `gdoc_id` key is
the one field never rendered into the document.

Google Docs does not round-trip Markdown perfectly. It flattens every list to a
single level and re-markers it, puts a blank line under each heading and around
each list, backslash-escapes Markdown punctuation, and swallows the italic
generator footer. `gdoc_sync` repairs all of these against the local file —
list nesting is restored by diffing the bullet text, so an edited bullet keeps
its place in the outline — leaving a diff of only what you actually changed.

## Tests

```bash
python3 -m unittest discover -s tests
```

## License

Released under the [MIT License](LICENSE).
