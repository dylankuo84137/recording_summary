# Runs ON the Colab VM (sent by `colab exec -f`); never imported locally (needs torch + CUDA).
# Paths are fixed because exec takes no arguments:
#   in:  /content/in.<ext>     the whole recording (exactly one such file)
#        /content/hf_token     required: pyannote's gated model needs it
#        /content/prompt.txt   optional Whisper prompt (meeting title, speaker, vocabulary)
#   out: /content/out/result.json = {"meta": {...}, "segments": [...], "turns": [...]}
#        with raw pyannote labels; matching segments to speakers happens locally.
# `colab exec` exits 0 even when this script raises, so the local side treats a missing
# "[job] DONE" line, and the missing result.json, as failure.
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

T0 = time.time()
TOKEN_FILE = "/content/hf_token"
PROMPT_FILE = "/content/prompt.txt"
OUT = "/content/out"
RESULT = f"{OUT}/result.json"
ASR_MODEL = "MediaTek-Research/Breeze-ASR-25"
DIA_MODEL = "pyannote/speaker-diarization-community-1"
PROMPT_MAX_TOKENS = 200
SR = 16000
timing = {}


def mark(name, since):
    timing[name] = round(time.time() - since, 1)
    print(f"[job] {name}: {timing[name]}s", flush=True)


inputs = glob.glob("/content/in.*")
if len(inputs) != 1:
    sys.exit(f"[job] FAILED: expected exactly one /content/in.* file, found {inputs}")
if not os.path.isfile(TOKEN_FILE):
    sys.exit(f"[job] FAILED: {TOKEN_FILE} missing (diarization needs the HF token)")
os.makedirs(OUT, exist_ok=True)
if os.path.exists(RESULT):
    os.remove(RESULT)               # only this run's finished result may be downloaded

t = time.time()
pcm = subprocess.run(
    ["ffmpeg", "-loglevel", "error", "-i", inputs[0], "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
    check=True, capture_output=True,
).stdout
audio = np.frombuffer(pcm, dtype=np.float32).copy()
duration = len(audio) / SR
mark("decode", t)
print(f"[job] audio {duration:.0f}s on {torch.cuda.get_device_name(0)}", flush=True)

# ---- ASR -------------------------------------------------------------------------------------
from transformers import (AutomaticSpeechRecognitionPipeline, WhisperForConditionalGeneration,
                          WhisperProcessor)

t = time.time()
processor = WhisperProcessor.from_pretrained(ASR_MODEL)
model = WhisperForConditionalGeneration.from_pretrained(ASR_MODEL, torch_dtype=torch.float16).to("cuda").eval()
asr = AutomaticSpeechRecognitionPipeline(
    model=model, tokenizer=processor.tokenizer, feature_extractor=processor.feature_extractor,
    chunk_length_s=0, torch_dtype=torch.float16, device="cuda",
)
mark("asr_load", t)

gen = {
    "language": "zh", "task": "transcribe",
    # Whisper's own long-form safeguards: re-decode a window at a higher temperature when it
    # loops or is low-confidence. Conditioning on the previous window is required for the
    # prompt to apply to every window ("all-segments").
    "condition_on_prev_tokens": True,
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
}
prompt = ""
if os.path.exists(PROMPT_FILE):
    with open(PROMPT_FILE, encoding="utf-8") as f:
        prompt = f.read().strip()
# Whisper only has room for a short prompt; drop characters from the end until it fits.
while prompt and len(processor.get_prompt_ids(prompt)) > PROMPT_MAX_TOKENS:
    prompt = prompt[:-1]
if prompt:
    gen["prompt_ids"] = processor.get_prompt_ids(prompt, return_tensors="pt").to("cuda")
    gen["prompt_condition_type"] = "all-segments"
    print(f"[job] prompt: {prompt}", flush=True)

t = time.time()
asr_out = asr({"raw": audio, "sampling_rate": SR}, return_timestamps=True, generate_kwargs=gen)
mark("asr_infer", t)
segments = []
for c in asr_out["chunks"]:
    start, end = c["timestamp"]
    start = start or 0.0
    end = end if end is not None else duration
    if c["text"].strip():
        segments.append({"start": round(start, 2), "end": round(end, 2), "text": c["text"].strip()})
del model, asr
torch.cuda.empty_cache()

# ---- Diarization -----------------------------------------------------------------------------
from pyannote.audio import Pipeline

t = time.time()
with open(TOKEN_FILE, encoding="utf-8") as f:
    token = f.read().strip()
dia = Pipeline.from_pretrained(DIA_MODEL, token=token)
dia.to(torch.device("cuda"))
mark("dia_load", t)

t = time.time()
res = dia({"waveform": torch.from_numpy(audio)[None], "sample_rate": SR})
ann = getattr(res, "exclusive_speaker_diarization", res)
turns = [{"start": round(turn.start, 2), "end": round(turn.end, 2), "speaker": spk}
         for turn, _, spk in ann.itertracks(yield_label=True)]
mark("dia_infer", t)

# ---- Write (atomic, so a half-written result is never downloaded) ----------------------------
timing["total"] = round(time.time() - T0, 1)
meta = {"gpu": torch.cuda.get_device_name(0), "audio_seconds": round(duration, 1),
        "asr_model": ASR_MODEL, "diarization_model": DIA_MODEL, "timing": timing}
with open(RESULT + ".part", "w", encoding="utf-8") as f:
    json.dump({"meta": meta, "segments": segments, "turns": turns}, f, ensure_ascii=False, indent=1)
os.replace(RESULT + ".part", RESULT)
print("[job] DONE", json.dumps(meta, ensure_ascii=False), flush=True)
