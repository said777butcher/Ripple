"""
Ripple: speech in, subtitles out.

Start it with run.bat, or by hand:
    python -m uvicorn main:app --port 8000
Then open http://127.0.0.1:8000 in your browser.

Pipeline: upload -> Whisper (speech to text) -> NLLB (translation) -> subtitles.
"""

import shutil
import tempfile
import threading
import time
from pathlib import Path

import torch
import whisper
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_DIR = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Facebook's open translation model. About 2.4 GB, downloaded on first use.
NLLB_MODEL = "facebook/nllb-200-distilled-600M"
TRANSLATE_BATCH = 8

# Whisper code -> (English name, native name, NLLB code)
LANGUAGES = {
    "ja": ("Japanese", "日本語", "jpn_Jpan"),
    "en": ("English", "English", "eng_Latn"),
    "ru": ("Russian", "Русский", "rus_Cyrl"),
    "uz": ("Uzbek", "Oʻzbekcha", "uzn_Latn"),
    "kk": ("Kazakh", "Қазақша", "kaz_Cyrl"),
    "mn": ("Mongolian", "Монгол", "khk_Cyrl"),
}
WHISPER_MODELS = {"tiny", "base", "small", "medium"}

app = FastAPI(title="Ripple")

# Only one job at a time, so a laptop does not run out of memory.
_job_lock = threading.Lock()
_whisper_cache = {}
_nllb = None


def get_whisper(name):
    if name not in _whisper_cache:
        _whisper_cache.clear()  # keep only one Whisper model in memory
        _whisper_cache[name] = whisper.load_model(name, device=DEVICE)
    return _whisper_cache[name]


def get_nllb():
    global _nllb
    if _nllb is None:
        tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).to(DEVICE)
        model.eval()
        _nllb = (tokenizer, model)
    return _nllb


def translate_texts(texts, src, tgt):
    """Translate a list of sentences from language code src to tgt."""
    tokenizer, model = get_nllb()
    tokenizer.src_lang = LANGUAGES[src][2]
    target_id = tokenizer.convert_tokens_to_ids(LANGUAGES[tgt][2])

    results = []
    for i in range(0, len(texts), TRANSLATE_BATCH):
        batch = texts[i:i + TRANSLATE_BATCH]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=256
        ).to(DEVICE)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                max_new_tokens=256,
                num_beams=4,
            )
        results.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return results


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/languages")
def languages():
    return [
        {"code": code, "name": name, "native": native}
        for code, (name, native, _) in LANGUAGES.items()
    ]


@app.post("/api/process")
def process(
    file: UploadFile = File(...),
    source: str = Form("auto"),
    target: str = Form("en"),
    model: str = Form("small"),
):
    if target not in LANGUAGES:
        raise HTTPException(400, "Pick a language to translate to.")
    if source != "auto" and source not in LANGUAGES:
        raise HTTPException(400, "Pick the language spoken in the audio, or use automatic detection.")
    if model not in WHISPER_MODELS:
        raise HTTPException(400, "Pick one of the accuracy levels.")

    started = time.time()
    suffix = Path(file.filename or "").suffix or ".bin"

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        with open(path, "wb") as out:
            shutil.copyfileobj(file.file, out)

        with _job_lock:
            try:
                result = get_whisper(model).transcribe(
                    str(path),
                    language=None if source == "auto" else source,
                    fp16=(DEVICE == "cuda"),
                    condition_on_previous_text=False,  # fewer repeated lines
                )
            except FileNotFoundError:
                raise HTTPException(
                    500,
                    "FFmpeg was not found. Start Ripple with run.bat so it can find FFmpeg.",
                )
            except Exception as exc:
                raise HTTPException(500, f"Could not read this file: {exc}")

            detected = result["language"]
            if detected not in LANGUAGES:
                raise HTTPException(
                    422,
                    f"Whisper heard '{detected}', which Ripple does not support yet. "
                    "Pick the spoken language yourself instead of automatic detection.",
                )

            segments = [
                {"start": s["start"], "end": s["end"], "text": s["text"].strip()}
                for s in result["segments"]
                if s["text"].strip()
            ]
            if not segments:
                raise HTTPException(422, "No speech was found in this file.")

            texts = [s["text"] for s in segments]
            if detected == target:
                translations = texts
            else:
                try:
                    translations = translate_texts(texts, detected, target)
                except Exception as exc:
                    raise HTTPException(500, f"Translation failed: {exc}")

    for seg, translation in zip(segments, translations):
        seg["translation"] = translation

    return {
        "detected": detected,
        "detected_name": LANGUAGES[detected][0],
        "target": target,
        "target_name": LANGUAGES[target][0],
        "segments": segments,
        "seconds": round(time.time() - started),
    }