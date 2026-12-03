"""
Ripple Live: live translated subtitles for whatever your PC is playing.

How it works:
  system audio (WASAPI loopback) -> faster-whisper (speech to text)
  -> NLLB (translation) -> subtitle bar on top of your screen

Start it with run_live.bat, or: python ripple_live.py
"""

import os


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import ctypes
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

TARGET_RATE = 16000          
HIDE_AFTER = 9               
NLLB_MODEL = "facebook/nllb-200-distilled-600M"


LANGUAGES = {
    "ja": ("Japanese", "jpn_Jpan"),
    "en": ("English", "eng_Latn"),
    "ru": ("Russian", "rus_Cyrl"),
    "uz": ("Uzbek", "uzn_Latn"),
    "kk": ("Kazakh", "kaz_Cyrl"),
    "mn": ("Mongolian", "khk_Cyrl"),
}
NAME_TO_CODE = {name: code for code, (name, _) in LANGUAGES.items()}
MODELS = {"Fast (tiny)": "tiny", "Balanced (base)": "base", "Accurate (small)": "small"}
DELAYS = {"Short (3 seconds)": 3, "Medium (5 seconds)": 5, "Long (8 seconds)": 8}



def to_mono_16k(raw, channels, rate):
    """Convert raw 16-bit audio bytes to mono float32 at 16 kHz."""
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio[: len(audio) // channels * channels].reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE:
        if rate % TARGET_RATE == 0:
            k = rate // TARGET_RATE
            audio = audio[: len(audio) // k * k].reshape(-1, k).mean(axis=1)
        else:
            n_out = int(len(audio) * TARGET_RATE / rate)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio
            ).astype(np.float32)
    return audio


class AudioCapture:
    """Records whatever is playing through the default speakers (Windows loopback)."""

    def __init__(self, out_queue):
        import pyaudiowpatch as pyaudio

        self.pyaudio = pyaudio
        self.pa = pyaudio.PyAudio()
        device = self._find_loopback()
        self.device_name = device["name"]
        self.rate = int(device["defaultSampleRate"])
        self.channels = int(device["maxInputChannels"])
        self.out_queue = out_queue
        self.stream = self.pa.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.rate,
            input=True,
            input_device_index=device["index"],
            frames_per_buffer=2048,
            stream_callback=self._callback,
        )

    def _find_loopback(self):
        wasapi = self.pa.get_host_api_info_by_type(self.pyaudio.paWASAPI)
        speakers = self.pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if speakers.get("isLoopbackDevice"):
            return speakers
        for loopback in self.pa.get_loopback_device_info_generator():
            if speakers["name"] in loopback["name"]:
                return loopback
        raise RuntimeError("Could not find a loopback device for your speakers.")

    def _callback(self, in_data, frame_count, time_info, status):
        self.out_queue.put(in_data)
        return (None, self.pyaudio.paContinue)

    def close(self):
        try:
            self.stream.stop_stream()
            self.stream.close()
            self.pa.terminate()
        except Exception:
            pass



class Translator:
    def load(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL)
        self.model.eval()

    def translate(self, text, src, tgt):
        self.tokenizer.src_lang = LANGUAGES[src][1]
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=200)
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(LANGUAGES[tgt][1]),
                max_new_tokens=200,
                num_beams=2,
            )
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)[0]



class Engine(threading.Thread):
    """Background worker: audio in, (original, translation) out."""

    def __init__(self, settings, events):
        super().__init__(daemon=True)
        self.settings = settings
        self.events = events
        self.stop_flag = threading.Event()
        self.audio_q = queue.Queue()

    def post(self, kind, *payload):
        self.events.put((kind, *payload))

    def run(self):
        capture = None
        try:
            self.post("status", "Loading the speech model. The first run downloads it, so please wait...")
            from faster_whisper import WhisperModel

            stt = WhisperModel(self.settings["model"], device="cpu", compute_type="int8")

            self.post("status", "Loading the translation model (about 2.4 GB on the first run)...")
            translator = Translator()
            translator.load()

            capture = AudioCapture(self.audio_q)
            self.post("status", f"Listening to: {capture.device_name}. Play something!")
            self.loop(stt, translator, capture)
        except Exception as exc:
            self.post("error", str(exc))
        finally:
            if capture:
                capture.close()
            self.post("stopped")

    def loop(self, stt, translator, capture):
        chunk_len = int(self.settings["delay"] * TARGET_RATE)
        source = self.settings["source"]
        target = self.settings["target"]
        buffer = np.zeros(0, dtype=np.float32)
        last_text = ""

        while not self.stop_flag.is_set():
            parts = []
            try:
                parts.append(self.audio_q.get(timeout=0.2))
                while True:
                    parts.append(self.audio_q.get_nowait())
            except queue.Empty:
                pass
            if parts:
                new_audio = to_mono_16k(b"".join(parts), capture.channels, capture.rate)
                buffer = np.concatenate([buffer, new_audio])
            if len(buffer) < chunk_len:
                continue

            chunk, buffer = buffer[:chunk_len], buffer[chunk_len:]
            if len(buffer) > chunk_len:  # falling behind, keep only the newest audio
                buffer = buffer[-chunk_len:]
                self.post("status", "Falling behind. Choose a faster model or a longer delay.")
            if np.abs(chunk).max() < 0.005:  # silence
                continue

            segments, info = stt.transcribe(
                chunk,
                language=None if source == "auto" else source,
                vad_filter=True,
                beam_size=1,
                condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
            if len(text) < 2 or text == last_text:
                continue
            last_text = text

            detected = source if source != "auto" else info.language
            if detected == target or detected not in LANGUAGES:
                translation = text
            else:
                translation = translator.translate(text, detected, target)
            self.post("subtitle", text, translation)



class App:
    def __init__(self):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

        self.root = tk.Tk()
        self.root.title("Ripple Live")
        self.root.resizable(False, False)
        self.events = queue.Queue()
        self.engine = None
        self.font_size = 28
        self.last_update = 0.0
        self.overlay_visible = False

        self.build_controls()
        self.build_overlay()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.after(100, self.poll)

    # ---- control window
    def build_controls(self):
        frame = ttk.Frame(self.root, padding=20)
        frame.grid()

        ttk.Label(frame, text="Ripple Live", font=("Segoe UI", 20, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(frame, text="Live translated subtitles for anything your PC plays.").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(0, 14))

        names = [name for name, _ in LANGUAGES.values()]
        self.source_var = tk.StringVar(value="Auto-detect")
        self.target_var = tk.StringVar(value="English")
        self.model_var = tk.StringVar(value="Balanced (base)")
        self.delay_var = tk.StringVar(value="Medium (5 seconds)")
        self.show_original = tk.BooleanVar(value=True)

        rows = [
            ("Language you hear", self.source_var, ["Auto-detect"] + names),
            ("Show subtitles in", self.target_var, names),
            ("Accuracy", self.model_var, list(MODELS)),
            ("Delay", self.delay_var, list(DELAYS)),
        ]
        self.pickers = []
        for i, (label, var, values) in enumerate(rows, start=2):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", pady=4)
            box = ttk.Combobox(frame, textvariable=var, values=values, state="readonly", width=22)
            box.grid(row=i, column=1, sticky="e", pady=4, padx=(12, 0))
            self.pickers.append(box)

        ttk.Checkbutton(frame, text="Also show the original text", variable=self.show_original).grid(
            row=6, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.button = ttk.Button(frame, text="Start", command=self.toggle)
        self.button.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(16, 8), ipady=6)

        self.status = tk.StringVar(value="Pick your languages and press Start.")
        tk.Label(frame, textvariable=self.status, wraplength=380, justify="left", anchor="w").grid(
            row=8, column=0, columnspan=2, sticky="w")
        ttk.Label(
            frame,
            text="Tip: choose the spoken language yourself instead of Auto-detect. It is more accurate.\n"
                 "Drag the subtitle bar to move it. Right-click it to change the text size.",
            foreground="#52646f", wraplength=380,
        ).grid(row=9, column=0, columnspan=2, sticky="w", pady=(12, 0))

    # ---- subtitle bar
    def build_overlay(self):
        self.overlay = tk.Toplevel(self.root)
        self.overlay.overrideredirect(True)
        self.overlay.attributes("-topmost", True)
        self.overlay.attributes("-alpha", 0.85)
        self.overlay.configure(bg="#000000")
        screen_w = self.overlay.winfo_screenwidth()
        screen_h = self.overlay.winfo_screenheight()
        self.bar_w = int(screen_w * 0.7)
        self.overlay.geometry(f"{self.bar_w}x190+{(screen_w - self.bar_w) // 2}+{screen_h - 280}")

        self.tr_label = tk.Label(self.overlay, text="", fg="#ffd166", bg="#000000",
                                 wraplength=self.bar_w - 48, justify="center")
        self.src_label = tk.Label(self.overlay, text="", fg="#cfd9ff", bg="#000000",
                                  wraplength=self.bar_w - 48, justify="center")
        self.tr_label.pack(expand=True, fill="both", padx=24, pady=(14, 0))
        self.src_label.pack(fill="x", padx=24, pady=(0, 14))
        self.apply_fonts()

        menu = tk.Menu(self.overlay, tearoff=0)
        menu.add_command(label="Bigger text", command=lambda: self.change_size(4))
        menu.add_command(label="Smaller text", command=lambda: self.change_size(-4))
        for widget in (self.overlay, self.tr_label, self.src_label):
            widget.bind("<ButtonPress-1>", self.drag_start)
            widget.bind("<B1-Motion>", self.drag_move)
            widget.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
        self.overlay.withdraw()

    def apply_fonts(self):
        self.tr_label.config(font=("Segoe UI", self.font_size, "bold"))
        self.src_label.config(font=("Segoe UI", max(12, int(self.font_size * 0.58))))

    def change_size(self, delta):
        self.font_size = min(60, max(16, self.font_size + delta))
        self.apply_fonts()

    def drag_start(self, event):
        self.drag_x, self.drag_y = event.x_root, event.y_root

    def drag_move(self, event):
        x = self.overlay.winfo_x() + event.x_root - self.drag_x
        y = self.overlay.winfo_y() + event.y_root - self.drag_y
        self.drag_x, self.drag_y = event.x_root, event.y_root
        self.overlay.geometry(f"+{x}+{y}")

    def show_subtitle(self, original, translation):
        self.tr_label.config(text=translation)
        self.src_label.config(text=original if self.show_original.get() and original != translation else "")
        if not self.overlay_visible:
            self.overlay.deiconify()
            self.overlay.lift()
            self.overlay_visible = True
        self.last_update = time.time()

    def hide_subtitle(self):
        self.overlay.withdraw()
        self.overlay_visible = False

    # ---- start / stop
    def toggle(self):
        if self.engine and self.engine.is_alive():
            self.engine.stop_flag.set()
            self.button.config(state="disabled")
            self.status.set("Stopping...")
            return
        source = self.source_var.get()
        settings = {
            "source": "auto" if source == "Auto-detect" else NAME_TO_CODE[source],
            "target": NAME_TO_CODE[self.target_var.get()],
            "model": MODELS[self.model_var.get()],
            "delay": DELAYS[self.delay_var.get()],
        }
        self.engine = Engine(settings, self.events)
        self.engine.start()
        self.button.config(text="Stop")
        for box in self.pickers:
            box.config(state="disabled")

    def poll(self):
        try:
            while True:
                kind, *payload = self.events.get_nowait()
                if kind == "status":
                    self.status.set(payload[0])
                elif kind == "subtitle":
                    self.show_subtitle(payload[0], payload[1])
                elif kind == "error":
                    self.status.set(f"Error: {payload[0]}")
                elif kind == "stopped":
                    self.button.config(text="Start", state="normal")
                    for box in self.pickers:
                        box.config(state="readonly")
                    if not self.status.get().startswith("Error"):
                        self.status.set("Stopped. Press Start to listen again.")
                    self.hide_subtitle()
        except queue.Empty:
            pass
        if self.overlay_visible and time.time() - self.last_update > HIDE_AFTER:
            self.hide_subtitle()
        self.root.after(100, self.poll)

    def quit(self):
        if self.engine:
            self.engine.stop_flag.set()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    App().run()