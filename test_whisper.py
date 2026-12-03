import argparse
import csv
import time
from pathlib import Path

import whisper

EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".mkv", ".webm", ".flac", ".ogg"}
LANGUAGES = {
    "ja": "Japanese", "en": "English", "ru": "Russian",
    "uz": "Uzbek", "kk": "Kazakh", "mn": "Mongolian",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small", help="tiny, base, small, medium, large")
    parser.add_argument("--clips", default="clips", help="folder with test clips")
    parser.add_argument("--force-language", action="store_true",
                        help="tell Whisper the language instead of auto-detecting")
    parser.add_argument("--out", default="results.csv", help="output file name")
    args = parser.parse_args()

    clips = sorted(p for p in Path(args.clips).iterdir() if p.suffix.lower() in EXTENSIONS)
    if not clips:
        print(f'No clips found in "{args.clips}". Add some files and try again.')
        return

    print(f"Loading model: {args.model}")
    model = whisper.load_model(args.model)

    rows = []
    for clip in clips:
        expected = clip.stem.split("_")[0].lower()
        if expected not in LANGUAGES:
            print(f"Skipping {clip.name}: file name must start with one of {list(LANGUAGES)}")
            continue

        options = {"language": expected} if args.force_language else {}
        start = time.time()
        result = model.transcribe(str(clip), **options)
        seconds = time.time() - start

        detected = result["language"]
        text = result["text"].strip()
        match = "yes" if detected == expected else "NO"

        print(f"\n{clip.name}  expected={expected}  detected={detected}  match={match}  ({seconds:.0f}s)")
        print(text[:300])

        rows.append({
            "file": clip.name,
            "language": LANGUAGES[expected],
            "expected": expected,
            "detected": detected,
            "language_correct": match,
            "model": args.model,
            "forced_language": args.force_language,
            "seconds": round(seconds, 1),
            "transcript": text,
            "my_error_notes": "",
        })

    if rows:
                with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()