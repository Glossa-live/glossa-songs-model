#!/usr/bin/env python
"""Transcribe audio/video files with Glossa Worship ASR (or another registered model).

Keep --max-chunk-sec at 30 or below for recordings with singing (see the model card, "Limitations").

Examples:
  python scripts/transcribe.py sermon.mp3
  python scripts/transcribe.py sermon.mp3 --language es --context "Pastor Juan Pérez, Iglesia Vida Nueva, Romanos 8"
  python scripts/transcribe.py service.wav --max-chunk-sec 15 --prev-context-chars 400   # real-time-like chunks
"""

from __future__ import annotations

import argparse
import json

from stt_lab.audio import load_audio
from stt_lab.models import MODELS, load_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default="glossa-worship-asr", choices=list(MODELS))
    ap.add_argument("--model-path", help="local checkpoint dir to load instead of the model's Hugging Face id")
    ap.add_argument("--language", help="force language (ISO code, e.g. en, es); default: auto-detect")
    ap.add_argument("--context", help="free-form context: topic, names, vocabulary")
    ap.add_argument("--max-chunk-sec", type=float, default=30.0)
    ap.add_argument("--prev-context-chars", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--json", action="store_true", help="print full JSON (chunks, timing) instead of text")
    args = ap.parse_args()

    extra = {"model_id": args.model_path} if args.model_path else {}
    model = load_model(args.model, device=args.device, max_chunk_sec=args.max_chunk_sec,
                       prev_context_chars=args.prev_context_chars, **extra)
    for path in args.files:
        tr = model.transcribe(load_audio(path), language=args.language, context=args.context)
        if args.json:
            print(json.dumps({"file": path, **tr.to_dict()}, ensure_ascii=False, indent=2))
            continue
        print(f"=== {path}  [{tr.language}, {tr.audio_s:.0f}s audio, {tr.elapsed_s:.1f}s, RTFx {tr.rtfx:.1f}]")
        for c in tr.chunks:
            m, s = divmod(int(c.offset_s), 60)
            print(f"[{m:02d}:{s:02d}] {c.text}")


if __name__ == "__main__":
    main()
