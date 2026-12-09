#!/usr/bin/env python
"""Run an ASR model over the test set manifest and score it.

Examples:
  python scripts/evaluate.py --model qwen3-asr-1.7b
  python scripts/evaluate.py --model qwen3-asr-1.7b --categories bible_read speech_event \
      --max-chunk-sec 15 --prev-context-chars 400 --run-name realtime15s_prevctx

Writes results/<run-name>/{predictions.jsonl, summary.md, summary.json, config.json}.
Spanish WER is reported without accents as the primary number, because references differ in accent
conventions (TEDx transcripts drop most accents, Reina-Valera 1909 uses archaic ones).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from stt_lab.audio import load_audio
from stt_lab.metrics import score
from stt_lab.models import MODELS, load_model
from stt_lab.textnorm import normalize

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = parser().parse_args()

    if args.summarize_only:
        resummarize(ROOT / "results" / args.run_name, Path(args.manifest))
        return

    t0 = time.perf_counter()
    model = load(args)
    load_s = time.perf_counter() - t0
    print(f"model {model.name} on {model.device} loaded in {load_s:.0f}s")
    run(model, args, load_s)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data/testset/manifest.jsonl"))
    ap.add_argument("--model", default="qwen3-asr-1.7b", choices=list(MODELS))
    ap.add_argument("--model-path", help="fine-tuned checkpoint (e.g. runs/<name>/final) loaded with the --model wrapper")
    ap.add_argument("--adapter", help="LoRA adapter dir (runs/<name>/adapter) merged into the --model weights")
    ap.add_argument("--run-name", help="defaults to <model>_<timestamp>")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", help="override the model's default dtype (bfloat16 / float16 / float32)")
    ap.add_argument("--max-chunk-sec", type=float, default=300.0,
                    help="cut long audio into chunks of at most this length (real-time systems use ~5-20 s)")
    ap.add_argument("--prev-context-chars", type=int, default=0,
                    help="pass the last N characters of the running transcript as context for each chunk")
    ap.add_argument("--use-context", action="store_true", help="pass the manifest's domain context (topic, names)")
    ap.add_argument("--context-text", help="extra context/instruction passed with every item (combined with --use-context)")
    ap.add_argument("--force-language", action="store_true",
                    help="force the manifest language instead of auto-detect (items without speech: their event_lang)")
    ap.add_argument("--categories", nargs="*", help="only these categories")
    ap.add_argument("--ids", nargs="*", help="only these item ids")
    ap.add_argument("--batch-size", type=int, default=8, help="batch size for short single-chunk clips")
    ap.add_argument("--summarize-only", action="store_true",
                    help="re-score results/<run-name>/predictions.jsonl without running the model")
    return ap


def load(args):
    """The --model wrapper, optionally with fine-tuned weights (--model-path) or a LoRA adapter merged in (--adapter)."""
    model_kwargs = {"dtype": args.dtype} if args.dtype else {}
    if args.model_path:
        model_kwargs["model_id"] = args.model_path
    model = load_model(args.model, device=args.device, max_chunk_sec=args.max_chunk_sec,
                       prev_context_chars=args.prev_context_chars, **model_kwargs)
    if args.adapter:
        from peft import PeftModel

        model.model = PeftModel.from_pretrained(model.model, args.adapter).merge_and_unload().eval()
    model.transcribe(np.random.default_rng(0).normal(0, 0.01, 32_000).astype(np.float32))  # warm-up
    return model


def run(model, args, load_s: float = 0.0) -> dict:
    """Transcribe and score the selected manifest items with an already loaded model; returns the summary."""
    model.max_chunk_sec = args.max_chunk_sec
    manifest = Path(args.manifest)
    items = [_as_test_item(json.loads(l)) for l in manifest.read_text().splitlines() if l.strip()]
    if args.categories:
        items = [i for i in items if i["category"] in args.categories]
    if args.ids:
        items = [i for i in items if i["id"] in args.ids]
    if not items:
        raise SystemExit("no items selected")

    run_name = args.run_name or f"{args.model}_{datetime.now():%Y%m%d-%H%M%S}"
    out_dir = ROOT / "results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} items -> {out_dir}")

    results = []
    with (out_dir / "predictions.jsonl").open("w") as f:
        for group in _batches(items, args, manifest.parent):
            wavs = [load_audio(manifest.parent / it["audio"]) for it in group]
            transcripts = model.transcribe_batch(
                wavs,
                languages=[(it["lang"] or it.get("event_lang")) if args.force_language else None for it in group],
                contexts=[_context(it, args) for it in group],
            )
            for it, tr in zip(group, transcripts):
                row = _score_item(it, tr)
                results.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                _print_row(row)

    summary = summarize(results)
    config = {
        "model": args.model, "model_id": getattr(model, "model_id", None), "model_path": args.model_path,
        "adapter": args.adapter, "device": model.device,
        "dtype": str(model.model.dtype).removeprefix("torch."), "max_chunk_sec": args.max_chunk_sec, "prev_context_chars": args.prev_context_chars,
        "use_context": args.use_context, "context_text": args.context_text,
        "force_language": args.force_language, "manifest": str(manifest),
        "n_items": len(results), "load_s": round(load_s, 1), "machine": platform.platform(),
        "processor": platform.processor(), "finished": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    md = render_markdown(summary, results, config)
    (out_dir / "summary.md").write_text(md)
    print("\n" + md)
    return summary


def resummarize(out_dir: Path, manifest: Path) -> None:
    """Re-score saved hypotheses against the current manifest (e.g. after fixing normalization)."""
    items = {json.loads(l)["id"]: json.loads(l) for l in manifest.read_text().splitlines() if l.strip()}
    saved = [json.loads(l) for l in (out_dir / "predictions.jsonl").read_text().splitlines() if l.strip()]
    results = []
    for row in saved:
        if row["id"] not in items:
            continue
        tr = SimpleNamespace(language=row["detected_lang"], text=row["hyp"], audio_s=row["audio_s"],
                             elapsed_s=row["elapsed_s"], rtfx=row["rtfx"],
                             chunks=[SimpleNamespace(**{"prompt": None, "segments": None, "raw": None, **c})
                                     for c in row["chunks"]])
        results.append(_score_item(items[row["id"]], tr))
    config_path = out_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {
        "model": out_dir.name, "device": "?", "dtype": "?", "max_chunk_sec": "?", "prev_context_chars": "?",
        "use_context": "?", "force_language": "?", "machine": platform.platform(),
        "finished": datetime.now().isoformat(timespec="seconds")}
    with (out_dir / "predictions.jsonl").open("w") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(results)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    md = render_markdown(summary, results, config)
    (out_dir / "summary.md").write_text(md)
    print(md)


def _as_test_item(row: dict) -> dict:
    """Synthetic scene manifests (scripts/synth_build.py) score like test items: the scene kind is the category,
    scenes without speech must stay empty and get the event language (en or es, fixed per scene) when forced."""
    if "category" in row:
        return row
    lang = row["lang"] or ("en" if int(hashlib.sha1(row["id"].encode()).hexdigest(), 16) % 2 else "es")
    return {**row, "category": row["kind"], "lang": lang, "reference": row["text"],
            "score_mode": "full" if row["text"] else "empty", "meta": {}}


def _context(item: dict, args) -> str | None:
    parts = [item.get("context") if args.use_context else None, args.context_text]
    return "\n".join(p for p in parts if p) or None


def _batches(items: list[dict], args, base: Path):
    """Short single-chunk clips without running context are batched; everything else goes one by one."""
    short = [i for i in items if i["duration_s"] <= min(30.0, args.max_chunk_sec) and args.prev_context_chars == 0]
    rest = [i for i in items if i not in short]
    for i in range(0, len(short), args.batch_size):
        yield short[i:i + args.batch_size]
    for it in rest:
        yield [it]


def _score_item(it: dict, tr) -> dict:
    lang = it["lang"]
    row = {
        "id": it["id"], "category": it["category"], "lang": lang, "style": it["meta"].get("style"),
        "detected_lang": tr.language, "hyp": tr.text, "ref": it.get("reference"),
        "score_mode": it["score_mode"], "audio_s": round(tr.audio_s, 2), "elapsed_s": round(tr.elapsed_s, 3),
        "rtfx": round(tr.rtfx, 2), "n_chunks": len(tr.chunks), "chunks": [_chunk_dict(c) for c in tr.chunks],
    }
    if it["score_mode"] in ("full", "fit") and normalize(it.get("reference") or "", lang):
        fit = it["score_mode"] == "fit"
        row["metrics"] = score(normalize(it["reference"], lang), normalize(tr.text, lang), fit=fit)
        row["metrics_noacc"] = score(normalize(it["reference"], lang, remove_accents=True),
                                     normalize(tr.text, lang, remove_accents=True), fit=fit)
    elif it["score_mode"] == "empty":
        row["hallucinated_words"] = len(normalize(tr.text, lang).split())
    return row


def _chunk_dict(c) -> dict:
    d = {"offset_s": round(c.offset_s, 2), "text": c.text, "language": c.language}
    for key in ("prompt", "segments", "raw"):  # timestamps and literal model input/output, when available
        if getattr(c, key, None):
            d[key] = getattr(c, key)
    return d


def _primary(row: dict) -> dict | None:
    """Accent-insensitive metrics for Spanish, exact for everything else; None if the item has no reference."""
    m = row.get("metrics_noacc") if row["lang"] == "es" else row.get("metrics")
    return m if m and m["ref_words"] > 0 else None


def summarize(results: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[f"{r['category']}/{r['lang'] or '-'}"].append(r)
        if r.get("style"):
            groups[f"{r['category']}/{r['lang']}/style={r['style']}"].append(r)
    for lang in ("en", "es"):
        scored = [r for r in results if r["lang"] == lang and _primary(r)]
        if scored:
            groups[f"ALL/{lang}"] = scored

    summary = {}
    for key, rows in sorted(groups.items()):
        audio = sum(r["audio_s"] for r in rows)
        elapsed = sum(r["elapsed_s"] for r in rows)
        entry = {"n": len(rows), "audio_min": round(audio / 60, 2), "rtfx": round(audio / elapsed, 1) if elapsed else None}
        scored = [r for r in rows if _primary(r)]
        if scored:
            m = [_primary(r) for r in scored]
            ref_words = sum(x["ref_words"] for x in m)
            entry.update({
                "wer": round(100 * sum(x["errors"] for x in m) / ref_words, 2),
                "cer": round(100 * sum(x["char_errors"] for x in m) / max(1, sum(x["ref_chars"] for x in m)), 2),
                "sub": sum(x["sub"] for x in m), "del": sum(x["del"] for x in m), "ins": sum(x["ins"] for x in m),
                "ref_words": ref_words,
            })
            if rows[0]["lang"] == "es":
                exact = [r["metrics"] for r in scored]
                entry["wer_with_accents"] = round(100 * sum(x["errors"] for x in exact) / sum(x["ref_words"] for x in exact), 2)
        with_lang = [r for r in rows if r["lang"]]
        if with_lang and any(r["detected_lang"] for r in with_lang):  # blank for models that don't report it
            entry["lang_id_acc"] = round(100 * sum(r["detected_lang"] == r["lang"] for r in with_lang) / len(with_lang), 1)
        empty = [r for r in rows if r["score_mode"] == "empty"]
        if empty:
            entry["hallucinated_words"] = sum(r["hallucinated_words"] for r in empty)
        unscored = [r for r in rows if r["score_mode"] == "none"]
        if unscored:  # songs without a reference: an empty transcript means the singing was dropped
            entry["words_output"] = sum(len(normalize(r["hyp"], r["lang"]).split()) for r in unscored)
            entry["empty_outputs"] = sum(not r["hyp"].strip() for r in unscored)
        summary[key] = entry
    return summary


def render_markdown(summary: dict, results: list[dict], config: dict) -> str:
    lines = [
        f"# {config['model']} — max_chunk_sec={config['max_chunk_sec']}, prev_context_chars={config['prev_context_chars']}, "
        f"use_context={config['use_context']}, force_language={config['force_language']}",
        "",
        f"Device: {config['device']} ({config['dtype']}), {config['machine']}. Finished {config['finished']}.",
        "WER/CER in %, micro-averaged over words. Spanish WER/CER ignore accents (column `WER es+acc` keeps them).",
        "",
        "| group | n | audio, min | WER | CER | sub/del/ins | WER es+acc | lang ID, % | RTFx |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, e in summary.items():
        sdi = f"{e['sub']}/{e['del']}/{e['ins']}" if "sub" in e else ""
        wer = e.get("wer", "")
        if "hallucinated_words" in e:
            wer = f"{e['hallucinated_words']} words output (expected 0)"
        elif "words_output" in e:
            wer = f"{e['words_output']} words output, {e['empty_outputs']} empty"
        lines.append(f"| {key} | {e['n']} | {e['audio_min']} | {wer} | {e.get('cer', '')} | {sdi} | "
                     f"{e.get('wer_with_accents', '')} | {e.get('lang_id_acc', '')} | {e['rtfx']} |")
    lines += ["", "## Per item", "", "| id | lang → detected | WER | RTFx | hypothesis (start) |", "|---|---|---|---|---|"]
    for r in results:
        m = _primary(r)
        wer = f"{100 * m['wer']:.1f}" if m and m["wer"] is not None else (
            f"{r['hallucinated_words']} words" if "hallucinated_words" in r else "—")
        hyp = r["hyp"].replace("|", "/").replace("\n", " ")
        lines.append(f"| {r['id']} | {r['lang'] or '-'} → {r['detected_lang'] or '-'} | {wer} | {r['rtfx']} | "
                     f"{hyp[:110]}{'…' if len(hyp) > 110 else ''} |")
    return "\n".join(lines) + "\n"


def _print_row(row: dict) -> None:
    m = _primary(row)
    wer = f"WER {100 * m['wer']:5.1f}%" if m and m["wer"] is not None else (
        f"{row.get('hallucinated_words', '-')} words" if row["score_mode"] == "empty" else "no ref   ")
    print(f"  {row['id']:<46} {row['lang'] or '-'}→{row['detected_lang'] or '-':<3} {wer}  "
          f"RTFx {row['rtfx']:6.1f}  | {row['hyp'][:70]}", flush=True)


if __name__ == "__main__":
    main()
