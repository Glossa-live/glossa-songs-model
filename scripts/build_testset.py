#!/usr/bin/env python
"""Download and assemble a small EN/ES test set for the Glossa use case (churches and events).

Categories:
  bible_read     LibriVox Bible readings (KJV / Reina-Valera 1909), public domain, exact reference text
  speech_event   public speaking: European Parliament (VoxPopuli, EN) and TEDx talks (CIEMPIESS, ES)
  song           pop/rock/folk songs with verified lyrics (Jam-ALT benchmark, EN/ES)
  worship_song   Spanish church worship songs (alabanza), no reference: qualitative check only
  instrumental   worship backing track without vocals: the model should output nothing
  expressive     acted speech in labeled styles: whisper, happy, laughing, sad... (Expresso, EN)

Output: data/testset/audio/*.wav (16 kHz mono), data/testset/manifest.jsonl, data/testset/SOURCES.md.
Re-running skips audio that already exists.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from stt_lab import SAMPLE_RATE
from stt_lab.audio import load_audio, save_wav

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "testset"
CACHE = ROOT / "data" / "cache"
ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_DS = "https://huggingface.co/datasets"
ARCHIVE = "https://archive.org/download"

session = requests.Session()
session.headers["User-Agent"] = "stt-lab-testset-builder/0.1"


def get(url: str, *, params: dict | None = None, retries: int = 4) -> requests.Response:
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=180)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def cached(url: str, name: str) -> Path:
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(url).content)
    return path


def hf_rows(dataset: str, config: str, split: str, offset: int, length: int = 100) -> list[dict]:
    r = get(ROWS_API, params={"dataset": dataset, "config": config, "split": split,
                              "offset": offset, "length": length})
    return [x["row"] for x in r.json()["rows"]]


# ---------------------------------------------------------------- Bible (LibriVox + eBible.org texts)

BIBLE_TEXTS = {
    "kjv": ("https://ebible.org/Scriptures/eng-kjv_vpl.zip", "eng-kjv_vpl.txt"),
    "rv1909": ("https://ebible.org/Scriptures/spaRV1909_vpl.zip", "spaRV1909_vpl.txt"),
}

BIBLE_ITEMS = [
    dict(id="bible_en_luke15-16", lang="en", text="kjv", book="LUK", chapters=[15, 16],
         archive_id="bible_kjv_nt_03_luke_0812_librivox", file="luke_15-16_kjv_64kb.mp3",
         title="Luke 15-16 (King James Version)",
         context="Bible reading: the Gospel of Luke, chapters 15 and 16, King James Version."),
    dict(id="bible_es_mateo05", lang="es", text="rv1909", book="MAT", chapters=[5],
         archive_id="biblereinavaleramateo_1604_librivox", file="mateo_05_rva_64kb.mp3",
         title="Mateo 5 (Reina-Valera 1909)",
         context="Lectura bíblica: Evangelio según San Mateo, capítulo 5, Reina-Valera 1909."),
    dict(id="bible_es_mateo06", lang="es", text="rv1909", book="MAT", chapters=[6],
         archive_id="biblereinavaleramateo_1604_librivox", file="mateo_06_rva_64kb.mp3",
         title="Mateo 6 (Reina-Valera 1909)",
         context="Lectura bíblica: Evangelio según San Mateo, capítulo 6, Reina-Valera 1909."),
]


def bible_verses(text_key: str) -> dict[tuple[str, int], list[str]]:
    url, member = BIBLE_TEXTS[text_key]
    zpath = cached(url, f"{text_key}_vpl.zip")
    verses: dict[tuple[str, int], list[str]] = {}
    with zipfile.ZipFile(zpath) as z:
        for line in z.read(member).decode("utf-8").splitlines():
            m = re.match(r"^([1-3A-Z]{3}) (\d+):(\d+) (.*)$", line.strip())
            if m:
                verse = m.group(4).replace("¶", " ")
                verse = re.sub(r"\[([^\]]*)\]", r"\1", verse)  # KJV marks translator-added words with []
                verses.setdefault((m.group(1), int(m.group(2))), []).append(" ".join(verse.split()))
    return verses


def build_bible() -> list[dict]:
    items, texts = [], {}
    for spec in BIBLE_ITEMS:
        verses = texts.setdefault(spec["text"], bible_verses(spec["text"]))
        reference = " ".join(" ".join(verses[(spec["book"], c)]) for c in spec["chapters"])
        url = f"{ARCHIVE}/{spec['archive_id']}/{spec['file']}"
        items.append(dict(
            id=spec["id"], lang=spec["lang"], category="bible_read", reference=reference,
            score_mode="fit",  # recording has a spoken LibriVox intro/outro that is not in the text
            context=spec["context"], source_url=url,
            meta=dict(title=spec["title"], source="LibriVox", license="Public domain",
                      text_source="eBible.org " + spec["text"].upper()),
            _fetch=lambda url=url: load_audio(cached(url, Path(url).name)),
        ))
    return items


# ---------------------------------------------------------------- Public speaking

def build_voxpopuli_en(n: int = 4) -> list[dict]:
    """European Parliament speeches (rows are sorted by duration, longest first)."""
    rows = hf_rows("hf-audio/open-asr-leaderboard", "voxpopuli", "test", offset=20, length=100)
    items, sessions = [], set()
    for row in rows:
        session_id = row["id"].split("_")[0]
        if not 20 <= float(row["audio_length_s"]) <= 40 or session_id in sessions:
            continue
        sessions.add(session_id)
        src = row["audio"][0]["src"]
        items.append(dict(
            id=f"event_en_voxpopuli_{len(items) + 1}", lang="en", category="speech_event",
            reference=row["text"], score_mode="full", context="European Parliament plenary debate.",
            source_url=f"{HF_DS}/hf-audio/open-asr-leaderboard (voxpopuli/test id={row['id']})",
            meta=dict(source="VoxPopuli (European Parliament)", license="CC0", utt_id=row["id"]),
            _fetch=lambda src=src: _decode_bytes(get(src).content),
        ))
        if len(items) == n:
            break
    return items


def build_tedx_es(offsets=(1000, 6000), n_segments: int = 10) -> list[dict]:
    """TEDx talks in Spanish: ~10 consecutive segments of one talk joined into a ~1 min passage."""
    items = []
    for offset in offsets:
        rows = hf_rows("ciempiess/tedx_spanish", "tedx_spanish", "train", offset=offset, length=100)
        by_speaker: dict[str, list[dict]] = {}
        for row in rows:
            by_speaker.setdefault(row["speaker_id"], []).append(row)
        speaker, segs = max(by_speaker.items(), key=lambda kv: len(kv[1]))
        segs = sorted(segs, key=lambda r: int(r["audio_id"].rsplit("_", 1)[1]))[:n_segments]
        reference = " ".join(s["normalized_text"] for s in segs)
        srcs = [s["audio"][0]["src"] for s in segs]
        items.append(dict(
            id=f"event_es_tedx_{speaker}", lang="es", category="speech_event", reference=reference,
            score_mode="full", context="Charla TEDx en español.",
            source_url=f"{HF_DS}/ciempiess/tedx_spanish (speaker {speaker})",
            meta=dict(source="TEDx Spanish corpus (CIEMPIESS)", license="CC BY-NC-ND 4.0",
                      segments=[s["audio_id"] for s in segs], gender=segs[0]["gender"],
                      note="reference is lowercase with inconsistent accents: score Spanish without accents"),
            _fetch=lambda srcs=srcs: _join([_decode_bytes(get(s).content) for s in srcs], gap_s=0.3),
        ))
    return items


# ---------------------------------------------------------------- Songs (Jam-ALT)

JAMALT_SONGS = {
    "en": ["Lower_Loveday_-_Is_It_Right_", "Rxbyn_-_Bad_Side", "Avercage_-_Embers"],
    "es": ["Esencia_-_NandoMalo_", "Palabras_-_Javier_Gomez_Bello", "Te_Recuerdo_-_Wilson_Way"],
}


def build_jamalt() -> list[dict]:
    base = f"{HF_DS}/jamendolyrics/jam-alt/resolve/main"
    licenses = _jamendo_licenses()
    items = []
    for lang, names in JAMALT_SONGS.items():
        meta = {}
        for line in get(f"{base}/subsets/{lang}/metadata.jsonl").text.splitlines():
            row = json.loads(line)
            meta[row["name"]] = row
        for name in names:
            url = f"{base}/subsets/{lang}/audio/{name}.mp3"
            artist_title = name.replace("_", " ")
            items.append(dict(
                id=f"song_{lang}_{_slug(name)}", lang=lang, category="song",
                reference=meta[name]["text"], score_mode="full", context=None, source_url=url,
                meta=dict(source="Jam-ALT (JamendoLyrics)", title=artist_title,
                          license=f"CC {licenses.get(name, '?')} (Jamendo)"),
                _fetch=lambda url=url, name=name: load_audio(cached(url, f"jamalt_{name}.mp3")),
            ))
    return items


def _jamendo_licenses() -> dict[str, str]:
    import csv

    text = get(f"{HF_DS}/morgangautho/jamendolyrics/resolve/main/JamendoLyrics.csv").text
    return {r["Filepath"].rsplit(".", 1)[0]: r["LicenseType"].replace("CC", "").strip()
            for r in csv.DictReader(io.StringIO(text))}


# ---------------------------------------------------------------- Spanish worship (archive.org)

WORSHIP = [
    ("worship_es_alabanza100", "worship_song", "100alabanza.mp3", "none"),
    ("worship_es_ni_cielo_ni_tierra", "worship_song", "390CNiCieloniTierra.mp3", "none"),
    ("instrumental_alabanza100_pista", "instrumental", "100alabanza_pista.mp3", "empty"),
]


def build_worship() -> list[dict]:
    items = []
    for item_id, category, fname, mode in WORSHIP:
        url = f"{ARCHIVE}/audios-ieanjesusplay/{fname}"
        items.append(dict(
            id=item_id, lang="es" if category == "worship_song" else None, category=category,
            event_lang="es",  # a Spanish service: the language Glossa would force on the backing track
            reference=None if mode == "none" else "", score_mode=mode, context=None, source_url=url,
            meta=dict(source="archive.org: Audios Ieanjesusplay (alabanza)", license="CC BY-ND 4.0",
                      note="no reference lyrics" if mode == "none" else "instrumental backing track (pista)"),
            _fetch=lambda url=url, fname=fname: load_audio(cached(url, f"ieanjesus_{fname}")),
        ))
    return items


# ---------------------------------------------------------------- Expressive speech (Expresso)

EXPRESSO_STYLES = {"whisper": 3, "happy": 3, "laughing": 3, "sad": 3, "emphasis": 3,
                   "confused": 3, "default": 3, "enunciated": 2, "singing": 2}


def build_expresso() -> list[dict]:
    index = _expresso_index()
    items = []
    for style, count in EXPRESSO_STYLES.items():
        candidates = [r for r in index if r["style"] == style]
        speakers = sorted({r["speaker_id"] for r in candidates})
        picks = []
        for k in range(count):  # spread picks over speakers, skip the first utterances of each block
            spk_rows = [r for r in candidates if r["speaker_id"] == speakers[k % len(speakers)]]
            picks.append(spk_rows[min(len(spk_rows) - 1, 7 + 13 * (k // len(speakers)))])
        for r in picks:
            row = hf_rows("ylacombe/expresso", "read", "train", offset=r["offset"], length=1)[0]
            # "<singing>" is a placeholder, and all-caps strings like "EP, *HDR.*" are spelled acronyms:
            # neither is a usable word-level reference, so try the following utterances of the block.
            for step in range(1, 6):
                if style == "singing" or re.search(r"[a-z]", row["text"]):
                    break
                row = hf_rows("ylacombe/expresso", "read", "train", offset=r["offset"] + step, length=1)[0]
            has_ref = bool(re.sub(r"<[^>]*>", "", row["text"]).strip())  # "<laugh> Nice." keeps its tags
            src = row["audio"][0]["src"]
            items.append(dict(
                id=f"expressive_en_{row['id']}", lang="en", category="expressive",
                reference=row["text"] if has_ref else None, score_mode="full" if has_ref else "none", context=None,
                source_url=f"{HF_DS}/ylacombe/expresso (read, id={row['id']})",
                meta=dict(source="Expresso (Meta)", license="CC BY-NC 4.0", style=style,
                          speaker=row["speaker_id"]),
                _fetch=lambda src=src: _decode_bytes(get(src).content),
            ))
    return items


def _expresso_index() -> list[dict]:
    path = CACHE / "expresso_read_index.json"
    if path.exists():
        return json.loads(path.read_text())
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    index, offset = [], 0
    for f in sorted(fs.glob("datasets/ylacombe/expresso/read/*.parquet")):
        table = pq.read_table(fs.open(f), columns=["id", "style", "speaker_id"]).to_pylist()
        for i, row in enumerate(table):
            index.append({**row, "offset": offset + i})
        offset += len(table)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index))
    return index


# ---------------------------------------------------------------- helpers

def _decode_bytes(data: bytes) -> np.ndarray:
    tmp = CACHE / "_tmp_decode"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(data)
    try:
        return load_audio(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _join(wavs: list[np.ndarray], gap_s: float) -> np.ndarray:
    gap = np.zeros(int(gap_s * SAMPLE_RATE), dtype=np.float32)
    parts = []
    for w in wavs:
        parts += [w, gap]
    return np.concatenate(parts[:-1])


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]


BUILDERS = {
    "bible": build_bible, "voxpopuli": build_voxpopuli_en, "tedx": build_tedx_es,
    "songs": build_jamalt, "worship": build_worship, "expresso": build_expresso,
}
# id prefixes produced by each builder: rebuilding a source replaces all of its previous items
ID_PREFIXES = {
    "bible": ("bible_",), "voxpopuli": ("event_en_voxpopuli",), "tedx": ("event_es_tedx",),
    "songs": ("song_",), "worship": ("worship_", "instrumental_"), "expresso": ("expressive_",),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(BUILDERS), help="build only these sources")
    args = ap.parse_args()

    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.jsonl"
    existing = {}
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            row = json.loads(line)
            existing[row["id"]] = row

    for name in args.only or list(BUILDERS):
        print(f"== {name}")
        stale = {k for k in existing if k.startswith(ID_PREFIXES[name])}
        for item in BUILDERS[name]():
            stale.discard(item["id"])
            fetch = item.pop("_fetch")
            wav_path = OUT / "audio" / f"{item['id']}.wav"
            if not wav_path.exists():
                save_wav(wav_path, fetch())
            item["duration_s"] = round(sf.info(str(wav_path)).duration, 2)
            item["audio"] = f"audio/{wav_path.name}"
            existing[item["id"]] = item
            print(f"   {item['id']:<48} {item['duration_s']:7.1f}s  {item['meta']['license']}")
        for item_id in stale:
            del existing[item_id]
            (OUT / "audio" / f"{item_id}.wav").unlink(missing_ok=True)
            print(f"   removed stale {item_id}")

    rows = sorted(existing.values(), key=lambda r: (r["category"], r["lang"] or "", r["id"]))
    with manifest_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    total = sum(r["duration_s"] for r in rows)
    print(f"\n{len(rows)} items, {total / 60:.1f} min of audio -> {manifest_path.relative_to(ROOT)}")
    _write_sources(rows)


def _write_sources(rows: list[dict]) -> None:
    lines = [
        "# Test set sources and licenses",
        "",
        "Internal evaluation only. Several sources are non-commercial (NC) or no-derivatives (ND):",
        "do not redistribute this audio and do not use NC/ND items to train models for commercial use.",
        "",
        "| id | category | lang | duration, s | source | license | url |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['id']} | {r['category']} | {r['lang'] or '-'} | {r['duration_s']} | "
                     f"{r['meta']['source']} | {r['meta']['license']} | {r['source_url']} |")
    (OUT / "SOURCES.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
