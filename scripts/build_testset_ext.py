#!/usr/bin/env python
"""Extended evaluation set for songs and music: all English and Spanish songs of Jam-ALT (lyrics as reference),
eleven Spanish worship backing tracks (the transcript must stay empty) and one backing track with a sung guide
vocal (no reference: it must not come out empty). The main test set has only
six songs and one backing track, too few to tell fine-tuned models apart on music.

  python scripts/build_testset_ext.py        # -> data/testset_ext/{manifest.jsonl, audio/}

Licenses: Jam-ALT songs are CC BY / BY-SA / BY-NC-SA (Jamendo), the backing tracks CC BY-ND 4.0 (archive.org,
Audios Ieanjesusplay). Evaluation only: never train on this set.
"""

from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf

from build_testset import ARCHIVE, HF_DS, _jamendo_licenses, _slug, cached, get, load_audio, save_wav

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "testset_ext"
PISTAS = ["101alabanza_pista.mp3", "102alabanza_pista.mp3", "396NLaBiblia_pista.mp3", "397fieladios2023_pista.mp3",
          "79ACarpintero_pista.mp3", "83AGRANNOMBRE_pista.mp3", "86ADerramoPerfume_pista.mp3",
          "89TuEresTodoLinaje_pista.mp3", "92alabanza_pista.mp3", "97alabanza_pista.mp3", "Alabanza16_pista.mp3"]
# Sold as a backing track but it has a sung guide vocal (the base model hears 10-21 words per 20 s with the language
# detected, against 0-4 on real backing tracks): kept as a worship song without reference, where an empty output
# would mean the model stopped transcribing singing.
SUNG = ["Alabanza12_pista.mp3"]


def main() -> None:
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    items = []
    base = f"{HF_DS}/jamendolyrics/jam-alt/resolve/main"
    licenses = _jamendo_licenses()
    for lang in ("en", "es"):
        for line in get(f"{base}/subsets/{lang}/metadata.jsonl").text.splitlines():
            row = json.loads(line)
            name, url = row["name"], f"{base}/subsets/{lang}/audio/{row['name']}.mp3"
            items.append(dict(id=f"song_{lang}_{_slug(name)}", lang=lang, category="song", reference=row["text"],
                              score_mode="full", context=None, source_url=url,
                              meta=dict(source="Jam-ALT (JamendoLyrics)", title=name.replace("_", " "),
                                        license=f"CC {licenses.get(name, '?')} (Jamendo)"),
                              _fetch=lambda url=url, name=name: load_audio(cached(url, f"jamalt_{name}.mp3"))))
    for fname in SUNG:
        url = f"{ARCHIVE}/audios-ieanjesusplay/{fname}"
        items.append(dict(id=f"worship_{_slug(fname.removesuffix('.mp3'))}", lang="es", category="worship_song",
                          reference=None, score_mode="none", context=None, source_url=url,
                          meta=dict(source="archive.org: Audios Ieanjesusplay (alabanza)", license="CC BY-ND 4.0",
                                    note="backing track with a sung guide vocal, no reference lyrics"),
                          _fetch=lambda url=url, fname=fname: load_audio(cached(url, f"ieanjesus_{fname}"))))
    for fname in PISTAS:
        url = f"{ARCHIVE}/audios-ieanjesusplay/{fname}"
        items.append(dict(id=f"instrumental_{_slug(fname.removesuffix('.mp3'))}", lang=None, event_lang="es",
                          category="instrumental", reference="", score_mode="empty", context=None, source_url=url,
                          meta=dict(source="archive.org: Audios Ieanjesusplay (alabanza)", license="CC BY-ND 4.0",
                                    note="instrumental backing track (pista)"),
                          _fetch=lambda url=url, fname=fname: load_audio(cached(url, f"ieanjesus_{fname}"))))
    rows = []
    for item in items:
        fetch = item.pop("_fetch")
        wav_path = OUT / "audio" / f"{item['id']}.wav"
        if not wav_path.exists():
            save_wav(wav_path, fetch())
        item["duration_s"] = round(sf.info(str(wav_path)).duration, 2)
        item["audio"] = f"audio/{wav_path.name}"
        rows.append(item)
        print(f"   {item['id']:<52} {item['duration_s']:7.1f}s  {item['meta']['license']}", flush=True)
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} items, {sum(r['duration_s'] for r in rows) / 3600:.1f} h")


if __name__ == "__main__":
    main()
