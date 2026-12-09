# Benchmarks

All word error rates (WER) are computed after normalisation: case, punctuation, and numbers written as words. For Spanish, accents are ignored, because the sources mark them inconsistently. Lower is better.

"Invented words" counts the words a model writes on audio that has no words: instrumental backing tracks and intros. For live captions and translation, a model should output nothing there.

## 1. Real church services, live

Glossa's live captioning service runs this model with voice-activity detection, phrase endpointing and context from earlier phrases. Setup:

- each recording was streamed into the service in real time (1x speed), in 100 ms frames;
- `endpointing=300`, interim results on, language set;
- latency is measured from sending the last byte of audio a message covers to receiving that message (final results include the end-of-phrase pause).

The recordings are public church services from archive.org. Reference transcripts were made by an audio language model and were not checked by hand.

| Recording | Language | WER |
|---|---|---|
| Lighthouse Baptist Church, Sunday service 2009, excerpt 5 | EN | 6.3% |
| Lighthouse Baptist Church, excerpt 20 | EN | 5.0% |
| Lighthouse Baptist Church, excerpt 33 | EN | 5.5% |
| Cathedral of Praise, Evansville, evening worship 2010, excerpt 10 | EN | 1.4% |
| Cathedral of Praise, excerpt 60 | EN | 4.0% |
| Millian Memorial UMC, sermon 2014 | EN | 5.4% |
| IMO, Culto de Adoración 2012, excerpt 10 | ES | 3.5% |
| IMO, excerpt 50 | ES | 27.7% |
| IMO, excerpt 100 | ES | 16.4% |
| Iglesia Esmirna Morelia, servicio 2020, excerpt 3 | ES | 1.5% |
| Iglesia Esmirna Morelia, excerpt 18 | ES | 2.8% |
| First Presbyterian Church of Brooklyn, sermon in Spanish 2023 | ES | 3.7% |
| Iglesia en Suanzes, live worship: *Cuán grande es mi Dios* | ES, sung | 51.5% |
| Iglesia en Suanzes, live worship: *Digno es el Cordero* | ES, sung | 27.7% |

| Totals | |
|---|---|
| WER, English speech | 4.6% |
| WER, Spanish speech | 9.4% |
| WER, live worship singing | 40.1% |
| Interim results latency, median / 90th percentile | 239 / 357 ms |
| Final results latency, median / 90th percentile | 461 / 825 ms |

## 2. Against the base model, Qwen3-ASR-1.7B

The test set is about 70 minutes of real audio. Rebuild it with `scripts/build_testset.py`; sources and licenses are in [`data/testset/SOURCES.md`](../data/testset/SOURCES.md).

| Category | What it checks | Source |
|---|---|---|
| Scripture reading | KJV and Reina-Valera 1909, Biblical names, long recordings | LibriVox |
| Public speaking | talks and speeches | VoxPopuli (EN), TEDx (ES) |
| Songs | songs with verified lyrics | Jam-ALT (EN/ES) |
| Worship songs | Spanish *alabanza*, no reference transcript | archive.org |
| Instrumental | backing tracks with no voice: the model must stay silent | archive.org |
| Expressive | whisper, laughter, sadness, singing | Expresso (EN) |

An extended set adds 40 Jam-ALT songs in English and Spanish and 12 church backing tracks.

Language set, results by window length:

| Window | What | Qwen3-ASR-1.7B | Glossa Worship ASR |
|---|---|---|---|
| 5 s pieces (live) | all speech, EN / ES | 15.1% / 11.4% | **11.5% / 8.3%** |
| 5 s pieces | Spanish talks (TEDx) | 9.9% | 9.9% |
| 5 s pieces | songs, EN / ES (6 songs) | 44.0% / 27.6% | **32.8% / 18.5%** |
| 5 s pieces | 40 Jam-ALT songs, EN / ES | 39.0% / 32.1% | **29.2% / 23.4%** |
| 5 s pieces | instrumental, invented words | 75 | **0** |
| 30 s windows | all speech, EN / ES | 9.6% / 5.6% | 9.7% / 5.6% |
| 30 s windows | 40 Jam-ALT songs, EN / ES | 24.3% / 17.1% | 24.4% / 18.5% |
| 30 s windows | 12 instrumentals, invented words | 181 | **0** |
| whole recordings | all speech, EN / ES | 8.5% / 5.3% | 9.0% / 5.3% |

What this shows:

- **Live mode is where the model gains most.** On 5-second pieces, speech is 3 to 3.5 points better and songs 9 to 11 points better, and the model invents no words on instrumentals.
- **On 30-second windows**, speech and songs are level with the base model (Spanish songs 1.4 points worse), and invented words on instrumentals drop from 181 to 0.
- **Do not feed it five-minute windows.** On a whole recording of a song with vocals, the model looped on one line about 800 times. Use windows of 30 seconds or shorter.

## Reproduce

```bash
.venv/bin/python scripts/build_testset.py
.venv/bin/python scripts/build_testset_ext.py      # 40 songs + 12 backing tracks
.venv/bin/python scripts/evaluate.py --model glossa-worship-asr --force-language --max-chunk-sec 5  --run-name glossa_rt5
.venv/bin/python scripts/evaluate.py --model glossa-worship-asr --force-language --max-chunk-sec 30 --run-name glossa_w30
.venv/bin/python scripts/evaluate.py --model qwen3-asr-1.7b   --force-language --max-chunk-sec 5  --run-name base_rt5
```

Results land in `results/<run-name>/summary.md`. Several test sources are licensed for non-commercial use or without derivatives (see `SOURCES.md`): use them for evaluation only, and do not redistribute the audio.
