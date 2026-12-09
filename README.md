# Glossa Worship ASR

**Speech recognition built for church services: sermons, Scripture reading and worship songs. It stays silent while the band plays.**

From **Glossa Lab**, the research team behind [Glossa](https://glossa.live/?utm_source=github&utm_medium=referral&utm_campaign=glossa_lab), live AI translation for churches and events.

[Model on Hugging Face](https://huggingface.co/glossa-live/glossa-worship-asr-1.7b) · [Benchmarks](docs/benchmarks.md) · [How we built it](docs/how-we-built-it.md) · [Try Glossa](https://glossa.live/?utm_source=github&utm_medium=referral&utm_campaign=glossa_lab)

---

## Why a model for church services

General speech recognition is tuned for meetings, podcasts and phone calls. A Sunday service is different:

- **Worship songs.** Sung lyrics, held notes, reverb and a full band. Most engines drop the words or give up.
- **Instrumentals.** Off-the-shelf models "hear" words in a backing track and type invented lyrics. In live captions or translation, that is the worst kind of error.
- **Live pieces.** Real-time captions cut audio into a few seconds at a time. Short pieces push models into guessing how a sentence ends.
- **Scripture and names.** Biblical names, quotations and preaching cadence in English and Spanish.

Glossa Worship ASR is [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) fine-tuned on 192 hours of church-like audio. It is the recognition model behind Glossa's live translation.

## Results

Against the base model it was built on, in live mode (5-second pieces, language set). Word error rate, lower is better:

| | Qwen3-ASR-1.7B | Glossa Worship ASR |
|---|---|---|
| Speech, EN / ES | 15.1% / 11.4% | **11.5% / 8.3%** |
| Songs (40 songs, Jam-ALT), EN / ES | 39.0% / 32.1% | **29.2% / 23.4%** |
| Invented words on an instrumental track | 75 | **0** |
| Invented words on 12 instrumentals (30-second windows) | 181 | **0** |

On public recordings of real church services, run through Glossa's live captioning service in real time:

| | Glossa Worship ASR |
|---|---|
| Sermons, English | 4.6% |
| Sermons, Spanish | 9.4% |
| Live worship songs, Spanish | 40.1% |
| Final caption latency, median / 90th percentile | 0.46 s / 0.83 s |

Method, test sets and the full tables: [docs/benchmarks.md](docs/benchmarks.md).

## Quick start

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python scripts/transcribe.py sermon.mp3 --language en
.venv/bin/python scripts/transcribe.py servicio.mp3 --language es --context "Iglesia Vida Nueva, Romanos 8"
```

Needs `ffmpeg` on PATH. Runs on CUDA, Apple Silicon (MPS) or CPU.

Or straight from `transformers` (5.13 or newer):

```python
import librosa
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

model_id = "glossa-live/glossa-worship-asr-1.7b"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()

audio, _ = librosa.load("worship.wav", sr=16000, mono=True, duration=30)   # 30 seconds or shorter
inputs = processor.apply_transcription_request(audio=[audio], language=["en"]).to(model.device, model.dtype)
out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
print(processor.decode(out[:, inputs["input_ids"].shape[1]:], return_format="parsed")[0]["transcription"])
```

**Keep audio windows at 30 seconds or shorter.** On a full five-minute window of singing, the model can loop on a repeated line. Glossa's live service feeds it phrases of up to 20 seconds. `scripts/transcribe.py` cuts at 30 seconds by default.

## Benchmark it yourself

```bash
.venv/bin/python scripts/build_testset.py          # ~70 min of public test audio, sources in data/testset/SOURCES.md
.venv/bin/python scripts/evaluate.py --model glossa-worship-asr --force-language --max-chunk-sec 5 --run-name glossa_rt5
.venv/bin/python scripts/evaluate.py --model qwen3-asr-1.7b   --force-language --max-chunk-sec 5 --run-name base_rt5
```

`evaluate.py` also runs Whisper large-v3-turbo and Parakeet TDT 0.6B v3 for comparison. Scores are WER after normalisation (case, punctuation, numbers as words). For Spanish, accents are ignored.

## Limitations

- **Languages:** tuned and tested on English and Spanish. The base model covers 52 languages; we have not measured the others.
- **Long windows:** see above. Use windows of 30 seconds or shorter.
- **Singing is still hard:** lyrics error rates stay between 18% and 40%. Much of the singing in training was generated, and generated singing is not a full substitute for real worship recordings.
- **Benchmark size:** the church-service results cover 12 excerpts from 6 services plus 2 live songs. Their reference transcripts were made by an audio language model, not by hand.

## License

Code and model weights: Apache-2.0. The base model, Qwen3-ASR-1.7B, is Apache-2.0. Training data sources and their licenses are listed in the [model card](huggingface/README.md#training-data).

## About Glossa Lab

Glossa Lab builds the speech, translation and voice models behind [Glossa](https://glossa.live/?utm_source=github&utm_medium=referral&utm_campaign=glossa_lab). Glossa gives churches and events live AI translation: listeners hear a natural voice or read captions on their own phone, in 100+ languages, with no app and no headsets.
