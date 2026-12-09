---
license: apache-2.0
language:
- en
- es
base_model: Qwen/Qwen3-ASR-1.7B-hf
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- speech-recognition
- asr
- church
- worship
- sermon
- christian
- singing
- lyrics
- live-captions
- qwen3-asr
- glossa
---

# Glossa Worship ASR 1.7B

**Speech recognition built for church services: sermons, Scripture reading and worship songs. It stays silent while the band plays.**

From **Glossa Lab**, the research team behind [Glossa](https://glossa.live/?utm_source=huggingface&utm_medium=referral&utm_campaign=glossa_lab), live AI translation for churches and events.

[Code and benchmarks on GitHub](https://github.com/Glossa-live/glossa-songs-model) · [How we built it](https://github.com/Glossa-live/glossa-songs-model/blob/main/docs/how-we-built-it.md) · [Try Glossa](https://glossa.live/?utm_source=huggingface&utm_medium=referral&utm_campaign=glossa_lab)

## What it does

A fine-tune of [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) for the audio of a church service:

- **Transcribes sung worship lyrics** over a band and reverb.
- **Writes nothing on instrumentals.** On a worship backing track with no voice, the base model invented 75 words in live mode; this model invents none.
- **Holds up on short live pieces** (5 seconds) without guessing how the speaker's sentence ends.
- **Sermons and Scripture** in English and Spanish, with optional context (church name, passage, names).

It is the recognition model behind Glossa's live translation.

## Results

Against the base model, live mode (5-second pieces, language set). Word error rate, lower is better:

| | Qwen3-ASR-1.7B | Glossa Worship ASR |
|---|---|---|
| Speech, EN / ES | 15.1% / 11.4% | **11.5% / 8.3%** |
| 40 songs (Jam-ALT), EN / ES | 39.0% / 32.1% | **29.2% / 23.4%** |
| Invented words, 12 instrumentals (30-second windows) | 181 | **0** |

On public recordings of real church services, run through Glossa's live captioning service in real time: sermons 4.6% (English) and 9.4% (Spanish), live worship songs 40.1% (Spanish); final captions arrive in 0.46 s (median).

Base-model comparisons were measured with the LoRA adapter applied in bfloat16; the merged weights published here give 11.6% / 8.2% on the first row, and other differences are of the same size.

Full tables and method: [benchmarks](https://github.com/Glossa-live/glossa-songs-model/blob/main/docs/benchmarks.md).

## Usage

Needs `transformers` 5.13 or newer.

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

Context goes in `prompt=["Iglesia Vida Nueva, Romanos 8"]`: earlier text, names or the Bible passage. The model was trained to use context for words and names without copying it. Leave out `language` to auto-detect; on music without speech, both modes return an empty transcript. For whole recordings, use `scripts/transcribe.py` from the [GitHub repo](https://github.com/Glossa-live/glossa-songs-model): it cuts audio into 30-second windows and carries context forward.

## Limitations

- **Keep windows at 30 seconds or shorter.** On a five-minute window of singing, the model can loop on a repeated line.
- **English and Spanish only** have been tuned and measured. The base model covers 52 languages; the others are untested.
- **Singing is still hard.** Lyrics error rates stay between 18% and 40%. Much of the training singing was generated, which is no full substitute for real congregations.
- **Wordless singing** ("oh-oh", "a-a-a") is transcribed as empty, by design.
- **Small benchmark.** The church-service results cover 12 excerpts from 6 services plus 2 live songs. Their reference transcripts were made by an audio language model, not by hand.
- **Possible overlap.** The four English talks in the test set are VoxPopuli test utterances, and other parts of the same parliament sessions were in the training corpora. A Spanish Bible reader may also appear in Multilingual LibriSpeech. Scores on those items may be slightly optimistic.

## Training

- LoRA rank 32 on every linear layer of the language model (35M parameters), audio encoder frozen, merged into the weights.
- 192 hours, 2 epochs, learning rate 1e-4 with cosine decay, 80 minutes on one NVIDIA RTX PRO 6000.
- Language given or auto-detected at random. Context from earlier passages appears in the system prompt for half of the examples.

### Training data

Most of the audio was generated with open models, and every label was kept only where the base model heard exactly the intended words:

| Source | License |
|---|---|
| Song lyrics and speech texts: Qwen3-30B-A3B-Instruct-2507 | Apache-2.0 |
| Speech: Qwen3-TTS-12Hz-1.7B (Base and VoiceDesign) | Apache-2.0 |
| Songs, backing tracks, wordless vocals: ACE-Step 1.5 | MIT |
| Common Voice 17 (EN, ES), via the CC0 mirror `fixie-ai/common_voice_17_0` | CC0-1.0 |
| VoxPopuli (EN, ES) | CC0-1.0 |
| LibriSpeech train-clean-100 | CC BY 4.0 |
| Multilingual LibriSpeech (ES) | CC BY 4.0 |
| FLEURS (es_419) | CC BY 4.0 |
| MUSAN music and noise (D. Snyder, G. Chen, D. Povey, arXiv:1510.08484); tracks under no-derivatives or non-commercial terms left out | CC BY 4.0; per-track CC BY, CC BY-SA or public domain |
| RIRS_NOISES room impulse responses (T. Ko et al., ICASSP 2017) | Apache-2.0 |

No copyrighted worship recordings were used for training.

## License

Apache-2.0, like the base model.

## About Glossa Lab

Glossa Lab builds the speech, translation and voice models behind [Glossa](https://glossa.live/?utm_source=huggingface&utm_medium=referral&utm_campaign=glossa_lab). Glossa gives churches and events live AI translation: listeners hear a natural voice or read captions on their own phone, in 100+ languages, with no app and no headsets.
