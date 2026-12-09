# How we built Glossa Worship ASR

Glossa translates church services live. Every translated word starts as recognised speech, so recognition errors become translation errors. The errors that hurt most in church are particular to it:

1. **Invented lyrics on instrumentals.** The base model typed 1,926 words over a single worship backing track with no voice in it. Listeners then got a "translation" of a song no one sang.
2. **Sung words lost.** Over a band and a reverberant hall, general models miss much of what is sung.
3. **Short live pieces.** Live captions need decisions every few seconds, and short pieces make models guess.

We had no large set of labelled church recordings, so we generated one.

## Data: 192 hours of church-like audio

All generation used open models whose output can be used commercially, on one rented GPU (NVIDIA RTX PRO 6000, 96 GB).

| What | How | Kept after checks |
|---|---|---|
| Song lyrics and sermon-style texts, EN/ES | Qwen3-30B-A3B-Instruct-2507 | 2,400 songs, 6,000 speech passages |
| Speech in many voices and styles | Qwen3-TTS-1.7B: 3,648 designed voices, 2,352 cloned from open speech corpora | 16,121 phrases, 49.6 h |
| Songs | ACE-Step 1.5 | 10,261 sung pieces, 48.3 h (EN 25.1 h, ES 23.2 h), plus 1,166 instrumental intros and endings |
| Backing tracks | ACE-Step 1.5 | 3,880 wordless pieces, 17.6 h |
| Wordless vocals (humming, "oh-oh") | ACE-Step 1.5 | 1,141 pieces, 4.8 h |

**Every label was checked by machine.** All generated audio went through the base recognition model. We kept a label only where the model heard exactly what was meant to be there:

- speech: the phrases that matched the text;
- songs: the stretches where what was sung matched the lyrics;
- backing tracks: the stretches where the model heard no words.

Real speech from open corpora (Common Voice, VoxPopuli, LibriSpeech, Multilingual LibriSpeech, FLEURS) was mixed in too. It was placed between and over music and noise (MUSAN), then given the acoustics of medium and large rooms (RIRS_NOISES), the way a sermon sounds through a church PA.

The training sets:

| Set | Hours | What |
|---|---|---|
| Scenes | 40 + 50 | speech over generated and MUSAN backing tracks, in rooms and noise |
| Song pieces | 48.3 + 7.9 | generated songs, MUSAN songs |
| No-speech | 9.4 | backing tracks and wordless vocals: the answer is an empty transcript |
| Context | 7.6 | speech with the previous passage given as context |
| Long scenes | 8 + 6 | 1 to 5 minutes, speech, songs and music in a row, like part of a service |
| Mid-sentence windows | 15.4 | 1.5 to 8 s cut from the middle of sentences (see v4) |

## Training

- Base: [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf), Apache-2.0.
- LoRA rank 32 on every linear layer of the language model (35M trainable parameters). The audio encoder is frozen. The final model has the LoRA merged in.
- 2 epochs, learning rate 1e-4 with cosine decay, 80 minutes on one RTX PRO 6000.
- Each example is shown either with its language given or with auto-detection, chosen at random.
- Half the examples with context get it in the system prompt. Sometimes the context belongs to a different passage, so the model learns to use context words without copying them.
- Examples with no speech teach the model to end its answer at once.

## Four versions, and what each taught us

**v1, 20 hours of scenes.** Instrumentals went silent, which was the goal. But on whole recordings, song error rates jumped from 16% to 62%: the model had learned that music means "say nothing", even when someone was singing.

**v2, adds real song pieces and long scenes.** Sung words came back (15.3% on whole recordings, better than the base model's 16.0%). Invented words on instrumentals stayed at 0, down from 1,926.

**v3, 177 hours with generated songs and speech.** On held-out generated data, long-scene errors fell from about 22% to about 5%, and invented words dropped to 0. But a new failure appeared. On short Spanish pieces, the model began **finishing the speaker's sentences**. "Nosotros sabemos" ("we know") grew into a whole invented sentence about the world's children. Every generated speech clip had ended on a complete sentence, so the model had learned that speech always ends with one. A plausible invented sentence is more dangerous than a stray "oh, oh".

**v4, adds 15.4 hours of windows cut from mid-sentence.** Each window's label holds exactly the words heard in it, with the earlier words given as context. The invented endings were gone: on Spanish talks in 5-second pieces, error rate returned from 19.3% to 9.9%, the base model's level. v4 is the published model, and the one Glossa runs live.

## What's next

- **Real worship recordings.** Generated singing got us far, but it is no substitute for a congregation.
- **More languages** beyond English and Spanish.
- **Long-window stability**, so the model can take whole recordings without looping.

Questions? Get in touch through [glossa.live](https://glossa.live/?utm_source=github&utm_medium=referral&utm_campaign=glossa_lab).
