"""OpenAI Whisper (large-v3-turbo by default) through transformers.

Model card: https://huggingface.co/openai/whisper-large-v3-turbo (MIT).
Audio longer than 30 s goes through Whisper's own sequential long-form decoding; decoding settings
(temperature fallback, compression/log-prob/no-speech thresholds) follow the whisper-large-v3 model card.
Context is passed as Whisper's initial prompt (`prompt_ids`).
"""

from __future__ import annotations

import numpy as np
import torch

from stt_lab import SAMPLE_RATE
from stt_lab.models.base import ChunkedASRModel

WINDOW_FRAMES = 3000  # 30 s of 10 ms mel frames
MAX_PROMPT_TOKENS = 200  # Whisper keeps at most 223 prompt tokens; leave a margin

GENERATE_KWARGS = dict(
    task="transcribe",
    return_timestamps=True,
    condition_on_prev_tokens=False,
    temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    compression_ratio_threshold=1.35,  # zlib ratio in token space
    logprob_threshold=-1.0,
    no_speech_threshold=0.6,
)


class Whisper(ChunkedASRModel):
    supports_context = True
    prev_text_label = ""  # Whisper's prompt is plain preceding text

    def __init__(self, model_id: str = "openai/whisper-large-v3-turbo", *, dtype: str = "float16", **kwargs):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        super().__init__(**kwargs)
        if self.device == "mps":
            _use_sync_stop_check_for_encoder_decoder()
        self.model_id = model_id
        self.name = model_id.split("/")[-1]
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=getattr(torch, dtype))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def _decode(self, wavs: list[np.ndarray], languages: list[str | None], prompts: list[str | None]) -> list[dict]:
        long_form = max(len(w) for w in wavs) > 30 * SAMPLE_RATE
        if long_form:  # keep the full audio; generate() then walks it in 30 s windows
            inputs = self.processor(wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt", truncation=False,
                                    padding="longest", return_attention_mask=True)
        else:  # short-form input must be padded to exactly 30 s
            inputs = self.processor(wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        features = inputs.input_features.to(self.device, self.model.dtype)

        if any(languages):
            detected = list(languages)
        else:
            lang_ids = self.model.detect_language(features[:, :, :WINDOW_FRAMES])
            detected = [t.strip("<|>") for t in self.processor.tokenizer.convert_ids_to_tokens(lang_ids.tolist())]

        kwargs = dict(GENERATE_KWARGS, language=detected if len(detected) > 1 else detected[0], return_segments=True)
        if long_form:
            kwargs["attention_mask"] = inputs.attention_mask.to(self.device)
        prefix = ""
        if prompts[0]:  # batches always share one prompt (see ChunkedASRModel.transcribe_batch)
            ids = self.processor.get_prompt_ids(prompts[0], return_tensors="pt")
            ids = torch.cat([ids[:1], ids[1:][-(MAX_PROMPT_TOKENS - 1):]])  # keep <|startofprev|>, trim old text
            kwargs["prompt_ids"] = ids.to(self.device)
            prefix = self.processor.tokenizer.decode(ids, skip_special_tokens=False)
        out = self.model.generate(features, **kwargs)
        sequences = out["sequences"] if isinstance(out, dict) else out
        texts = self.processor.batch_decode(sequences, skip_special_tokens=True)
        if prompts[0]:  # decoded output starts with the prompt text in some transformers versions
            prompt = prompts[0].strip()
            texts = [t.strip()[len(prompt):] if t.strip().startswith(prompt) else t for t in texts]
        results = []
        for i, (text, lang) in enumerate(zip(texts, detected)):
            segments = self._segments(out["segments"][i]) if isinstance(out, dict) and "segments" in out else []
            raw_in = (f"log-mel {features.shape[1]}x{features.shape[2]} (10 ms frames); decoder prefix: "
                      f"{prefix}<|startoftranscript|><|{lang}|><|transcribe|>")
            raw_out = "".join(f"<|{s['start']:.2f}|>{s['raw']}<|{s['end']:.2f}|>\n" for s in segments)
            results.append({"text": text.strip(), "language": lang, "raw": {"input": raw_in, "output": raw_out},
                            "segments": [{k: s[k] for k in ("start", "end", "text")} for s in segments]})
        return results

    def _segments(self, segments: list[dict]) -> list[dict]:
        """Timestamped segments from long-form generate(return_segments=True); times in seconds."""
        tokenizer = self.processor.tokenizer
        result = []
        for s in segments:
            tokens = s["tokens"].tolist() if hasattr(s["tokens"], "tolist") else list(s["tokens"])
            result.append({"start": round(float(s["start"]), 2), "end": round(float(s["end"]), 2),
                           "text": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                           "raw": tokenizer.decode(tokens, skip_special_tokens=False)})
        return result


def _use_sync_stop_check_for_encoder_decoder() -> None:
    """Work around a transformers 5.18 bug on MPS: generate() defers its stop check there and then
    iterates `cache.layers`, which EncoderDecoderCache does not have (AttributeError in Whisper's
    temperature-fallback path). Encoder-decoder caches fall back to the regular synchronous check."""
    from transformers.cache_utils import EncoderDecoderCache
    from transformers.generation import utils as gen_utils

    original = gen_utils.DeferredStopCheck.is_supported
    if getattr(original, "_stt_lab_patched", False):
        return

    def is_supported(device, cache, cache_is_returned, is_assistant):
        if isinstance(cache, EncoderDecoderCache):
            return False
        return original(device, cache, cache_is_returned, is_assistant)

    is_supported._stt_lab_patched = True
    gen_utils.DeferredStopCheck.is_supported = staticmethod(is_supported)
