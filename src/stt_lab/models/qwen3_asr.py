"""Qwen3-ASR (0.6B / 1.7B) through native transformers support (transformers >= 5.13).

Model cards: https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf, https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf
Runs on CUDA, Apple Silicon (MPS) or CPU.
"""

from __future__ import annotations

import numpy as np
import torch

from stt_lab import SAMPLE_RATE
from stt_lab.models.base import ChunkedASRModel, collapse_repeats

# Generous decoding budget: fast speech and rap stay under ~6 tokens per second of audio.
TOKENS_PER_SECOND = 10
MIN_NEW_TOKENS = 64


class Qwen3ASR(ChunkedASRModel):
    supports_context = True

    def __init__(self, model_id: str = "Qwen/Qwen3-ASR-1.7B-hf", *, dtype: str = "bfloat16", **kwargs):
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        super().__init__(**kwargs)
        self.model_id = model_id
        self.name = model_id.split("/")[-1].removesuffix("-hf")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=getattr(torch, dtype))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def _decode(self, wavs: list[np.ndarray], languages: list[str | None], prompts: list[str | None]) -> list[dict]:
        inputs = self.processor.apply_transcription_request(
            audio=wavs,
            language=languages if any(languages) else None,
            prompt=prompts if any(prompts) else None,
        ).to(self.device, self.model.dtype)
        longest = max(len(w) for w in wavs) / SAMPLE_RATE
        max_new = int(longest * TOKENS_PER_SECOND) + MIN_NEW_TOKENS
        out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        generated = out[:, inputs["input_ids"].shape[1]:]
        parsed = self.processor.decode(generated, return_format="parsed")
        tokenizer = self.processor.tokenizer
        raw_in = tokenizer.batch_decode(inputs["input_ids"], skip_special_tokens=False)
        raw_out = tokenizer.batch_decode(generated, skip_special_tokens=False)
        results = []
        for p, lang, r_in, r_out in zip(parsed, languages, raw_in, raw_out):
            detected = p.get("language") or lang
            results.append({"text": (p.get("transcription") or "").strip(), "language": _to_code(detected),
                            "raw": {"input": collapse_repeats(r_in), "output": collapse_repeats(r_out)}})
        return results


def _to_code(language: str | None) -> str | None:
    """'English' -> 'en'; codes pass through. Unknown names (e.g. 'None' for silence) become None."""
    from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME

    if not language or language.lower() == "none":
        return None
    if language in LANGUAGE_CODE_TO_NAME:
        return language
    names = {v.lower(): k for k, v in LANGUAGE_CODE_TO_NAME.items()}
    return names.get(language.lower(), language)
