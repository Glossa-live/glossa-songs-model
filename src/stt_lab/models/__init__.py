"""Model registry: short names -> constructors. Add new backends here."""

from __future__ import annotations

from stt_lab.models.base import ASRModel, ChunkResult, Transcript

GLOSSA_MODEL_ID = "glossa-live/glossa-worship-asr-1.7b"

MODELS = {
    # Glossa Lab: Qwen3-ASR-1.7B fine-tuned for church services (sermons, worship songs, silence on instrumentals)
    "glossa-worship-asr": ("stt_lab.models.qwen3_asr", "Qwen3ASR", {"model_id": GLOSSA_MODEL_ID}),
    "qwen3-asr-1.7b": ("stt_lab.models.qwen3_asr", "Qwen3ASR", {"model_id": "Qwen/Qwen3-ASR-1.7B-hf"}),
    "qwen3-asr-0.6b": ("stt_lab.models.qwen3_asr", "Qwen3ASR", {"model_id": "Qwen/Qwen3-ASR-0.6B-hf"}),
    "parakeet-tdt-0.6b-v3": ("stt_lab.models.parakeet", "ParakeetTDT", {"model_id": "nvidia/parakeet-tdt-0.6b-v3"}),
    "whisper-large-v3-turbo": ("stt_lab.models.whisper", "Whisper", {"model_id": "openai/whisper-large-v3-turbo"}),
}


def load_model(name: str, **kwargs) -> ASRModel:
    import importlib

    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}. Available: {', '.join(MODELS)}")
    module, cls, defaults = MODELS[name]
    return getattr(importlib.import_module(module), cls)(**{**defaults, **kwargs})


__all__ = ["GLOSSA_MODEL_ID", "ASRModel", "ChunkResult", "Transcript", "MODELS", "load_model"]
