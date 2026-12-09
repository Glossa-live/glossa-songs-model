"""NVIDIA Parakeet TDT through native transformers support (AutoModelForTDT).

Model card: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 (25 European languages, CC-BY-4.0).
The model detects the language itself but does not report it, and it takes no prompt or context.
"""

from __future__ import annotations

import numpy as np
import torch

from stt_lab import SAMPLE_RATE
from stt_lab.models.base import ChunkedASRModel


class ParakeetTDT(ChunkedASRModel):
    supports_context = False

    def __init__(self, model_id: str = "nvidia/parakeet-tdt-0.6b-v3", *, dtype: str = "float32", **kwargs):
        from transformers import AutoModelForTDT, AutoProcessor

        super().__init__(**kwargs)
        self.model_id = model_id
        self.name = model_id.split("/")[-1]
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForTDT.from_pretrained(model_id, dtype=getattr(torch, dtype))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def _decode(self, wavs: list[np.ndarray], languages: list[str | None], prompts: list[str | None]) -> list[dict]:
        inputs = self.processor(wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = inputs.to(self.device, dtype=self.model.dtype)
        out = self.model.generate(**inputs, return_dict_in_generate=True)
        texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        return [{"text": t.strip(), "language": None} for t in texts]
