"""Common interface for ASR backends."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from stt_lab import SAMPLE_RATE
from stt_lab.audio import split_on_low_energy


@dataclass
class ChunkResult:
    offset_s: float
    duration_s: float
    text: str
    language: str | None
    prompt: str | None = None
    # timed pieces of `text` ({"start", "end", "text"}, seconds from the start of the whole audio),
    # for models that emit timestamps
    segments: list[dict] | None = None
    # the model's literal input and output with special tokens ({"input", "output"}), for inspection
    raw: dict | None = None


@dataclass
class Transcript:
    text: str
    language: str | None
    audio_s: float
    elapsed_s: float
    chunks: list[ChunkResult] = field(default_factory=list)

    @property
    def rtfx(self) -> float:
        """Seconds of audio processed per second of compute (higher is faster)."""
        return self.audio_s / self.elapsed_s if self.elapsed_s > 0 else float("inf")

    def to_dict(self) -> dict:
        return {**asdict(self), "rtfx": self.rtfx}


class ASRModel(ABC):
    name: str

    @abstractmethod
    def transcribe(
        self,
        wav: np.ndarray,
        *,
        language: str | None = None,
        context: str | None = None,
    ) -> Transcript:
        """Transcribe mono float32 audio at 16 kHz.

        language: ISO code ("en", "es") to force, or None for auto-detection.
        context: free-form text (topic, names, vocabulary) to bias recognition, if the model supports it.
        """

    def transcribe_batch(
        self,
        wavs: list[np.ndarray],
        *,
        languages: list[str | None] | None = None,
        contexts: list[str | None] | None = None,
    ) -> list[Transcript]:
        languages = languages or [None] * len(wavs)
        contexts = contexts or [None] * len(wavs)
        return [self.transcribe(w, language=l, context=c) for w, l, c in zip(wavs, languages, contexts)]

    @staticmethod
    def duration(wav: np.ndarray) -> float:
        return len(wav) / SAMPLE_RATE


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ChunkedASRModel(ASRModel):
    """Shared driver: cuts long audio at quiet points, optionally carries the running transcript
    as context into the next chunk, batches short clips and times everything.

    Subclasses load their model and implement `_decode` for a batch of chunks.
    """

    supports_context = False  # whether `_decode` uses prompts (context / previous text)
    prev_text_label = "Previous transcript: "  # how the running transcript is introduced in the prompt
    max_batch_sec = 30.0  # clips up to this length can be decoded together in one batch

    def __init__(self, *, device: str = "auto", max_chunk_sec: float = 300.0, prev_context_chars: int = 0):
        """
        max_chunk_sec: long audio is cut at quiet points into chunks of at most this length.
            Short chunks (5-20 s) mimic real-time use.
        prev_context_chars: if > 0, the tail of the transcript so far (this many characters) is passed
            as context when decoding the next chunk, so each chunk "sees" the preceding paragraph.
        """
        self.device = pick_device(device)
        self.max_chunk_sec = max_chunk_sec
        self.prev_context_chars = prev_context_chars

    @abstractmethod
    def _decode(self, wavs: list[np.ndarray], languages: list[str | None], prompts: list[str | None]) -> list[dict]:
        """Return one {"text": str, "language": str | None} per input chunk, optionally with
        "segments" (timestamps relative to the chunk) and "raw" (see ChunkResult)."""

    def transcribe(self, wav: np.ndarray, *, language: str | None = None, context: str | None = None) -> Transcript:
        audio_s = self.duration(wav)
        self._sync()
        t0 = time.perf_counter()
        chunks: list[ChunkResult] = []
        texts: list[str] = []
        # search for a quiet cut point within +/-5 s, narrower for short chunks so they stay near the target length
        expand = min(5.0, self.max_chunk_sec / 3)
        for chunk, offset in split_on_low_energy(wav, SAMPLE_RATE, self.max_chunk_sec, search_expand_sec=expand):
            prompt = self._build_prompt(context, " ".join(texts))
            res = self._decode([chunk], [language], [prompt])[0]
            chunks.append(_chunk_result(res, offset, len(chunk) / SAMPLE_RATE, prompt))
            if res["text"]:
                texts.append(res["text"])
        self._sync()
        elapsed = time.perf_counter() - t0
        return Transcript(" ".join(texts), _majority_language(chunks), audio_s, elapsed, chunks)

    def transcribe_batch(self, wavs, *, languages=None, contexts=None):
        """Batched decoding for short clips that share one prompt; anything else goes one by one."""
        n = len(wavs)
        languages = languages or [None] * n
        contexts = contexts or [None] * n
        prompts = [self._build_prompt(c, "") for c in contexts]
        limit = min(self.max_batch_sec, self.max_chunk_sec)
        if any(self.duration(w) > limit for w in wavs) or len(set(prompts)) > 1:
            return super().transcribe_batch(wavs, languages=languages, contexts=contexts)
        self._sync()
        t0 = time.perf_counter()
        results = self._decode(list(wavs), list(languages), prompts)
        self._sync()
        per_item = (time.perf_counter() - t0) / n  # batch time split evenly across items
        return [
            Transcript(r["text"], r["language"], self.duration(w), per_item, [_chunk_result(r, 0.0, self.duration(w), p)])
            for w, r, p in zip(wavs, results, prompts)
        ]

    def _build_prompt(self, context: str | None, previous_text: str) -> str | None:
        if not self.supports_context:
            return None
        parts = []
        if context:
            parts.append(context.strip())
        if self.prev_context_chars > 0 and previous_text:
            tail = previous_text[-self.prev_context_chars:]
            tail = tail[tail.find(" ") + 1:] if len(previous_text) > self.prev_context_chars else tail
            parts.append(f"{self.prev_text_label}{tail}")
        return "\n".join(parts) or None

    def _sync(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()


def _chunk_result(res: dict, offset: float, duration: float, prompt: str | None) -> ChunkResult:
    segments = [{**s, "start": round(s["start"] + offset, 3), "end": round(s["end"] + offset, 3)}
                for s in res.get("segments") or []]
    return ChunkResult(offset, duration, res["text"], res["language"], prompt, segments or None, res.get("raw"))


def collapse_repeats(text: str, min_run: int = 4) -> str:
    """'<|audio_pad|><|audio_pad|>...' -> '<|audio_pad|>×812', so decoded prompts stay readable."""
    return re.sub(r"(<\|[^|]+\|>)\1{%d,}" % (min_run - 1), lambda m: f"{m.group(1)}×{len(m.group(0)) // len(m.group(1))}", text)


def _majority_language(chunks: list[ChunkResult]) -> str | None:
    """Language covering the most audio across chunks."""
    totals: dict[str, float] = {}
    for c in chunks:
        if c.language:
            totals[c.language] = totals.get(c.language, 0.0) + c.duration_s
    return max(totals, key=totals.get) if totals else None
