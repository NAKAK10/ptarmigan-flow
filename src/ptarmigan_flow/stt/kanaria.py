"""Local, utterance-based recognition for Kanaria v1.0."""

from __future__ import annotations

import math
import platform
import sys
import threading
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from ptarmigan_flow.ports.runtime import BackendWarmState, format_backend_warm_state
from ptarmigan_flow.stt.base import SpeechToTextBackend
from ptarmigan_flow.stt.kanaria_artifact import (
    KANARIA_FILES,
    KANARIA_MODEL_ID,
    KANARIA_MODEL_TOKEN,
    kanaria_cached_snapshot,
)
from ptarmigan_flow.stt.model_download import download_model
from ptarmigan_flow.text_processing.interfaces import NoopTextPostProcessor, TextPostProcessor
from ptarmigan_flow.text_processing.normalizer import normalize_transcript_text

if TYPE_CHECKING:
    from sherpa_onnx import OfflineRecognizer

_BACKEND = "kanaria-onnx"
_MAX_UTTERANCE_SECONDS = 60
_MIN_UTTERANCE_SECONDS = 0.09


def load_kanaria_recognizer() -> type[OfflineRecognizer]:
    frozen = getattr(sys, "frozen", False)
    if frozen and (sys.platform != "darwin" or platform.machine() != "arm64"):
        raise RuntimeError("Packaged Kanaria requires an Apple Silicon build.")
    try:
        from sherpa_onnx import OfflineRecognizer

        if not callable(getattr(OfflineRecognizer, "from_transducer", None)):
            raise ImportError("OfflineRecognizer.from_transducer is unavailable")
    except (ImportError, OSError) as exc:
        if frozen:
            raise RuntimeError("Kanaria requires a working bundled sherpa-onnx runtime.") from exc
        raise RuntimeError(
            "Kanaria requires a working sherpa-onnx runtime. Install sherpa-onnx==2.0.3 "
            "in the Python environment running pflow."
        ) from exc
    return OfflineRecognizer


class KanariaSTTBackend(SpeechToTextBackend):
    """Keep a CPU recognizer loaded and decode each utterance in a fresh stream."""

    def __init__(
        self,
        *,
        trailing_silence_seconds: float = 1.0,
        post_processor: TextPostProcessor | None = None,
    ) -> None:
        if not math.isfinite(trailing_silence_seconds):
            raise ValueError("Kanaria requires finite trailing_silence_seconds")
        self._trailing_silence = max(0.0, min(1.0, trailing_silence_seconds))
        self._post_processor = post_processor or NoopTextPostProcessor()
        self._recognizer: OfflineRecognizer | None = None
        self._last_activity: float | None = None
        self._lock = threading.RLock()

    def preflight_model(self) -> str:
        with self._lock:
            if self._recognizer is not None:
                return _BACKEND
            recognizer_type = load_kanaria_recognizer()

            snapshot = kanaria_cached_snapshot()
            if snapshot is None:
                if getattr(sys, "frozen", False):
                    raise RuntimeError("Download Kanaria in Settings before starting dictation.")
                download_model(KANARIA_MODEL_TOKEN, progress_callback=lambda *_: None)
                snapshot = kanaria_cached_snapshot()
                if snapshot is None:
                    raise RuntimeError("Kanaria v1.0 files are missing from the Hugging Face cache")

            model_paths = {key: str(snapshot / filename) for key, filename in KANARIA_FILES.items()}
            self._recognizer = recognizer_type.from_transducer(
                **model_paths,
                provider="cpu",
                num_threads=4,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
            )
            return _BACKEND

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        if not audio.size:
            return ""
        if sample_rate <= 0 or audio.ndim not in {1, 2}:
            raise ValueError("Kanaria requires mono or frames-by-channels audio and a sample rate")
        max_samples = _MAX_UTTERANCE_SECONDS * sample_rate
        if len(audio) > max_samples:
            raise ValueError("Kanaria supports recordings up to 60 seconds")

        if audio.dtype.kind not in "fiu":
            raise ValueError("Kanaria audio must contain real numeric samples")
        samples = audio.astype(np.float32, copy=False)
        if np.issubdtype(audio.dtype, np.integer):
            limits = np.iinfo(audio.dtype)
            midpoint = (limits.min + limits.max + 1) / 2
            samples = (samples - midpoint) / (limits.max + 1 - midpoint)
        mono = samples.mean(axis=1) if samples.ndim == 2 else samples
        if not np.isfinite(mono).all():
            raise ValueError("Kanaria audio must contain finite samples")
        min_samples = math.ceil(_MIN_UTTERANCE_SECONDS * sample_rate)
        target_samples = min(
            max_samples, max(min_samples, mono.size + int(sample_rate * self._trailing_silence))
        )
        samples = np.clip(mono, -1.0, 1.0)
        if target_samples > samples.size:
            samples = np.pad(samples, (0, target_samples - samples.size))

        with self._lock:
            self.preflight_model()
            assert self._recognizer is not None
            stream = self._recognizer.create_stream()
            # sherpa-onnx resamples the waveform to the configured feature rate.
            stream.accept_waveform(sample_rate, samples)
            self._recognizer.decode_stream(stream)
            text = stream.result.text
            self._last_activity = time.monotonic()

        normalized = normalize_transcript_text(text)
        return self._post_processor.apply(normalized) if normalized else ""

    def transcribe_stream(self, audio: np.ndarray, sample_rate: int) -> Iterator[str]:
        text = self.transcribe(audio, sample_rate)
        if text:
            yield text

    def supports_realtime_input(self) -> bool:
        return False

    def warm_state(self) -> BackendWarmState:
        with self._lock:
            return BackendWarmState(
                resource_mode="in_process",
                ready=self._recognizer is not None,
                warmed=self._last_activity is not None,
                warmup_running=False,
                supports_keydown_warmup=False,
                last_activity_at_monotonic=self._last_activity,
            )

    def warmup_for_low_latency(self) -> None:
        pass

    def maybe_release_idle_resources(self) -> None:
        pass

    def runtime_status(self) -> str:
        return f"{self.backend_summary()} {format_backend_warm_state(self.warm_state())}"

    def backend_summary(self) -> str:
        return f"backend={_BACKEND} model={KANARIA_MODEL_ID} quantization=INT8 language=ja"

    def close(self) -> None:
        with self._lock:
            self._recognizer = None
            self._last_activity = None
