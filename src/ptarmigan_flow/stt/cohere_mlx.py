"""Cohere Transcribe 2.0 STT backend implemented with mlx-audio (MLX)."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from ptarmigan_flow.ports.runtime import BackendWarmState, format_backend_warm_state
from ptarmigan_flow.stt.base import SpeechToTextBackend
from ptarmigan_flow.stt.model_cache import resolve_local_model_source
from ptarmigan_flow.stt.model_families import resolve_cohere_mlx_model_id
from ptarmigan_flow.text_processing.interfaces import NoopTextPostProcessor, TextPostProcessor
from ptarmigan_flow.text_processing.normalizer import normalize_transcript_text

_TARGET_SAMPLE_RATE = 16000
_WARMUP_SECONDS = 0.2
SUPPORTED_LANGUAGES = frozenset(
    {
        "auto",
        "ar",
        "de",
        "el",
        "en",
        "es",
        "fr",
        "it",
        "ja",
        "ko",
        "nl",
        "pl",
        "pt",
        "vi",
        "zh",
    }
)
SUPPORTED_TRANSCRIPT_MODES = frozenset({"verbatim", "clean"})


@dataclass(slots=True)
class CohereMLXSettings:
    model_id: str
    language: str
    trailing_silence_seconds: float
    transcript_mode: str = "verbatim"


class CohereMLXSTTBackend(SpeechToTextBackend):
    """Transcribe audio with Cohere Transcribe 2.0 via mlx-audio."""

    def __init__(
        self,
        settings: CohereMLXSettings,
        *,
        post_processor: TextPostProcessor | None = None,
    ) -> None:
        language = settings.language.strip().lower() or "ja"
        if language not in SUPPORTED_LANGUAGES:
            supported = ", ".join(sorted(SUPPORTED_LANGUAGES - {"auto"}))
            raise ValueError(
                f"cohere backend does not support language {settings.language!r}; "
                f"use one of: {supported}"
            )
        transcript_mode = settings.transcript_mode.strip().lower() or "verbatim"
        if transcript_mode not in SUPPORTED_TRANSCRIPT_MODES:
            raise ValueError(
                "cohere transcript_mode must be one of: "
                f"{', '.join(sorted(SUPPORTED_TRANSCRIPT_MODES))}"
            )

        self._settings = settings
        self._language = language
        self._transcript_mode = transcript_mode
        self._post_processor = post_processor or NoopTextPostProcessor()
        self._ready = False
        self._model: Any | None = None
        self._resolved_model_id = resolve_cohere_mlx_model_id(settings.model_id)
        self._model_source = resolve_local_model_source(self._resolved_model_id)
        self._warmup_running = False
        self._last_activity_at_monotonic: float | None = None
        self._lock = threading.RLock()

    @staticmethod
    def _ensure_dependencies() -> Any:
        try:
            from mlx_audio.stt import load
        except Exception as exc:  # pragma: no cover - optional runtime dependency
            raise RuntimeError(
                "mlx-audio >=0.6.11 with Cohere Transcribe support is required "
                "for cohere backend on macOS"
            ) from exc
        return load

    def preflight_model(self) -> str:
        with self._lock:
            if self._ready:
                return "cohere-mlx"
            load = self._ensure_dependencies()
            self._model = load(self._model_source)
            self._ready = True
            return "cohere-mlx"

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        self.preflight_model()

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        if audio.size == 0:
            return ""
        with self._lock:
            self._ensure_ready()
            assert self._model is not None

            wav_path = self._prepare_temp_wav(audio, sample_rate=sample_rate)
            try:
                result = self._model.generate(
                    wav_path,
                    language=self._language,
                    transcript_mode=self._transcript_mode,
                )
            finally:
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass

            self._mark_activity_locked()
            text = ""
            if isinstance(result, str):
                text = result
            else:
                value = getattr(result, "text", "")
                if isinstance(value, str):
                    text = value

        normalized = normalize_transcript_text(text)
        if not normalized:
            return ""
        return self._post_processor.apply(normalized)

    def transcribe_stream(self, audio: np.ndarray, sample_rate: int) -> Iterator[str]:
        text = self.transcribe(audio, sample_rate)
        if text:
            yield text

    def supports_realtime_input(self) -> bool:
        return False

    def warm_state(self) -> BackendWarmState:
        with self._lock:
            ready = self._ready
            warmup_running = self._warmup_running
            last_activity = self._last_activity_at_monotonic
        return BackendWarmState(
            resource_mode="in_process",
            ready=ready,
            warmed=last_activity is not None,
            warmup_running=warmup_running,
            supports_keydown_warmup=True,
            last_activity_at_monotonic=last_activity,
        )

    def warmup_for_low_latency(self) -> None:
        with self._lock:
            if self._warmup_running:
                return
            self._warmup_running = True
        try:
            with self._lock:
                self._ensure_ready()
                assert self._model is not None
                warmup_audio = np.zeros(
                    int(_TARGET_SAMPLE_RATE * _WARMUP_SECONDS), dtype=np.float32
                )
                wav_path = self._prepare_temp_wav(
                    warmup_audio,
                    sample_rate=_TARGET_SAMPLE_RATE,
                    trailing_silence_seconds=0.0,
                )
                try:
                    self._model.generate(
                        wav_path,
                        language=self._language,
                        transcript_mode=self._transcript_mode,
                    )
                finally:
                    try:
                        os.unlink(wav_path)
                    except OSError:
                        pass
                self._mark_activity_locked()
        finally:
            with self._lock:
                self._warmup_running = False

    def maybe_release_idle_resources(self) -> None:
        return None

    def runtime_status(self) -> str:
        return (
            "🚀 Backend ready (no external server): "
            f"{self.backend_summary()} {format_backend_warm_state(self.warm_state())}"
        )

    def _prepare_temp_wav(
        self,
        audio: np.ndarray,
        *,
        sample_rate: int,
        trailing_silence_seconds: float | None = None,
    ) -> str:
        mono = self._to_mono_float32(audio)
        mono = self._append_trailing_silence(
            mono,
            sample_rate=sample_rate,
            trailing_silence_seconds=trailing_silence_seconds,
        )
        if sample_rate != _TARGET_SAMPLE_RATE:
            mono = self._resample_linear(mono, src_rate=sample_rate, dst_rate=_TARGET_SAMPLE_RATE)
        pcm16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
            path = temp.name
        with wave.open(path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(_TARGET_SAMPLE_RATE)
            wav_file.writeframes(pcm16.tobytes())
        return path

    @staticmethod
    def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
        if audio.ndim == 2:
            return np.mean(audio, axis=1).astype(np.float32, copy=False)
        return audio.astype(np.float32, copy=False)

    def _append_trailing_silence(
        self,
        audio: np.ndarray,
        *,
        sample_rate: int,
        trailing_silence_seconds: float | None = None,
    ) -> np.ndarray:
        if trailing_silence_seconds is None:
            trailing_silence_seconds = float(self._settings.trailing_silence_seconds)
        trailing = max(0.0, min(1.0, float(trailing_silence_seconds)))
        trailing_samples = int(sample_rate * trailing)
        if trailing_samples <= 0:
            return audio
        return np.concatenate((audio, np.zeros(trailing_samples, dtype=np.float32)))

    @staticmethod
    def _resample_linear(audio: np.ndarray, *, src_rate: int, dst_rate: int) -> np.ndarray:
        if src_rate <= 0 or dst_rate <= 0 or audio.size == 0:
            return audio
        dst_len = int(round(audio.size * (dst_rate / src_rate)))
        if dst_len <= 1:
            return audio
        src_x = np.linspace(0.0, 1.0, num=audio.size, endpoint=True)
        dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=True)
        return np.interp(dst_x, src_x, audio).astype(np.float32, copy=False)

    def backend_summary(self) -> str:
        return (
            "backend=cohere-mlx "
            f"model={self._resolved_model_id} "
            f"language={self._language} "
            f"transcript_mode={self._transcript_mode}"
        )

    def _mark_activity_locked(self) -> None:
        self._last_activity_at_monotonic = time.monotonic()

    def close(self) -> None:
        with self._lock:
            self._model = None
            self._ready = False
            self._warmup_running = False
            self._last_activity_at_monotonic = None
