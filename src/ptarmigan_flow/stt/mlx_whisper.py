"""MLX Whisper STT backend."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ptarmigan_flow.ports.runtime import BackendWarmState, format_backend_warm_state
from ptarmigan_flow.stt.base import SpeechToTextBackend
from ptarmigan_flow.stt.model_cache import resolve_local_model_source
from ptarmigan_flow.stt.model_families import resolve_whisper_mlx_model_id
from ptarmigan_flow.text_processing.interfaces import NoopTextPostProcessor, TextPostProcessor
from ptarmigan_flow.text_processing.normalizer import normalize_transcript_text

_TARGET_SAMPLE_RATE = 16000


@dataclass(slots=True)
class MLXWhisperBackendSettings:
    model_id: str
    language: str
    trailing_silence_seconds: float


class MLXWhisperSTTBackend(SpeechToTextBackend):
    """Transcribe audio with mlx-whisper models."""

    def __init__(
        self,
        settings: MLXWhisperBackendSettings,
        *,
        post_processor: TextPostProcessor | None = None,
    ) -> None:
        self._settings = settings
        self._post_processor = post_processor or NoopTextPostProcessor()
        self._ready = False
        self._resolved_model_id = resolve_whisper_mlx_model_id(settings.model_id)
        self._model_source = resolve_local_model_source(self._resolved_model_id)
        self._last_activity_at_monotonic: float | None = None

    @staticmethod
    def _ensure_dependency():
        try:
            import mlx_whisper  # type: ignore
        except Exception as exc:  # pragma: no cover - optional runtime dependency
            raise RuntimeError("mlx-whisper package is required for mlx STT backend") from exc
        return mlx_whisper

    def preflight_model(self) -> str:
        if self._ready:
            return "mlx-whisper"
        probe = np.zeros(3200, dtype=np.float32)
        self._invoke_transcribe(probe, sample_rate=_TARGET_SAMPLE_RATE)
        self._ready = True
        self._last_activity_at_monotonic = time.monotonic()
        return "mlx-whisper"

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        self.preflight_model()

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        if audio.size == 0:
            return ""
        self._ensure_ready()
        text = self._extract_text(self._invoke_transcribe(audio, sample_rate=sample_rate))

        self._last_activity_at_monotonic = time.monotonic()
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
        return BackendWarmState(
            resource_mode="in_process",
            ready=self._ready,
            warmed=self._last_activity_at_monotonic is not None,
            warmup_running=False,
            supports_keydown_warmup=False,
            last_activity_at_monotonic=self._last_activity_at_monotonic,
        )

    def warmup_for_low_latency(self) -> None:
        return None

    def maybe_release_idle_resources(self) -> None:
        return None

    def runtime_status(self) -> str:
        return (
            "🚀 Backend ready (no external server): "
            f"{self.backend_summary()} {format_backend_warm_state(self.warm_state())}"
        )

    def _invoke_transcribe(self, audio: np.ndarray, *, sample_rate: int) -> object:
        mlx_whisper = self._ensure_dependency()
        return mlx_whisper.transcribe(
            self._prepare_waveform(audio, sample_rate=sample_rate),
            path_or_hf_repo=self._model_source,
            language=self._settings.language,
        )

    @staticmethod
    def _extract_text(result: object) -> str:
        if isinstance(result, dict):
            value = result.get("text")
            if isinstance(value, str):
                return value
            return ""
        if isinstance(result, str):
            return result
        return ""

    def _prepare_waveform(self, audio: np.ndarray, *, sample_rate: int) -> np.ndarray:
        mono = self._to_mono_float32(audio)
        mono = self._append_trailing_silence(mono, sample_rate=sample_rate)
        if sample_rate != _TARGET_SAMPLE_RATE:
            mono = self._resample_linear(mono, src_rate=sample_rate, dst_rate=_TARGET_SAMPLE_RATE)
        # Match the int16 WAV round-trip and mlx_whisper.audio.load_audio scaling.
        pcm16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)
        waveform = pcm16.ravel().astype(np.float32)
        waveform /= 32768.0
        return waveform

    @staticmethod
    def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
        if audio.ndim == 2:
            return np.mean(audio, axis=1).astype(np.float32, copy=False)
        return audio.astype(np.float32, copy=False)

    def _append_trailing_silence(self, audio: np.ndarray, *, sample_rate: int) -> np.ndarray:
        trailing = max(0.0, min(1.0, float(self._settings.trailing_silence_seconds)))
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
            "backend=mlx-whisper "
            f"model={self._resolved_model_id} "
            f"language={self._settings.language}"
        )

    def close(self) -> None:
        self._ready = False
        self._last_activity_at_monotonic = None
