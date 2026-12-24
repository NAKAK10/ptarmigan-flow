"""Japanese Haas v1.5 Q8_0 backend using an installed speech.cpp executable."""

from __future__ import annotations

import json
import logging
import math
import tempfile
import threading
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from ptarmigan_flow._timing import active_utterance, milliseconds
from ptarmigan_flow.config import normalize_haas_transcript_mode
from ptarmigan_flow.ports.runtime import BackendWarmState, format_backend_warm_state
from ptarmigan_flow.stt.base import SpeechToTextBackend
from ptarmigan_flow.stt.haas_artifact import HAAS_MODEL_ARTIFACT, HAAS_MODEL_ID
from ptarmigan_flow.stt.haas_live import HaasLiveSession
from ptarmigan_flow.stt.haas_runtime import SpeechCppCancelledError, SpeechCppRuntime
from ptarmigan_flow.stt.haas_worker import worker_idle_seconds
from ptarmigan_flow.text_processing.interfaces import NoopTextPostProcessor, TextPostProcessor
from ptarmigan_flow.text_processing.normalizer import normalize_transcript_text

LOGGER = logging.getLogger(__name__)
_LIVE_TICK_SECONDS = 0.02


@dataclass(frozen=True, slots=True)
class HaasBackendSettings:
    model_id: str = HAAS_MODEL_ID
    language: str = "ja"
    trailing_silence_seconds: float = 1.0
    device: str = "auto"
    transcript_mode: str = "intended"


class HaasSTTBackend(SpeechToTextBackend):
    """Run speech.cpp live or offline, with optional short-lived worker residency.

    Setup supplies the pinned GGUF. speech.cpp manages the optional live VAD cache.
    """

    def __init__(
        self,
        settings: HaasBackendSettings,
        *,
        model_path: str | Path | None = None,
        post_processor: TextPostProcessor | None = None,
    ) -> None:
        if settings.model_id.strip() != HAAS_MODEL_ID:
            raise ValueError(f"Haas supports only {HAAS_MODEL_ID} (Q8_0)")
        self._language = settings.language.strip().lower()
        if self._language not in {"ja", "auto"}:
            raise ValueError("Haas is Japanese-only; use language='ja' (or 'auto')")
        self._transcript_mode = normalize_haas_transcript_mode(settings.transcript_mode)
        device = settings.device.strip().lower()
        if device not in {"cpu", "auto", "gpu", "mps"}:
            raise ValueError(
                "Haas model.device must be 'cpu', 'auto', 'gpu' or 'mps' "
                "('mps' uses speech.cpp auto device selection)"
            )
        self._device = "auto" if device == "mps" else device
        if not math.isfinite(settings.trailing_silence_seconds):
            raise ValueError("Haas trailing silence must be finite")
        self._trailing_silence = max(0.0, min(1.0, settings.trailing_silence_seconds))
        self._model_path = (
            Path(model_path).expanduser().absolute()
            if model_path is not None
            else HAAS_MODEL_ARTIFACT.cached_path().absolute()
        )
        self._post_processor = post_processor or NoopTextPostProcessor()
        self._runtime = SpeechCppRuntime()
        self._worker_idle_seconds = worker_idle_seconds()
        self._runtime_version = ""
        self._lock = threading.RLock()
        # Cancellation must be able to reach the session while finish holds _lock.
        self._live_guard = threading.Lock()
        self._live_session: HaasLiveSession | None = None
        self._live_generation: int | None = None
        self._live_rate: int | None = None
        self._live_fed = 0
        self._live_text = ""
        self._live_unavailable = False
        self._ready = False
        self._last_activity_at_monotonic: float | None = None

    def preflight_model(self) -> str:
        with self._lock:
            generation = self._runtime.generation
            self._preflight(generation)
        return "speech.cpp-haas"

    def _preflight(self, generation: int) -> None:
        if self._ready:
            return
        version = self._runtime.check_version(generation=generation)
        if self._worker_idle_seconds:
            self._runtime_version = ".".join(map(str, version))
        HAAS_MODEL_ARTIFACT.verify_file(self._model_path)
        # Exercise layout, weights, and device initialization, discarding probe
        # text. A successful version/metadata check alone cannot establish these.
        self._invoke(np.zeros(3200, dtype=np.float64), 16000, generation, preflight=True)
        self._ready = True

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        if audio.size == 0:
            with self._lock:
                self._reset_live_state()
            return ""
        try:
            mono = self._prepare_audio(audio, sample_rate)
        except ValueError:
            with self._lock:
                self._reset_live_state()
            raise
        with self._lock:
            generation = self._runtime.generation
            text = self._finish_live(mono, sample_rate, generation)
            if text is None:
                try:
                    self._preflight(generation)
                    text = self._invoke(mono, sample_rate, generation)
                except Exception:
                    self._ready = False
                    raise
            self._last_activity_at_monotonic = time.monotonic()
            normalized = normalize_transcript_text(text)
            return self._post_processor.apply(normalized) if normalized else ""

    def _finish_live(self, mono: np.ndarray, sample_rate: int, generation: int) -> str | None:
        session = self._live_session
        try:
            if (
                session is None
                or self._live_unavailable
                or self._live_generation != generation
                or self._live_rate != sample_rate
                or len(mono) < self._live_fed
            ):
                return None
            padding = int(sample_rate * self._trailing_silence)
            tail = self._to_pcm(mono[self._live_fed:]).tobytes() + bytes(2 * padding)
            text = session.finish(tail, self._timeout(len(mono) + padding, sample_rate))
            self._check_live_generation(generation)
            return text
        except SpeechCppCancelledError:
            raise
        except Exception:
            self._check_live_generation(generation)
            self._log_live_failure()
            return None
        finally:
            self._reset_live_state()

    @staticmethod
    def _valid_sample_rate(sample_rate: int) -> bool:
        return (
            not isinstance(sample_rate, bool)
            and isinstance(sample_rate, Integral)
            and 0 < sample_rate <= 2147483647
        )

    @staticmethod
    def _prepare_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if not HaasSTTBackend._valid_sample_rate(sample_rate):
            raise ValueError("Haas sample rate must be a positive integer WAVE rate")
        if audio.ndim not in {1, 2} or (audio.ndim == 2 and audio.shape[1] == 0):
            raise ValueError("Haas audio must have shape (samples,) or (samples, channels)")
        if not np.issubdtype(audio.dtype, np.number) or np.iscomplexobj(audio):
            raise ValueError("Haas audio must contain real numeric samples")
        if not np.isfinite(audio).all():
            raise ValueError("Haas audio must contain finite samples")
        # Match the other backends: average channels, then clip to PCM range.
        # Let speech.cpp resample instead of adding a Python DSP dependency.
        samples = audio.astype(np.float64)
        try:
            with np.errstate(over="raise", invalid="raise"):
                mono = samples.mean(axis=1) if audio.ndim == 2 else samples
        except FloatingPointError as exc:
            raise ValueError("Haas audio channel average overflowed") from exc
        return np.clip(mono, -1.0, 1.0)

    @staticmethod
    def _to_pcm(mono: np.ndarray) -> np.ndarray:
        return (mono * 32767.0).astype("<i2")

    @staticmethod
    def _timeout(samples: int, sample_rate: int) -> float:
        return min(60.0, max(20.0, 4.0 * samples / sample_rate + 10.0))

    def _invoke(
        self, mono: np.ndarray, sample_rate: int, generation: int, *, preflight: bool = False
    ) -> str:
        started_at = time.monotonic() if LOGGER.isEnabledFor(logging.DEBUG) else None
        command_started_at = command_finished_at = None
        outcome = "wav_failed"
        one_shot = True
        try:
            pcm = self._to_pcm(mono)
            padding = int(sample_rate * self._trailing_silence)
            if padding:
                pcm = np.concatenate((pcm, np.zeros(padding, dtype="<i2")))
            timeout = self._timeout(len(pcm), sample_rate)
            deadline = None
            if not preflight and sample_rate == 16000 and self._worker_idle_seconds:
                deadline = time.monotonic() + timeout
                one_shot = False
                worker_text = self._runtime.transcribe_worker(
                    memoryview(pcm).cast("B"),
                    model_path=self._model_path,
                    device=self._device,
                    language=self._language,
                    transcript_mode=self._transcript_mode,
                    version=self._runtime_version,
                    idle_seconds=self._worker_idle_seconds,
                    deadline=deadline,
                    generation=generation,
                )
                if worker_text is not None:
                    return worker_text
                one_shot = True
            with tempfile.TemporaryDirectory(prefix="ptarmigan-haas-") as directory:
                path = Path(directory) / "input.wav"
                with wave.open(str(path), "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(int(sample_rate))
                    wav.writeframes(pcm.tobytes())
                outcome = "command_failed"
                if started_at is not None:
                    command_started_at = time.monotonic()
                try:
                    if deadline is not None:
                        timeout = deadline - time.monotonic()
                        if timeout <= 0:
                            raise RuntimeError("speech.cpp timed out before legacy inference")
                    output = self._runtime.run(
                        [
                            "asr",
                            str(self._model_path),
                            "--format",
                            "json",
                            "--device",
                            self._device,
                            "--language",
                            self._language,
                            "--transcript-mode",
                            self._transcript_mode,
                            str(path),
                        ],
                        timeout_seconds=timeout,
                        generation=generation,
                    )
                finally:
                    if command_started_at is not None:
                        command_finished_at = time.monotonic()
                outcome = "response_failed"
                try:
                    result = json.loads(output)
                except ValueError as exc:
                    raise RuntimeError("speech.cpp returned invalid transcription JSON") from exc
                if (
                    not isinstance(result, dict)
                    or result.get("file") != str(path)
                    or not isinstance(result.get("text"), str)
                    or result.get("stop") != "complete"
                    or "error" in result
                ):
                    raise RuntimeError(
                        "speech.cpp returned incomplete or invalid transcription output"
                    )
            outcome = "ok"
            return result["text"]
        finally:
            if one_shot and started_at is not None:
                # runtime.run includes process setup, wait, output read, and reaping.
                wav_finished_at = (
                    time.monotonic() if command_started_at is None else command_started_at
                )
                command_seconds = (
                    command_finished_at - command_started_at
                    if command_started_at is not None and command_finished_at is not None
                    else None
                )
                timing = active_utterance.get()
                LOGGER.debug(
                    "haas_timing task_id=%s operation=%s outcome=%s "
                    "wav_prepare_ms=%s command_ms=%s",
                    timing.task_id if timing is not None else "-",
                    "preflight" if preflight else "transcribe",
                    outcome,
                    milliseconds(wav_finished_at - started_at),
                    milliseconds(command_seconds),
                )

    def transcribe_stream(self, audio: np.ndarray, sample_rate: int) -> Iterator[str]:
        with self._lock:
            updates = self._live_updates(audio, sample_rate)
        yield from updates

    def _live_updates(self, audio: np.ndarray, sample_rate: int) -> list[str]:
        if audio.size == 0 and self._live_session is None:
            return []
        generation = self._runtime.generation
        if self._live_generation != generation:
            self._reset_live_state()
        if self._live_unavailable:
            return []
        if audio.size == 0 or not self._valid_sample_rate(sample_rate) or sample_rate < 8000:
            self._reset_live_state()
            return []
        try:
            if self._live_session is not None and (
                self._live_rate != sample_rate or (audio.ndim and len(audio) < self._live_fed)
            ):
                self._reset_live_state()
            new_audio = audio[self._live_fed:] if audio.ndim else audio
            mono = self._prepare_audio(new_audio, sample_rate)
            if self._live_session is None:
                self._preflight(generation)
                session = HaasLiveSession(
                    self._runtime.executable,
                    self._model_path,
                    self._device,
                    self._language,
                    sample_rate,
                    transcript_mode=self._transcript_mode,
                )
                with self._live_guard:
                    self._require_generation(generation)
                    self._live_session = session
                self._live_generation = generation
                self._live_rate = sample_rate
                session.start()
            session = self._live_session
            session.push_pcm(self._to_pcm(mono).tobytes())
            self._live_fed += len(mono)
            updates = []
            for raw_text in session.poll():
                text = normalize_transcript_text(raw_text)
                if text != self._live_text:
                    updates.append(text)
                    self._live_text = text
            self._check_live_generation(generation)
            return updates
        except SpeechCppCancelledError:
            self._reset_live_state()
            raise
        except Exception:
            self._reset_live_state()
            self._check_live_generation(generation)
            self._live_generation = generation
            self._live_unavailable = True
            self._log_live_failure()
            return []
        finally:
            self._last_activity_at_monotonic = time.monotonic()

    def _require_generation(self, generation: int) -> None:
        if self._runtime.generation != generation:
            raise SpeechCppCancelledError("speech.cpp request cancelled or backend closed")

    def _check_live_generation(self, generation: int) -> None:
        with self._live_guard:
            self._require_generation(generation)

    @staticmethod
    def _log_live_failure() -> None:
        LOGGER.debug("Haas live transcription failed", exc_info=True)
        LOGGER.warning("Haas live transcription unavailable; using offline transcription")

    def _reset_live_state(self) -> None:
        with self._live_guard:
            if self._live_session is not None:
                self._live_session.cancel()
                self._live_session = None
        self._live_generation = None
        self._live_rate = None
        self._live_fed = 0
        self._live_text = ""
        self._live_unavailable = False

    def cancel_pending_transcription(self) -> None:
        """Stop the current request without preventing the next utterance."""
        with self._live_guard:
            try:
                self._runtime.cancel()
            finally:
                if self._live_session is not None:
                    self._live_session.cancel()

    def close(self) -> None:
        with self._live_guard:
            try:
                if self._live_session is not None:
                    self._live_session.cancel()
            finally:
                self._runtime.close()
        with self._lock:
            self._reset_live_state()
            self._ready = False
            self._last_activity_at_monotonic = None

    def supports_realtime_input(self) -> bool:
        return True

    def live_tick_seconds(self) -> float:
        """Live ticks only move bytes to and from a subprocess, so run them often."""
        return _LIVE_TICK_SECONDS

    def warm_state(self) -> BackendWarmState:
        return BackendWarmState(
            resource_mode="subprocess",
            ready=self._ready,
            warmed=False,
            warmup_running=False,
            supports_keydown_warmup=False,
            last_activity_at_monotonic=self._last_activity_at_monotonic,
        )

    def warmup_for_low_latency(self) -> None:
        return None

    def maybe_release_idle_resources(self) -> None:
        return None

    def backend_summary(self) -> str:
        return (
            f"backend=speech.cpp-haas model={HAAS_MODEL_ID} quantization=Q8_0 "
            f"language={self._language} device={self._device} "
            f"transcript_mode={self._transcript_mode}"
        )

    def runtime_status(self) -> str:
        return f"{self.backend_summary()} {format_backend_warm_state(self.warm_state())}"
