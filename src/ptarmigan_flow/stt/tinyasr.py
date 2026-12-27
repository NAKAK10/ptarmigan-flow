"""TinyASR backend (opt-in, GPL-3.0-or-later upstream) via its C API and ctypes.

Batch recognition only: each utterance is fed to ``tinyasr_file_*`` (the
full-context pass) once recording ends. The native library is built locally
(see ``tinyasr_artifact``) and is not bundled in the packaged app.
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ptarmigan_flow.ports.runtime import BackendWarmState, format_backend_warm_state
from ptarmigan_flow.stt.base import SpeechToTextBackend
from ptarmigan_flow.stt.tinyasr_artifact import (
    TINYASR_API_VERSION,
    TINYASR_LICENSE,
    ensure_tinyasr_models,
    find_tinyasr_library,
    normalize_tinyasr_language,
    resolve_tinyasr_model_file,
    tinyasr_is_pinned,
    tinyasr_library_repair_guidance,
    tinyasr_model_cache_guidance,
    tinyasr_ref,
    tinyasr_setup_guidance,
)
from ptarmigan_flow.text_processing.interfaces import NoopTextPostProcessor, TextPostProcessor
from ptarmigan_flow.text_processing.normalizer import normalize_transcript_text

LOGGER = logging.getLogger(__name__)

_BACKEND = "tinyasr"
_SAMPLE_RATE = 16000
_ERR_LEN = 1024
_PUSH_CHUNK_SAMPLES = _SAMPLE_RATE * 10
_MAX_THREADS = 4


class TinyASRLibrary:
    """Typed ctypes view of the subset of ``include/tinyasr.h`` this backend uses."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        vp = ctypes.c_void_p
        cp = ctypes.c_char_p
        size = ctypes.c_size_t
        u32 = ctypes.c_uint32
        signatures: dict[str, tuple[object, list[object]]] = {
            "tinyasr_version": (u32, []),
            "tinyasr_load_file": (vp, [cp, cp, cp, size]),
            "tinyasr_free": (None, [vp]),
            "tinyasr_set_threads": (None, [vp, u32]),
            "tinyasr_file_new": (vp, [vp, cp, u32, cp, size]),
            "tinyasr_file_push": (None, [vp, ctypes.POINTER(ctypes.c_float), size]),
            "tinyasr_file_finish": (None, [vp]),
            "tinyasr_file_next": (cp, [vp]),
            "tinyasr_file_free": (None, [vp]),
        }
        for name, (restype, argtypes) in signatures.items():
            fn = getattr(lib, name)
            fn.restype = restype
            fn.argtypes = argtypes
            setattr(self, name, fn)

    @classmethod
    def load(cls, path: Path | None = None) -> TinyASRLibrary:
        resolved = path or find_tinyasr_library()
        if resolved is None:
            raise RuntimeError(tinyasr_setup_guidance())
        try:
            library = cls(ctypes.CDLL(str(resolved)))
        except (OSError, AttributeError) as exc:
            raise RuntimeError(
                f"Failed to load TinyASR library {resolved}: {exc}. "
                f"{tinyasr_library_repair_guidance()}"
            ) from exc
        version = int(library.tinyasr_version())
        if version != TINYASR_API_VERSION:
            message = (
                f"TinyASR library {resolved} reports API version {version}; "
                f"this backend targets version {TINYASR_API_VERSION}"
            )
            if tinyasr_is_pinned():
                raise RuntimeError(f"{message}. {tinyasr_library_repair_guidance()}")
            LOGGER.warning("%s (custom ref %s)", message, tinyasr_ref())
        return library


def _words_to_text(words: list[dict]) -> str:
    parts: list[str] = []
    for word in words:
        text = str(word.get("text", ""))
        if not text:
            continue
        if parts and not word.get("join") and not text.startswith("\n"):
            parts.append(" ")
        parts.append(text)
    return "".join(parts)


def _to_mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate <= 0 or audio.ndim not in {1, 2}:
        raise ValueError("TinyASR requires mono or frames-by-channels audio and a sample rate")
    if audio.dtype.kind not in "fiu":
        raise ValueError("TinyASR audio must contain real numeric samples")
    samples = audio.astype(np.float32, copy=False)
    if np.issubdtype(audio.dtype, np.integer):
        limits = np.iinfo(audio.dtype)
        midpoint = (limits.min + limits.max + 1) / 2
        samples = (samples - midpoint) / (limits.max + 1 - midpoint)
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    if not np.isfinite(mono).all():
        raise ValueError("TinyASR audio must contain finite samples")
    if sample_rate != _SAMPLE_RATE and mono.size:
        target = max(1, round(mono.size * _SAMPLE_RATE / sample_rate))
        positions = np.linspace(0.0, mono.size - 1, num=target, dtype=np.float64)
        mono = np.interp(positions, np.arange(mono.size), mono).astype(np.float32)
    return np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)


class TinyASRSTTBackend(SpeechToTextBackend):
    """Keep TinyASR models loaded; decode each utterance with a fresh file recognizer."""

    def __init__(
        self,
        *,
        language: str,
        trailing_silence_seconds: float = 1.0,
        beam: int = 0,
        threads: int | None = None,
        post_processor: TextPostProcessor | None = None,
        library_loader=TinyASRLibrary.load,
        model_fetcher=ensure_tinyasr_models,
    ) -> None:
        language = normalize_tinyasr_language(language)
        resolve_tinyasr_model_file(language)
        if not math.isfinite(trailing_silence_seconds):
            raise ValueError("TinyASR requires finite trailing_silence_seconds")
        self._language = language
        self._trailing_silence = max(0.0, min(1.0, trailing_silence_seconds))
        self._beam = max(0, int(beam))
        self._threads = threads if threads is not None else min(_MAX_THREADS, os.cpu_count() or 1)
        self._post_processor = post_processor or NoopTextPostProcessor()
        self._library_loader = library_loader
        self._model_fetcher = model_fetcher
        self._lib: TinyASRLibrary | None = None
        self._models: int | None = None
        self._last_activity: float | None = None
        self._lock = threading.RLock()

    def preflight_model(self) -> str:
        with self._lock:
            if self._models is not None:
                return _BACKEND
            if getattr(sys, "frozen", False):
                raise RuntimeError(
                    "TinyASR is an opt-in backend for source installs only; it is not "
                    "bundled in the packaged app."
                )
            lib = self._library_loader()
            paths = self._model_fetcher(self._language)
            err = ctypes.create_string_buffer(_ERR_LEN)
            models = lib.tinyasr_load_file(
                os.fsencode(paths.asr), os.fsencode(paths.vad), err, _ERR_LEN
            )
            if not models:
                reason = err.value.decode("utf-8", errors="replace") or "unknown error"
                raise RuntimeError(
                    f"TinyASR failed to load {paths.asr.name}: {reason}. "
                    f"{tinyasr_model_cache_guidance()}"
                )
            if self._threads > 1:
                lib.tinyasr_set_threads(models, self._threads)
            self._lib = lib
            self._models = models
            return _BACKEND

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        if not audio.size:
            return ""
        samples = _to_mono_16k(audio, sample_rate)
        pad = int(_SAMPLE_RATE * self._trailing_silence)
        if pad:
            samples = np.pad(samples, (0, pad))

        with self._lock:
            self.preflight_model()
            assert self._lib is not None and self._models is not None
            text = self._decode(self._lib, self._models, samples)
            self._last_activity = time.monotonic()

        normalized = normalize_transcript_text(text)
        return self._post_processor.apply(normalized) if normalized else ""

    def _decode(self, lib: TinyASRLibrary, models: int, samples: np.ndarray) -> str:
        err = ctypes.create_string_buffer(_ERR_LEN)
        handle = lib.tinyasr_file_new(
            models, self._language.encode("utf-8"), self._beam, err, _ERR_LEN
        )
        if not handle:
            reason = err.value.decode("utf-8", errors="replace") or "unknown error"
            raise RuntimeError(f"TinyASR could not start recognition: {reason}")
        words: list[dict] = []
        try:
            float_ptr = ctypes.POINTER(ctypes.c_float)
            for start in range(0, samples.size, _PUSH_CHUNK_SAMPLES):
                chunk = samples[start : start + _PUSH_CHUNK_SAMPLES]
                lib.tinyasr_file_push(handle, chunk.ctypes.data_as(float_ptr), chunk.size)
                words.extend(self._drain(lib, handle))
            lib.tinyasr_file_finish(handle)
            words.extend(self._drain(lib, handle))
        finally:
            lib.tinyasr_file_free(handle)
        return _words_to_text(words)

    @staticmethod
    def _drain(lib: TinyASRLibrary, handle: int) -> list[dict]:
        words: list[dict] = []
        while (raw := lib.tinyasr_file_next(handle)) is not None:
            piece = json.loads(raw.decode("utf-8"))
            if isinstance(piece, list):
                words.extend(item for item in piece if isinstance(item, dict))
        return words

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
                ready=self._models is not None,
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
        return (
            f"backend={_BACKEND} model={resolve_tinyasr_model_file(self._language)} "
            f"language={self._language} quantization=INT4 ref={tinyasr_ref()[:12]} "
            f"license={TINYASR_LICENSE}"
        )

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._models is not None:
                self._lib.tinyasr_free(self._models)
            self._lib = None
            self._models = None
            self._last_activity = None
