from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ptarmigan_flow.stt.mlx_whisper as whisper_module
from ptarmigan_flow.stt.mlx_whisper import MLXWhisperBackendSettings, MLXWhisperSTTBackend
from ptarmigan_flow.stt.model_families import WHISPER_HF_MODEL_ID, WHISPER_MLX_MODEL_ID


class _CountingPostProcessor:
    def __init__(self) -> None:
        self.apply_calls = 0
        self.inputs: list[str] = []

    def apply(self, text: str) -> str:
        self.apply_calls += 1
        self.inputs.append(text)
        return f"post:{text}"


@pytest.fixture(autouse=True)
def _skip_local_cache(monkeypatch) -> None:
    monkeypatch.setattr(whisper_module, "resolve_local_model_source", lambda model_id: model_id)


def _make_backend(post_processor=None) -> MLXWhisperSTTBackend:
    settings = MLXWhisperBackendSettings(
        model_id=WHISPER_HF_MODEL_ID,
        language="ja",
        trailing_silence_seconds=1.0,
    )
    return MLXWhisperSTTBackend(settings, post_processor=post_processor)


def test_preflight_passes_silent_waveform_and_marks_backend_warmed(monkeypatch) -> None:
    processor = _CountingPostProcessor()
    backend = _make_backend(post_processor=processor)
    captured: dict[str, object] = {}

    def transcribe(waveform, *, path_or_hf_repo, language):
        captured.update(waveform=waveform, path_or_hf_repo=path_or_hf_repo, language=language)
        return {"text": "ignored"}

    monkeypatch.setattr(
        backend, "_ensure_dependency", lambda: SimpleNamespace(transcribe=transcribe)
    )
    monkeypatch.setattr(whisper_module.time, "monotonic", lambda: 123.0)

    backend.preflight_model()

    state = backend.warm_state()
    assert state.ready is True
    assert state.warmed is True
    assert state.last_activity_at_monotonic == 123.0
    assert processor.apply_calls == 0
    np.testing.assert_array_equal(
        captured.pop("waveform"), np.zeros(3200 + 16000, dtype=np.float32), strict=True
    )
    assert captured == {
        "path_or_hf_repo": WHISPER_MLX_MODEL_ID,
        "language": "ja",
    }


def test_transcribe_updates_warm_state_and_runs_post_processor(monkeypatch) -> None:
    processor = _CountingPostProcessor()
    backend = _make_backend(post_processor=processor)
    captured: dict[str, object] = {}

    def transcribe(waveform, *, path_or_hf_repo, language):
        captured.update(waveform=waveform, path_or_hf_repo=path_or_hf_repo, language=language)
        return {"text": " hello "}

    monkeypatch.setattr(
        backend, "_ensure_dependency", lambda: SimpleNamespace(transcribe=transcribe)
    )
    monkeypatch.setattr(whisper_module.time, "monotonic", lambda: 456.0)
    backend._ready = True

    result = backend.transcribe(np.array([[0.5], [-1.0]], dtype=np.float32), 16000)

    state = backend.warm_state()
    assert result == "post:hello"
    assert processor.apply_calls == 1
    assert processor.inputs == ["hello"]
    assert state.ready is True
    assert state.warmed is True
    assert state.last_activity_at_monotonic == 456.0
    expected = np.zeros(2 + 16000, dtype=np.float32)
    expected[:2] = (16383 / 32768, -32767 / 32768)
    np.testing.assert_array_equal(captured.pop("waveform"), expected, strict=True)
    assert captured == {
        "path_or_hf_repo": WHISPER_MLX_MODEL_ID,
        "language": "ja",
    }


@pytest.mark.parametrize(
    ("audio", "sample_rate", "trailing_silence_seconds", "old_pcm16"),
    [
        pytest.param(
            np.array([-1.25, -1.0, -0.5, -1e-5, 0.0, 1e-5, 0.5, 1.0, 1.25]),
            16000,
            0.0,
            [-32767, -32767, -16383, 0, 0, 0, 16383, 32767, 32767],
            id="mono-clipping-and-quantization",
        ),
        pytest.param(
            np.array([[0.75, 0.25], [-0.5, 0.5], [-1.0, 0.0], [0.0, 0.0]]),
            32000,
            2 / 32000,
            [16383, -8191, 0],
            id="stereo-padding-before-resampling",
        ),
    ],
)
def test_waveform_matches_wav_decoder(
    audio, sample_rate, trailing_silence_seconds, old_pcm16
) -> None:
    backend = MLXWhisperSTTBackend(
        MLXWhisperBackendSettings(WHISPER_HF_MODEL_ID, "ja", trailing_silence_seconds)
    )

    waveform = backend._prepare_waveform(audio, sample_rate=sample_rate)

    expected = np.array(old_pcm16, dtype=np.float32) / 32768.0
    np.testing.assert_array_equal(waveform, expected, strict=True)
