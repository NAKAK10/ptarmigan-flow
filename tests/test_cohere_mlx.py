from __future__ import annotations

import numpy as np
import pytest

import ptarmigan_flow.stt.cohere_mlx as cohere_module
from ptarmigan_flow.stt.cohere_mlx import CohereMLXSettings, CohereMLXSTTBackend
from ptarmigan_flow.stt.model_families import (
    COHERE_HF_MODEL_ID,
    COHERE_MLX_MODEL_ID,
    COHERE_NANO_HF_MODEL_ID,
    COHERE_NANO_MLX_MODEL_ID,
    resolve_cohere_mlx_model_id,
)


class _CountingPostProcessor:
    def __init__(self) -> None:
        self.apply_calls = 0
        self.inputs: list[str] = []

    def apply(self, text: str) -> str:
        self.apply_calls += 1
        self.inputs.append(text)
        return f"post:{text}"


class _FakeModel:
    def __init__(self, text: str = " hello ") -> None:
        self.text = text
        self.calls: list[tuple[str, dict[str, str]]] = []

    def generate(self, audio_path: str, **kwargs: str):
        self.calls.append((audio_path, kwargs))
        return SimpleResult(self.text)


class SimpleResult:
    def __init__(self, text: str) -> None:
        self.text = text


def _make_backend(post_processor=None, **settings_kwargs) -> CohereMLXSTTBackend:
    defaults: dict[str, object] = {
        "model_id": COHERE_HF_MODEL_ID,
        "language": "ja",
        "trailing_silence_seconds": 1.0,
    }
    defaults.update(settings_kwargs)
    settings = CohereMLXSettings(**defaults)  # type: ignore[arg-type]
    return CohereMLXSTTBackend(settings, post_processor=post_processor)


def _install_fake_dependencies(monkeypatch, model: _FakeModel) -> None:
    monkeypatch.setattr(
        CohereMLXSTTBackend,
        "_ensure_dependencies",
        staticmethod(lambda: lambda _model_id: model),
    )


def test_resolves_hf_model_id_to_mlx_checkpoint() -> None:
    assert resolve_cohere_mlx_model_id(COHERE_HF_MODEL_ID) == COHERE_MLX_MODEL_ID
    assert resolve_cohere_mlx_model_id(COHERE_NANO_HF_MODEL_ID) == COHERE_NANO_MLX_MODEL_ID
    assert (
        resolve_cohere_mlx_model_id("mlx-community/cohere-transcribe-2.0-bf16")
        == "mlx-community/cohere-transcribe-2.0-bf16"
    )


def test_rejects_unsupported_language_and_mode() -> None:
    with pytest.raises(ValueError):
        _make_backend(language="xx")
    with pytest.raises(ValueError):
        _make_backend(transcript_mode="verbose")


def test_preflight_marks_cohere_ready_but_not_warmed(monkeypatch) -> None:
    model = _FakeModel()
    _install_fake_dependencies(monkeypatch, model)
    backend = _make_backend()

    backend.preflight_model()

    state = backend.warm_state()
    assert state.ready is True
    assert state.warmed is False
    assert state.supports_keydown_warmup is True
    assert "cohere-mlx" in backend.preflight_model()
    assert "warm_state(" in backend.runtime_status()


def test_warmup_marks_cohere_warmed_without_post_processing(monkeypatch) -> None:
    processor = _CountingPostProcessor()
    model = _FakeModel()
    _install_fake_dependencies(monkeypatch, model)
    backend = _make_backend(post_processor=processor)
    captured: dict[str, object] = {}

    monkeypatch.setattr(cohere_module.time, "monotonic", lambda: 123.0)
    monkeypatch.setattr(cohere_module.os, "unlink", lambda _path: None)
    monkeypatch.setattr(
        backend,
        "_prepare_temp_wav",
        lambda audio, *, sample_rate, trailing_silence_seconds=None: (
            captured.update(
                {
                    "audio_size": int(audio.shape[0]),
                    "sample_rate": sample_rate,
                    "trailing_silence_seconds": trailing_silence_seconds,
                }
            )
            or "/tmp/cohere-warmup.wav"
        ),
    )

    backend.preflight_model()
    backend.warmup_for_low_latency()

    state = backend.warm_state()
    assert state.ready is True
    assert state.warmed is True
    assert state.last_activity_at_monotonic == 123.0
    assert processor.apply_calls == 0
    assert captured == {
        "audio_size": 3200,
        "sample_rate": 16000,
        "trailing_silence_seconds": 0.0,
    }
    assert len(model.calls) == 1
    assert model.calls[0][1] == {"language": "ja", "transcript_mode": "verbatim"}


def test_transcribe_updates_warm_state_and_runs_post_processor(monkeypatch) -> None:
    processor = _CountingPostProcessor()
    model = _FakeModel(" hello ")
    _install_fake_dependencies(monkeypatch, model)
    backend = _make_backend(post_processor=processor)
    unlinked: list[str] = []

    monkeypatch.setattr(cohere_module.time, "monotonic", lambda: 456.0)
    monkeypatch.setattr(cohere_module.os, "unlink", lambda path: unlinked.append(path))
    monkeypatch.setattr(
        backend,
        "_prepare_temp_wav",
        lambda audio, *, sample_rate, trailing_silence_seconds=None: "/tmp/cohere-final.wav",
    )

    backend.preflight_model()
    result = backend.transcribe(np.zeros((160, 1), dtype=np.float32), 16000)

    state = backend.warm_state()
    assert result == "post:hello"
    assert processor.apply_calls == 1
    assert processor.inputs == ["hello"]
    assert state.ready is True
    assert state.warmed is True
    assert state.last_activity_at_monotonic == 456.0
    assert unlinked == ["/tmp/cohere-final.wav"]
    assert model.calls[0][0] == "/tmp/cohere-final.wav"


def test_backend_loads_from_local_cached_model_source(monkeypatch, tmp_path) -> None:
    local_snapshot = tmp_path / "snapshot"
    monkeypatch.setattr(
        cohere_module,
        "resolve_local_model_source",
        lambda model_id: str(local_snapshot) if model_id == COHERE_MLX_MODEL_ID else model_id,
    )
    loaded: list[str] = []

    def fake_load(model_id: str) -> _FakeModel:
        loaded.append(model_id)
        return _FakeModel()

    monkeypatch.setattr(
        CohereMLXSTTBackend,
        "_ensure_dependencies",
        staticmethod(lambda: fake_load),
    )
    backend = _make_backend()

    backend.preflight_model()

    assert loaded == [str(local_snapshot)]
    assert backend._resolved_model_id == COHERE_MLX_MODEL_ID
