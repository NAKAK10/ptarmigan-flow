from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ptarmigan_flow.config import AppConfig, load_config
from ptarmigan_flow.presentation.cli import commands
from ptarmigan_flow.stt import availability, model_download
from ptarmigan_flow.stt.factory import create_stt_backend, parse_stt_model
from ptarmigan_flow.stt.kanaria import KanariaSTTBackend
from ptarmigan_flow.stt.kanaria_artifact import (
    KANARIA_FILES,
    KANARIA_MODEL_ID,
    KANARIA_MODEL_TOKEN,
    KANARIA_REVISION,
)
from ptarmigan_flow.stt.runtime_backend import (
    IsolatedSpeechToTextBackend,
    create_runtime_stt_backend,
)


@pytest.fixture
def snapshot(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    return tmp_path / "models--Parakeet-Inc--kanaria" / "snapshots" / KANARIA_REVISION


def _write_artifact_files(snapshot: Path) -> None:
    for filename in KANARIA_FILES.values():
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test artifact")


def test_kanaria_config_and_factory(tmp_path) -> None:
    assert parse_stt_model(KANARIA_MODEL_TOKEN) == ("kanaria", KANARIA_MODEL_ID)
    with pytest.raises(ValueError, match="Kanaria supports only"):
        parse_stt_model("kanaria:someone/other")
    for language in ("en", "auto"):
        with pytest.raises(ValueError, match="Japanese-only"):
            AppConfig(language=language, stt={"model": KANARIA_MODEL_TOKEN})

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f'language = " JA "\n[stt]\nmodel = " KANARIA : {KANARIA_MODEL_ID} "\n', encoding="utf-8"
    )
    config = load_config(config_path)
    assert config.stt.model == KANARIA_MODEL_TOKEN
    assert config.language == "ja"
    assert isinstance(create_stt_backend(config), KanariaSTTBackend)
    assert isinstance(create_runtime_stt_backend(config), IsolatedSpeechToTextBackend)
    assert KANARIA_MODEL_TOKEN in commands._stt_model_presets()


@pytest.mark.parametrize(
    ("runtime_installed", "frozen"), [(False, False), (True, False), (True, True)]
)
def test_kanaria_app_catalog_gates_on_runtime(monkeypatch, runtime_installed, frozen) -> None:
    def find_spec(name: str) -> object | None:
        return object() if name != "sherpa_onnx" or runtime_installed else None

    monkeypatch.setattr(availability.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    models = {entry.token for entry in availability.available_model_entries()}
    assert (KANARIA_MODEL_TOKEN in models) == (runtime_installed and not frozen)


def test_kanaria_download_and_cache_require_pinned_files(snapshot) -> None:
    _write_artifact_files(snapshot.with_name("other-revision"))
    assert model_download.resolve_download_repo_id(KANARIA_MODEL_TOKEN) == KANARIA_MODEL_ID
    assert commands._stt_model_downloaded_display(KANARIA_MODEL_TOKEN) == "no"

    fetch = Mock(return_value=str(snapshot))
    progress = Mock()
    with pytest.raises(RuntimeError, match="download is incomplete"):
        model_download.download_model(
            KANARIA_MODEL_TOKEN, snapshot_download=fetch, progress_callback=progress
        )
    progress.assert_called_once_with(None, "preparing")
    _write_artifact_files(snapshot)
    model_download.download_model(
        KANARIA_MODEL_TOKEN, snapshot_download=fetch, progress_callback=progress
    )
    assert fetch.call_args.args == (KANARIA_MODEL_ID,)
    assert fetch.call_args.kwargs["revision"] == KANARIA_REVISION
    assert set(fetch.call_args.kwargs["allow_patterns"]) == {
        "onnx/v1_0/encoder.q8.onnx",
        "onnx/v1_0/decoder.onnx",
        "onnx/v1_0/joiner.onnx",
        "onnx/v1_0/tokens.txt",
    }
    assert fetch.call_args.kwargs["token"] is False
    progress.assert_called_with(1.0, "ready")
    assert commands._stt_model_downloaded_display(KANARIA_MODEL_TOKEN) == "yes"
    (snapshot / KANARIA_FILES["tokens"]).unlink()
    assert not model_download.is_model_downloaded(KANARIA_MODEL_TOKEN)


def test_kanaria_preflight_reuses_runtime_and_transcribes(snapshot, monkeypatch) -> None:
    stream = Mock(result=SimpleNamespace(text="  こんにちは。\n"))
    recognizer = Mock()
    recognizer.create_stream.return_value = stream
    runtime = Mock()
    runtime.from_transducer.return_value = recognizer
    monkeypatch.setitem(sys.modules, "sherpa_onnx", SimpleNamespace(OfflineRecognizer=runtime))

    def fetch(_token, **_kwargs) -> None:
        _write_artifact_files(snapshot)

    download = Mock(side_effect=fetch)
    monkeypatch.setattr("ptarmigan_flow.stt.kanaria.download_model", download)
    processor = Mock()
    processor.apply.return_value = "こんにちは！"
    backend = KanariaSTTBackend(trailing_silence_seconds=0, post_processor=processor)

    assert list(backend.transcribe_stream(np.empty(0), 16000)) == []
    assert backend.preflight_model() == backend.preflight_model() == "kanaria-onnx"
    download.assert_called_once()
    runtime.from_transducer.assert_called_once_with(
        **{key: str(snapshot / filename) for key, filename in KANARIA_FILES.items()},
        provider="cpu",
        num_threads=4,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
    )

    stereo = np.tile(np.array([16384, 0], dtype=np.int16), (5, 1))
    assert list(backend.transcribe_stream(stereo, 8000)) == ["こんにちは！"]
    sample_rate, samples = stream.accept_waveform.call_args.args
    assert sample_rate == 8000
    assert samples.dtype == np.float32
    assert samples.size == 720
    np.testing.assert_array_equal(samples[:5], np.full(5, 0.25))
    np.testing.assert_array_equal(samples[5:], 0)
    recognizer.decode_stream.assert_called_once_with(stream)
    processor.apply.assert_called_once_with("こんにちは。")
    assert not backend.supports_realtime_input()
    assert backend.warm_state().warmed

    backend.close()
    assert not backend.warm_state().ready
    backend.preflight_model()
    assert download.call_count == 1


def test_kanaria_rejects_overlong_utterance_before_loading() -> None:
    with pytest.raises(ValueError, match="up to 60 seconds"):
        KanariaSTTBackend().transcribe(np.zeros(60 * 16000 + 1), 16000)


def test_kanaria_reports_missing_runtime_before_downloading(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
    with pytest.raises(RuntimeError, match="sherpa-onnx==2.0.3"):
        KanariaSTTBackend().preflight_model()
