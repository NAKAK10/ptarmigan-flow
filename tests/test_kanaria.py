from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ptarmigan_flow.config import AppConfig, load_config, write_config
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
from ptarmigan_flow.stt.model_families import COHERE_NANO_MODEL_TOKEN
from ptarmigan_flow.stt.runtime_backend import (
    IsolatedSpeechToTextBackend,
    create_runtime_stt_backend,
)
from ptarmigan_flow.web_bridge import BridgeDependencies, WebBridgeDispatcher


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


def test_fresh_packaged_arm64_config_defaults_to_nano(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    path = tmp_path / "config.toml"

    assert load_config(path).stt.model == COHERE_NANO_MODEL_TOKEN
    write_config(path, AppConfig(language="ja", stt={"model": KANARIA_MODEL_TOKEN}))
    assert load_config(path).stt.model == KANARIA_MODEL_TOKEN


@pytest.mark.parametrize(
    ("frozen", "machine", "runtime_found", "native_import", "expected"),
    [
        (False, "arm64", False, False, False),
        (False, "x86_64", True, False, True),
        (True, "arm64", True, True, True),
        (True, "arm64", True, False, False),
        (True, "arm64", False, False, False),
        (True, "x86_64", True, True, False),
    ],
)
def test_kanaria_app_catalog_gates_on_runtime(
    monkeypatch, frozen, machine, runtime_found, native_import, expected
) -> None:
    def find_spec(name: str) -> object | None:
        return object() if name != "sherpa_onnx" or runtime_found else None

    monkeypatch.setattr(availability.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: machine)
    monkeypatch.setitem(
        sys.modules,
        "sherpa_onnx",
        SimpleNamespace(OfflineRecognizer=Mock()) if native_import else None,
    )
    models = {entry.token for entry in availability.available_model_entries()}
    assert (KANARIA_MODEL_TOKEN in models) is expected


def test_packaged_kanaria_picker_and_explicit_download(snapshot, monkeypatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    runtime = SimpleNamespace(OfflineRecognizer=Mock())
    monkeypatch.setitem(sys.modules, "sherpa_onnx", runtime)
    find_spec = availability.importlib.util.find_spec
    monkeypatch.setattr(
        availability.importlib.util,
        "find_spec",
        lambda name: object() if name == "sherpa_onnx" else find_spec(name),
    )
    download = Mock(return_value=True)
    bridge = WebBridgeDispatcher(deps=BridgeDependencies(start_model_download=download))

    def kanaria_entry() -> dict:
        return next(
            entry
            for entry in bridge.handle_action("listModels", {})["models"]
            if entry["token"] == KANARIA_MODEL_TOKEN
        )

    assert kanaria_entry()["downloaded"] is False
    download.assert_not_called()
    payload = {"model": KANARIA_MODEL_TOKEN}
    assert bridge.handle_action("downloadModel", payload)["started"] is True
    download.assert_called_once_with(KANARIA_MODEL_TOKEN)

    _write_artifact_files(snapshot)
    assert kanaria_entry()["downloaded"] is True
    assert bridge.handle_action("downloadModel", payload)["already_downloaded"] is True
    download.assert_called_once()


def test_frozen_kanaria_preflight_requires_explicit_download(snapshot, monkeypatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    runtime = Mock()
    monkeypatch.setitem(sys.modules, "sherpa_onnx", SimpleNamespace(OfflineRecognizer=runtime))
    download = Mock()
    monkeypatch.setattr("ptarmigan_flow.stt.kanaria.download_model", download)

    backend = KanariaSTTBackend()
    with pytest.raises(RuntimeError, match="Download Kanaria in Settings"):
        backend.preflight_model()
    runtime.from_transducer.assert_not_called()

    _write_artifact_files(snapshot)
    assert backend.preflight_model() == "kanaria-onnx"
    runtime.from_transducer.assert_called_once()
    download.assert_not_called()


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
