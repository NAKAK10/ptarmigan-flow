from __future__ import annotations

import ctypes
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ptarmigan_flow.config import AppConfig, load_config
from ptarmigan_flow.presentation.cli import commands
from ptarmigan_flow.stt import availability, model_download, tinyasr_artifact
from ptarmigan_flow.stt.base import SpeechToTextBackend
from ptarmigan_flow.stt.factory import create_stt_backend, parse_stt_model
from ptarmigan_flow.stt.model_catalog import (
    TINYASR_JA_MODEL_TOKEN,
    search_hub_models,
    verified_model_entries,
)
from ptarmigan_flow.stt.runtime_backend import (
    IsolatedSpeechToTextBackend,
    create_runtime_stt_backend,
)
from ptarmigan_flow.stt.tinyasr import TinyASRLibrary, TinyASRSTTBackend, _words_to_text
from ptarmigan_flow.stt.tinyasr_artifact import (
    TINYASR_API_VERSION,
    TINYASR_DEFAULT_REF,
    TinyASRModelPaths,
    git_blob_sha1,
    resolve_tinyasr_model_file,
    tinyasr_cached_model_paths,
    tinyasr_models_dir,
)

_PROTOCOL_METHODS = (
    "preflight_model",
    "transcribe",
    "transcribe_stream",
    "warm_state",
    "warmup_for_low_latency",
    "supports_realtime_input",
    "maybe_release_idle_resources",
    "runtime_status",
    "backend_summary",
    "close",
)


@pytest.fixture(autouse=True)
def tinyasr_home(tmp_path, monkeypatch) -> Path:
    for env in ("PTARMIGAN_TINYASR_LIB", "PTARMIGAN_TINYASR_REF", "PTARMIGAN_TINYASR_REPO"):
        monkeypatch.delenv(env, raising=False)
    home = tmp_path / "tinyasr"
    monkeypatch.setenv("PTARMIGAN_TINYASR_HOME", str(home))
    return home


class FakeFn:
    def __init__(self, impl) -> None:
        self.impl = impl
        self.restype = None
        self.argtypes = None
        self.calls: list[tuple] = []

    def __call__(self, *args):
        self.calls.append(args)
        return self.impl(*args)


class FakeCDLL:
    """Stands in for ctypes.CDLL(libtinyasr) and mimics the C API contract."""

    def __init__(
        self,
        *,
        pieces: list[list[dict]] | None = None,
        version: int = TINYASR_API_VERSION,
        load_error: bytes | None = None,
    ) -> None:
        self.pieces = pieces if pieces is not None else []
        self.pushed = 0
        self.languages: list[bytes] = []
        self._pending: list[bytes] = []
        self._finished = False

        def load_file(asr, vad, err, err_len):
            if load_error is not None:
                ctypes.memmove(err, load_error, len(load_error))
                return None
            return 0x1000

        def file_new(models, lang, beam, err, err_len):
            self.languages.append(lang)
            self._finished = False
            return 0x2000

        def file_push(handle, pcm, n):
            self.pushed += n

        def file_finish(handle):
            self._finished = True
            self._pending = [json.dumps(p).encode() for p in self.pieces]

        def file_next(handle):
            return self._pending.pop(0) if self._pending else None

        self.tinyasr_version = FakeFn(lambda: version)
        self.tinyasr_load_file = FakeFn(load_file)
        self.tinyasr_free = FakeFn(lambda m: None)
        self.tinyasr_set_threads = FakeFn(lambda m, n: None)
        self.tinyasr_file_new = FakeFn(file_new)
        self.tinyasr_file_push = FakeFn(file_push)
        self.tinyasr_file_finish = FakeFn(file_finish)
        self.tinyasr_file_next = FakeFn(file_next)
        self.tinyasr_file_free = FakeFn(lambda h: None)


def _fake_paths(tmp_path: Path):
    def fetch(language: str) -> TinyASRModelPaths:
        return TinyASRModelPaths(asr=tmp_path / f"{language}.tzf", vad=tmp_path / "vad.onnx")

    return fetch


def _backend(tmp_path: Path, cdll: FakeCDLL, **kwargs) -> TinyASRSTTBackend:
    return TinyASRSTTBackend(
        language="ja",
        library_loader=lambda: TinyASRLibrary(cdll),
        model_fetcher=_fake_paths(tmp_path),
        **kwargs,
    )


def _config(model: str = TINYASR_JA_MODEL_TOKEN) -> AppConfig:
    return AppConfig(language="ja", stt={"model": model})


def test_parse_and_factory_dispatch(tmp_path) -> None:
    assert parse_stt_model("tinyasr:ja") == ("tinyasr", "ja")
    assert parse_stt_model(" TinyASR : uz-Cyrl ") == ("tinyasr", "uz-Cyrl")
    with pytest.raises(ValueError, match="no model for language"):
        parse_stt_model("tinyasr:xx")
    with pytest.raises(ValueError, match="exactly one language"):
        parse_stt_model("tinyasr:en,ru")

    config = _config()
    backend = create_stt_backend(config)
    assert isinstance(backend, TinyASRSTTBackend)
    assert isinstance(create_runtime_stt_backend(config), IsolatedSpeechToTextBackend)

    config_path = tmp_path / "config.toml"
    config_path.write_text('language = "ja"\n[stt]\nmodel = " TINYASR : ja "\n', encoding="utf-8")
    assert load_config(config_path).stt.model == "tinyasr:ja"


def test_default_model_is_unchanged() -> None:
    assert not AppConfig().stt.model.startswith("tinyasr")


def test_backend_satisfies_protocol(tmp_path) -> None:
    backend = _backend(tmp_path, FakeCDLL())
    assert SpeechToTextBackend in type(backend).__mro__
    for name in _PROTOCOL_METHODS:
        assert callable(getattr(backend, name))
    assert backend.supports_realtime_input() is False
    assert "license=GPL-3.0-or-later" in backend.backend_summary()
    assert "model=ja.tzf.gz" in backend.backend_summary()


def test_catalog_and_cli_presets() -> None:
    entries = {entry.token: entry for entry in verified_model_entries()}
    entry = entries[TINYASR_JA_MODEL_TOKEN]
    assert entry.backend == "tinyasr"
    assert "GPL-3.0-or-later" in entry.description
    assert TINYASR_JA_MODEL_TOKEN in commands._stt_model_presets()
    with pytest.raises(ValueError, match="TinyASR"):
        search_hub_models("ja", backend="tinyasr")


def test_language_to_model_file() -> None:
    assert resolve_tinyasr_model_file("ja") == "ja.tzf.gz"
    assert resolve_tinyasr_model_file("JA") == "ja.tzf.gz"
    assert resolve_tinyasr_model_file("en") == "en-es-it-pt.tzf.gz"
    assert resolve_tinyasr_model_file("fa") == "fa.tzf.gz"
    assert resolve_tinyasr_model_file("ru") == "en-ru-uk.tzf.gz"
    assert resolve_tinyasr_model_file("uz-Cyrl") == "uz.tzf.gz"


def test_transcribe_with_mocked_library(tmp_path) -> None:
    cdll = FakeCDLL(
        pieces=[
            [
                {"text": "水を", "start": 0.1, "end": 0.4},
                {"text": "買う", "start": 0.4, "end": 0.8},
            ],
            [{"text": "。", "start": 0.8, "end": 0.9, "join": True}],
        ]
    )
    backend = _backend(tmp_path, cdll, trailing_silence_seconds=0.0, threads=2)
    audio = np.zeros(32000, dtype=np.int16)

    assert backend.transcribe(audio, 32000) == "水を買う。"
    assert cdll.pushed == 16000  # resampled to 16 kHz
    assert cdll.languages == [b"ja"]
    assert cdll.tinyasr_set_threads.calls == [(0x1000, 2)]
    assert cdll.tinyasr_file_free.calls == [(0x2000,)]
    assert backend.warm_state().ready and backend.warm_state().warmed
    assert list(backend.transcribe_stream(audio, 32000)) == ["水を買う。"]
    assert backend.transcribe(np.zeros(0, dtype=np.float32), 16000) == ""

    backend.close()
    assert cdll.tinyasr_free.calls == [(0x1000,)]
    assert not backend.warm_state().ready


def test_words_join_rules() -> None:
    words = [{"text": "Hello,"}, {"text": "world"}, {"text": "字", "join": True}, {"text": "\n"}]
    assert _words_to_text(words) == "Hello, world字\n"


def test_load_failure_reports_reason(tmp_path) -> None:
    backend = _backend(tmp_path, FakeCDLL(load_error=b"bad TZF magic"))
    with pytest.raises(RuntimeError, match="bad TZF magic"):
        backend.preflight_model()


def test_missing_library_raises_setup_guidance(tmp_path) -> None:
    backend = TinyASRSTTBackend(language="ja", model_fetcher=_fake_paths(tmp_path))
    with pytest.raises(RuntimeError) as excinfo:
        backend.preflight_model()
    message = str(excinfo.value)
    assert "not set up" in message
    assert "tinyasr_artifact setup" in message
    assert "PTARMIGAN_TINYASR_LIB" in message
    assert (
        availability.backend_runtime_guidance("tinyasr")
        == tinyasr_artifact.tinyasr_setup_guidance()
    )


def test_explicit_library_path_is_loaded(tmp_path, monkeypatch) -> None:
    lib_path = tmp_path / "libtinyasr.so"
    lib_path.write_bytes(b"")
    monkeypatch.setenv("PTARMIGAN_TINYASR_LIB", str(lib_path))
    loaded: list[str] = []

    def fake_cdll(path):
        loaded.append(path)
        return FakeCDLL()

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    TinyASRLibrary.load()
    assert loaded == [str(lib_path)]
    assert availability.backend_runtime_guidance("tinyasr") is None


def test_library_version_mismatch(tmp_path, monkeypatch) -> None:
    lib_path = tmp_path / "libtinyasr.so"
    lib_path.write_bytes(b"")
    monkeypatch.setenv("PTARMIGAN_TINYASR_LIB", str(lib_path))
    monkeypatch.setattr(ctypes, "CDLL", lambda path: FakeCDLL(version=TINYASR_API_VERSION + 1))
    with pytest.raises(RuntimeError, match="API version"):
        TinyASRLibrary.load()
    monkeypatch.setenv("PTARMIGAN_TINYASR_REF", "main")
    TinyASRLibrary.load()  # custom refs only warn


def test_frozen_app_hides_and_refuses_tinyasr(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert availability.is_backend_available("tinyasr") is False
    with pytest.raises(RuntimeError, match="not bundled"):
        _backend(tmp_path, FakeCDLL()).preflight_model()


def test_source_install_lists_tinyasr() -> None:
    assert availability.is_backend_available("tinyasr") is True


def test_fetch_verifies_and_decompresses(tmp_path, monkeypatch) -> None:
    payloads = {"ja.tzf.gz": b"TZF model", "silero_vad.onnx.gz": b"VAD model"}
    blobs: dict[str, str] = {}
    for name, raw in payloads.items():
        gz = tmp_path / name
        gz.write_bytes(gzip.compress(raw))
        blobs[name] = git_blob_sha1(gz)
    monkeypatch.setattr(tinyasr_artifact, "TINYASR_PINNED_BLOBS", blobs)
    urls: list[str] = []

    def fake_download(url, destination, progress, label):
        urls.append(url)
        destination.write_bytes((tmp_path / label).read_bytes())

    monkeypatch.setattr(tinyasr_artifact, "_download", fake_download)
    assert not model_download.is_model_downloaded("tinyasr:ja")

    progress: list[str] = []
    model_download.download_model("tinyasr:ja", progress_callback=lambda f, m: progress.append(m))

    paths = tinyasr_cached_model_paths("ja")
    assert paths is not None
    assert paths.asr.read_bytes() == b"TZF model"
    assert paths.vad.read_bytes() == b"VAD model"
    assert paths.asr.parent == tinyasr_models_dir()
    assert all(TINYASR_DEFAULT_REF in url for url in urls)
    assert progress[-1] == "ready"
    assert model_download.is_model_downloaded("tinyasr:ja")
    assert commands._stt_model_downloaded_display("tinyasr:ja") == "yes"


def test_fetch_rejects_tampered_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        tinyasr_artifact,
        "TINYASR_PINNED_BLOBS",
        {"ja.tzf.gz": "0" * 40, "silero_vad.onnx.gz": "0" * 40},
    )
    monkeypatch.setattr(
        tinyasr_artifact,
        "_download",
        lambda url, destination, progress, label: destination.write_bytes(gzip.compress(b"x")),
    )
    with pytest.raises(RuntimeError, match="failed verification"):
        tinyasr_artifact.ensure_tinyasr_models("ja")
    assert tinyasr_cached_model_paths("ja") is None


def test_git_blob_sha1_matches_git(tmp_path) -> None:
    path = tmp_path / "blob"
    path.write_bytes(b"hello\n")
    # `printf 'hello\n' | git hash-object --stdin`
    assert git_blob_sha1(path) == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_build_requires_toolchain(monkeypatch) -> None:
    monkeypatch.setattr(tinyasr_artifact.shutil, "which", lambda tool: None)
    with pytest.raises(RuntimeError, match="Rust toolchain"):
        tinyasr_artifact.build_tinyasr_library(log=lambda _: None)


def test_runtime_status_mentions_backend(tmp_path) -> None:
    backend = _backend(tmp_path, FakeCDLL())
    assert backend.runtime_status().startswith("backend=tinyasr")
