from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ptarmigan_flow.config import AppConfig, load_config, write_config
from ptarmigan_flow.presentation.cli import commands
from ptarmigan_flow.stt import availability, model_download, tinyasr_artifact
from ptarmigan_flow.stt.base import SpeechToTextBackend
from ptarmigan_flow.stt.factory import create_stt_backend, parse_stt_model
from ptarmigan_flow.stt.model_catalog import (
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


def _config(model: str = "tinyasr:ja") -> AppConfig:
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
    for token in ("tinyasr:en", "tinyasr:ja", "tinyasr:zh"):
        assert entries[token].backend == "tinyasr"
        assert "GPL-3.0-or-later" in entries[token].description
    with pytest.raises(ValueError, match="TinyASR"):
        search_hub_models("ja", backend="tinyasr")


def test_language_to_model_file() -> None:
    assert resolve_tinyasr_model_file("ja") == "ja.tzf.gz"
    assert resolve_tinyasr_model_file("JA") == "ja.tzf.gz"
    assert resolve_tinyasr_model_file("en") == "en-ru-uk.tzf.gz"
    assert resolve_tinyasr_model_file("es") == "en-es-it-pt.tzf.gz"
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


def test_library_version_mismatch(tmp_path, monkeypatch) -> None:
    lib_path = tmp_path / "libtinyasr.so"
    lib_path.write_bytes(b"")
    monkeypatch.setenv("PTARMIGAN_TINYASR_LIB", str(lib_path))
    monkeypatch.setattr(ctypes, "CDLL", lambda path: FakeCDLL(version=TINYASR_API_VERSION + 1))
    with pytest.raises(RuntimeError, match="API version"):
        TinyASRLibrary.load()
    monkeypatch.setenv("PTARMIGAN_TINYASR_REF", "main")
    TinyASRLibrary.load()  # custom refs only warn


@pytest.mark.parametrize("frozen", [False, True])
def test_every_build_lists_and_accepts_tinyasr(tmp_path, monkeypatch, frozen) -> None:
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    assert "tinyasr:ja" in [e.token for e in availability.available_model_entries()]
    assert _backend(tmp_path, FakeCDLL()).preflight_model() == "tinyasr"


def test_frozen_guidance_points_to_the_card(monkeypatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    for guidance in (
        tinyasr_artifact.tinyasr_setup_guidance(),
        tinyasr_artifact.tinyasr_library_repair_guidance(),
        tinyasr_artifact.tinyasr_model_cache_guidance(),
    ):
        assert "press Download on the TinyASR card" in guidance
        assert "uv run" not in guidance


def test_download_builds_library_and_fetches_model(tmp_path, monkeypatch, setup_env) -> None:
    fetched: list[str] = []
    monkeypatch.setattr(
        tinyasr_artifact, "ensure_tinyasr_models", lambda lang, **_: fetched.append(lang)
    )
    model_download.download_model("tinyasr:ja", progress_callback=lambda f, m: None)
    assert setup_env == [tinyasr_artifact.tinyasr_default_library_path()]
    assert fetched == ["ja"]


def test_model_alone_is_not_ready(monkeypatch) -> None:
    for name in ("ja.tzf", "silero_vad.onnx"):
        path = tinyasr_models_dir() / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert not model_download.is_model_downloaded("tinyasr:ja")
    lib = tinyasr_artifact.tinyasr_default_library_path()
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"x")
    assert model_download.is_model_downloaded("tinyasr:ja")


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
    library = tinyasr_artifact.tinyasr_default_library_path()
    library.parent.mkdir(parents=True)
    library.write_bytes(b"good")
    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll_by_content)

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


def _fake_toolchain(monkeypatch, *, xcode: int = 0, missing: tuple[str, ...] = ()) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        tinyasr_artifact.shutil,
        "which",
        lambda tool, path=None: None if tool in missing else f"/usr/bin/{tool}",
    )
    monkeypatch.setattr(
        tinyasr_artifact.subprocess,
        "run",
        lambda args, **_: subprocess.CompletedProcess(args, xcode),
    )


@pytest.mark.parametrize(
    ("xcode", "missing", "expected"),
    [
        (0, ("cargo",), ["Rust toolchain", "rustup.rs"]),
        (0, ("git",), ["git"]),
        (2, ("cargo",), ["xcode-select --install", "Rust toolchain"]),
    ],
)
def test_build_names_missing_tools(monkeypatch, xcode, missing, expected) -> None:
    _fake_toolchain(monkeypatch, xcode=xcode, missing=missing)
    monkeypatch.setattr(
        tinyasr_artifact, "_run_build_step", lambda *a, **k: pytest.fail("must not build")
    )
    with pytest.raises(RuntimeError) as excinfo:
        tinyasr_artifact.build_tinyasr_library(log=lambda _: None)
    assert all(text in str(excinfo.value) for text in expected)


def test_build_path_covers_finder_launch(monkeypatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    path = tinyasr_artifact._build_env()["PATH"].split(":")
    assert path[:2] == ["/usr/bin", "/bin"]
    assert str(Path.home() / ".cargo/bin") in path
    assert "/opt/homebrew/bin" in path


def test_build_step_reports_output(tmp_path) -> None:
    lines: list[str] = []
    script = "import sys; print('step one'); print('error: boom', file=sys.stderr); sys.exit(3)"
    with pytest.raises(RuntimeError, match="status 3: .*error: boom"):
        tinyasr_artifact._run_build_step(
            [sys.executable, "-u", "-c", script], cwd=tmp_path, env={}, log=lines.append
        )
    assert lines == ["step one", "error: boom"]


def test_interrupted_fetch_is_not_built(tinyasr_home, monkeypatch) -> None:
    _fake_toolchain(monkeypatch)

    def fail_checkout(args, *, cwd, env, log):
        if args[1] == "checkout":
            (cwd / "Cargo.toml").write_text("[package]\n")
            raise RuntimeError("network lost")

    monkeypatch.setattr(tinyasr_artifact, "_run_build_step", fail_checkout)
    with pytest.raises(RuntimeError, match="network lost"):
        tinyasr_artifact.build_tinyasr_library(log=lambda _: None)
    assert not (tinyasr_home / "src" / TINYASR_DEFAULT_REF).exists()


def test_unusable_build_is_not_left_installed(setup_env, monkeypatch) -> None:
    monkeypatch.setattr(ctypes, "CDLL", lambda path: FakeCDLL(version=TINYASR_API_VERSION - 1))
    with pytest.raises(RuntimeError, match="built but is not usable"):
        tinyasr_artifact.ensure_tinyasr_library(log=lambda _: None)
    assert tinyasr_artifact.find_tinyasr_library() is None


def test_runtime_status_mentions_backend(tmp_path) -> None:
    backend = _backend(tmp_path, FakeCDLL())
    assert backend.runtime_status().startswith("backend=tinyasr")


# --- regression: setup recovers from broken libraries (PR #73 review B1) ---


def _fake_cdll_by_content(path: str) -> FakeCDLL:
    content = Path(path).read_bytes()
    if content == b"broken":
        raise OSError("invalid ELF header")
    if content == b"old-api":
        return FakeCDLL(version=TINYASR_API_VERSION - 1)
    return FakeCDLL()


@pytest.fixture
def setup_env(monkeypatch, tmp_path):
    builds: list[Path] = []

    def fake_build(*, log=print) -> Path:
        destination = tinyasr_artifact.tinyasr_default_library_path()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"good")
        builds.append(destination)
        return destination

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll_by_content)
    monkeypatch.setattr(tinyasr_artifact, "build_tinyasr_library", fake_build)
    monkeypatch.setattr(
        tinyasr_artifact, "ensure_tinyasr_models", lambda language: _fake_paths(tmp_path)(language)
    )
    return builds


@pytest.mark.parametrize("content", [b"broken", b"old-api"])
def test_setup_rebuilds_unusable_default_library(setup_env, content, capsys) -> None:
    lib = tinyasr_artifact.tinyasr_default_library_path()
    lib.parent.mkdir(parents=True)
    lib.write_bytes(content)

    assert tinyasr_artifact._main(["setup"]) == 0
    assert setup_env == [lib]
    assert lib.read_bytes() == b"good"
    assert "rebuilding" in capsys.readouterr().out
    TinyASRLibrary.load()  # the error that sent the user to setup is gone


def test_setup_keeps_valid_default_library(setup_env, capsys) -> None:
    lib = tinyasr_artifact.tinyasr_default_library_path()
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"good")

    assert tinyasr_artifact._main(["setup"]) == 0
    assert setup_env == []
    assert "already built" in capsys.readouterr().out


@pytest.mark.parametrize("content", [b"broken", b"old-api", None])
def test_setup_never_overwrites_explicit_library(
    setup_env, tmp_path, monkeypatch, content, capsys
) -> None:
    explicit = tmp_path / "custom" / "libtinyasr.so"
    if content is not None:
        explicit.parent.mkdir()
        explicit.write_bytes(content)
    monkeypatch.setenv("PTARMIGAN_TINYASR_LIB", str(explicit))

    assert tinyasr_artifact._main(["setup"]) == 1
    assert setup_env == []
    if content is not None:
        assert explicit.read_bytes() == content
    err = capsys.readouterr().err
    assert str(explicit) in err
    assert "unset PTARMIGAN_TINYASR_LIB" in err
    assert "never overwritten" in err


def test_setup_accepts_valid_explicit_library(setup_env, tmp_path, monkeypatch) -> None:
    explicit = tmp_path / "libtinyasr.so"
    explicit.write_bytes(b"good")
    monkeypatch.setenv("PTARMIGAN_TINYASR_LIB", str(explicit))
    assert tinyasr_artifact._main(["setup"]) == 0
    assert setup_env == []


def test_load_error_for_explicit_library_points_to_unset(tmp_path, monkeypatch) -> None:
    explicit = tmp_path / "libtinyasr.so"
    explicit.write_bytes(b"broken")
    monkeypatch.setenv("PTARMIGAN_TINYASR_LIB", str(explicit))
    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll_by_content)
    with pytest.raises(RuntimeError, match="unset PTARMIGAN_TINYASR_LIB"):
        TinyASRLibrary.load()


def test_build_installs_by_replacing_file(tinyasr_home, monkeypatch) -> None:
    source = tinyasr_home / "src" / TINYASR_DEFAULT_REF
    (source / "target" / "release").mkdir(parents=True)
    (source / "Cargo.toml").write_text("[package]\n")
    (source / "target" / "release" / tinyasr_artifact.tinyasr_library_filename()).write_bytes(
        b"new"
    )
    destination = tinyasr_artifact.tinyasr_default_library_path()
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"old")
    old_inode = destination.stat().st_ino
    _fake_toolchain(monkeypatch)
    monkeypatch.setattr(tinyasr_artifact, "_run_build_step", lambda *a, **k: None)

    assert tinyasr_artifact.build_tinyasr_library(log=lambda _: None) == destination
    assert destination.read_bytes() == b"new"
    assert destination.stat().st_ino != old_inode
    assert list(destination.parent.iterdir()) == [destination]


# --- regression: dot-only refs must not escape the cache (PR #73 review B2) ---


@pytest.mark.parametrize("ref", [".", "..", "...", "...."])
def test_dot_only_ref_is_rejected(ref) -> None:
    with pytest.raises(ValueError, match="PTARMIGAN_TINYASR_REF"):
        tinyasr_artifact._safe_ref_dir(ref)


@pytest.mark.parametrize(
    ("ref", "expected"),
    [("main", "main"), ("v1.2", "v1.2"), ("../x", ".._x"), ("feature/a", "feature_a")],
)
def test_safe_ref_dir_is_single_segment(ref, expected) -> None:
    assert tinyasr_artifact._safe_ref_dir(ref) == expected


@pytest.mark.parametrize("ref", [".", ".."])
def test_build_with_dot_ref_deletes_nothing(tinyasr_home, monkeypatch, ref) -> None:
    sentinels = [
        tinyasr_home / "models" / TINYASR_DEFAULT_REF / "ja.tzf",
        tinyasr_home / "lib" / TINYASR_DEFAULT_REF / "libtinyasr.so",
        tinyasr_home / "src" / TINYASR_DEFAULT_REF / "keep.txt",
    ]
    for path in sentinels:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")
    monkeypatch.setenv("PTARMIGAN_TINYASR_REF", ref)
    runs: list[object] = []
    monkeypatch.setattr(tinyasr_artifact.subprocess, "run", lambda *a, **k: runs.append(a))
    monkeypatch.setattr(tinyasr_artifact, "_run_build_step", lambda *a, **k: runs.append(a))

    with pytest.raises(ValueError, match="PTARMIGAN_TINYASR_REF"):
        tinyasr_artifact.build_tinyasr_library(log=lambda _: None)
    assert all(path.read_bytes() == b"keep" for path in sentinels)
    assert runs == []


def test_dot_ref_setup_fails_cleanly(tinyasr_home, monkeypatch, capsys) -> None:
    monkeypatch.setenv("PTARMIGAN_TINYASR_REF", "..")
    # The ref is rejected before the toolchain check, so the user sees the real cause.
    monkeypatch.setattr(tinyasr_artifact.shutil, "which", lambda tool, path=None: None)
    assert tinyasr_artifact.find_tinyasr_library() is None
    assert tinyasr_cached_model_paths("ja") is None
    assert tinyasr_artifact._main(["setup"]) == 1
    assert "PTARMIGAN_TINYASR_REF" in capsys.readouterr().err
    assert not tinyasr_home.exists()


def test_rmtree_guard_refuses_outside_targets(tmp_path) -> None:
    parent = tmp_path / "src"
    inside = parent / "ref"
    inside.mkdir(parents=True)
    outside = tmp_path / "other"
    outside.mkdir()

    for target in (parent, parent / ".", parent / "..", outside, parent / ".." / "other"):
        with pytest.raises(RuntimeError, match="Refusing to delete"):
            tinyasr_artifact._rmtree_within(target, parent)
    assert parent.is_dir() and outside.is_dir()

    tinyasr_artifact._rmtree_within(inside, parent)
    assert not inside.exists() and parent.is_dir()


# --- non-blocking review items ---


def test_model_load_failure_suggests_clearing_cache(tmp_path) -> None:
    backend = _backend(tmp_path, FakeCDLL(load_error=b"bad TZF magic"))
    with pytest.raises(RuntimeError) as excinfo:
        backend.preflight_model()
    message = str(excinfo.value)
    assert "bad TZF magic" in message
    assert f"delete {tinyasr_models_dir()}" in message
    assert "tinyasr_artifact setup" in message


def test_uppercase_language_is_normalized(tmp_path) -> None:
    assert parse_stt_model("tinyasr:JA") == ("tinyasr", "ja")
    assert parse_stt_model("tinyasr:UZ-Cyrl") == ("tinyasr", "uz-Cyrl")
    config_path = tmp_path / "config.toml"
    config_path.write_text('language = "ja"\n[stt]\nmodel = "tinyasr:JA"\n', encoding="utf-8")
    assert load_config(config_path).stt.model == "tinyasr:ja"

    cdll = FakeCDLL()
    backend = TinyASRSTTBackend(
        language=" JA ",
        library_loader=lambda: TinyASRLibrary(cdll),
        model_fetcher=_fake_paths(tmp_path),
        trailing_silence_seconds=0.0,
    )
    backend.transcribe(np.zeros(1600, dtype=np.float32), 16000)
    assert cdll.languages == [b"ja"]
    assert "language=ja" in backend.backend_summary()


def _cli(tmp_path, monkeypatch, command, answers, *, model, language, target=None):
    path = tmp_path / "config.toml"
    config = AppConfig()
    config.stt.model = model
    config.language = language
    write_config(path, config)
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(replies))
    monkeypatch.setattr(commands, "_is_interactive_session", lambda: True)
    args = argparse.Namespace(
        config=str(path), config_target=target, hub_search=None, backend=None, limit=20
    )
    assert command(args) == 0
    saved = load_config(path)
    return saved.stt.model, saved.language


@pytest.mark.parametrize(
    ("model", "language", "answers", "expected"),
    [
        ("tinyasr:ja", "ja", ["1"], ("tinyasr:en", "en")),
        ("tinyasr:ko", "en", [""], ("tinyasr:ko", "en")),  # kept, not rewritten
        ("tinyasr:ja", "ja", ["4", "en-US"], ("tinyasr:en", "en-US")),
        ("tinyasr:ja", "ja", ["4", "xx", "3"], ("tinyasr:zh", "zh")),  # no model: asked again
        ("moonshine:tiny", "ja", ["1"], ("moonshine:tiny", "en")),
    ],
)
def test_cli_language_moves_tinyasr_model(
    tmp_path, monkeypatch, capsys, model, language, answers, expected
) -> None:
    result = _cli(
        tmp_path,
        monkeypatch,
        commands.cmd_config,
        answers,
        model=model,
        language=language,
        target="language",
    )
    assert result == expected
    out = capsys.readouterr().out
    assert ("follows the language" in out) is (expected[0] != model)
    assert ("pflow download-model --model" in out) is (expected[0] != model)


@pytest.mark.parametrize(
    ("model", "language", "shown"),
    [
        ("moonshine:tiny", "zh", {"tinyasr:zh"}),
        ("tinyasr:ja", "en", {"tinyasr:en", "tinyasr:ja"}),
        ("moonshine:tiny", "ko", set()),
    ],
)
def test_cli_model_list_shows_tinyasr_for_the_language(model, language, shown) -> None:
    presets = commands._stt_model_presets(language, model)
    assert {token for token in presets if token.startswith("tinyasr:")} == shown


def test_cli_model_list_points_out_custom_mismatch(tmp_path, monkeypatch, capsys) -> None:
    custom = str(len(commands._stt_model_presets("ja")) + 1)
    result = _cli(
        tmp_path,
        monkeypatch,
        commands.cmd_list_model,
        [custom, "tinyasr:ko"],
        model="moonshine:tiny",
        language="ja",
    )
    assert result == ("tinyasr:ko", "ja")
    assert "recognizes only 'ko'" in capsys.readouterr().out
