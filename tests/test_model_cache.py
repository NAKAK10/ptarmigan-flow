from __future__ import annotations

from pathlib import Path

import ptarmigan_flow.stt.model_cache as model_cache


def _write_snapshot(
    root: Path,
    repo_id: str,
    commit: str,
    *,
    config: bool = True,
    weights: bool = True,
) -> Path:
    repo_dir = root / f"models--{repo_id.replace('/', '--')}"
    refs = repo_dir / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text(commit, encoding="utf-8")
    snapshot = repo_dir / "snapshots" / commit
    snapshot.mkdir(parents=True)
    if config:
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
    if weights:
        (snapshot / "model.safetensors").write_bytes(b"weights")
    return snapshot


def test_resolve_local_model_source_returns_cached_snapshot_without_network(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    snapshot = _write_snapshot(tmp_path / "hub", "vendor/model", "abc123")

    assert model_cache.resolve_local_model_source("vendor/model") == str(snapshot)


def test_resolve_local_model_source_skips_incomplete_snapshots(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    _write_snapshot(tmp_path / "hub", "vendor/model", "abc123", weights=False)

    assert model_cache.resolve_local_model_source("vendor/model") == "vendor/model"


def test_resolve_local_model_source_passes_through_local_paths(tmp_path: Path) -> None:
    local_dir = tmp_path / "my-model"
    local_dir.mkdir()

    assert model_cache.resolve_local_model_source(str(local_dir)) == str(local_dir)


def test_huggingface_cache_hub_dir_prefers_hub_cache_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub-cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))

    assert model_cache.huggingface_cache_hub_dir() == tmp_path / "hub-cache"
