"""Local Hugging Face cache helpers shared by STT backends."""

from __future__ import annotations

import os
from pathlib import Path

_WEIGHT_SUFFIXES = (".safetensors", ".npz", ".bin", ".gguf", ".pt", ".pth")


def huggingface_cache_hub_dir() -> Path:
    """Return the Hugging Face Hub cache directory (mirrors huggingface_hub)."""
    hf_hub_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf_hub_cache:
        return Path(hf_hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache_home:
        return Path(xdg_cache_home).expanduser() / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_local_model_source(model_id: str) -> str:
    """Return a local snapshot path for a cached HF repo, else the model id unchanged.

    Never touches the network. Passing the returned path to a model loader skips
    Hugging Face Hub metadata requests when the model is already in the local cache,
    so startup preload works offline and avoids revision-check latency.
    """
    raw = model_id.strip()
    if not raw:
        return model_id
    local_path = Path(raw).expanduser()
    if local_path.exists():
        return str(local_path)

    repo_dir = huggingface_cache_hub_dir() / f"models--{raw.replace('/', '--')}"
    for snapshot in _candidate_snapshots(repo_dir):
        if _snapshot_has_weights(snapshot):
            return str(snapshot)
    return model_id


def _candidate_snapshots(repo_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    snapshots_dir = repo_dir / "snapshots"
    commit = ""
    try:
        commit = (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        pass
    if commit:
        snapshot = snapshots_dir / commit
        if snapshot.is_dir():
            candidates.append(snapshot)
    try:
        if snapshots_dir.is_dir():
            others = [entry for entry in snapshots_dir.iterdir() if entry.is_dir()]
            others.sort(key=lambda entry: entry.stat().st_mtime, reverse=True)
            for snapshot in others:
                if snapshot not in candidates:
                    candidates.append(snapshot)
    except OSError:
        pass
    return candidates


def _snapshot_has_weights(snapshot: Path) -> bool:
    if not (snapshot / "config.json").is_file():
        return False
    try:
        entries = list(snapshot.iterdir())
    except OSError:
        return False
    for entry in entries:
        if not entry.name.lower().endswith(_WEIGHT_SUFFIXES):
            continue
        try:
            if entry.stat().st_size > 0:
                return True
        except OSError:
            continue
    return False
