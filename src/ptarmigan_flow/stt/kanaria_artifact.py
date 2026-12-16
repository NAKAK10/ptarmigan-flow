"""Pinned Kanaria v1.0 files used by the local transducer."""

from __future__ import annotations

from pathlib import Path

from ptarmigan_flow.stt.model_cache import huggingface_cache_hub_dir

KANARIA_MODEL_ID = "Parakeet-Inc/kanaria"
KANARIA_MODEL_TOKEN = f"kanaria:{KANARIA_MODEL_ID}"
KANARIA_REVISION = "e3b77dc10b199cacfc856d69b2d7ae9e822f309c"
KANARIA_FILES = {
    "encoder": "onnx/v1_0/encoder.q8.onnx",
    "decoder": "onnx/v1_0/decoder.onnx",
    "joiner": "onnx/v1_0/joiner.onnx",
    "tokens": "onnx/v1_0/tokens.txt",
}


def kanaria_snapshot_ready(snapshot: Path) -> bool:
    try:
        return all(
            (path := snapshot / filename).is_file() and path.stat().st_size > 0
            for filename in KANARIA_FILES.values()
        )
    except OSError:
        return False


def kanaria_cached_snapshot() -> Path | None:
    repo_dir = huggingface_cache_hub_dir() / f"models--{KANARIA_MODEL_ID.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / KANARIA_REVISION
    return snapshot if kanaria_snapshot_ready(snapshot) else None
