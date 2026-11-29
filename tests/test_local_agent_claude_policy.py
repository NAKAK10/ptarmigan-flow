from pathlib import Path

import pytest

from ptarmigan_flow.local_agents import LocalAgentError, _claude


@pytest.mark.parametrize("content", [b"{", b"[]", b"\xff"])
def test_invalid_remote_cache_blocks_claude(tmp_path, content):
    (tmp_path / "remote-settings.json").write_bytes(content)

    with pytest.raises(LocalAgentError, match="remote managed configuration"):
        _claude._require_no_cached_policy(tmp_path)


def test_symlink_to_empty_remote_cache_blocks_claude(tmp_path):
    target = tmp_path / "empty.json"
    target.write_text("{}", encoding="utf-8")
    (tmp_path / "remote-settings.json").symlink_to(target)

    with pytest.raises(LocalAgentError, match="remote managed configuration"):
        _claude._require_no_cached_policy(tmp_path)


def test_unreadable_remote_cache_blocks_claude(tmp_path, monkeypatch):
    cache = tmp_path / "remote-settings.json"
    cache.write_text("{}", encoding="utf-8")

    def deny_read(path, **kwargs):
        assert path == cache
        raise PermissionError

    monkeypatch.setattr(Path, "read_text", deny_read)
    with pytest.raises(LocalAgentError, match="remote managed configuration"):
        _claude._require_no_cached_policy(tmp_path)
